import torch
import torch.nn as nn
import torch.nn.functional as F


class LanguageGuidedAttention(nn.Module):
    """
    Language-guided spatial attention for vision features.
    Modulates vision tokens based on relevance to language instruction.
    
    This addresses the grounding problem where ResNet extracts task-agnostic
    features without knowing which objects/regions are relevant to the instruction.
    """
    def __init__(
        self, 
        vision_dim: int, 
        lang_dim: int, 
        hidden_dim: int = 256,
        dropout: float = 0.1,
        use_gating: bool = True,
    ):
        super().__init__()
        
        self.use_gating = use_gating
        
        # Project to common space
        self.lang_proj = nn.Linear(lang_dim, hidden_dim)
        self.vision_proj = nn.Linear(vision_dim, hidden_dim)
        
        # Attention scorer: computes relevance of each vision token to language
        self.attn_scorer = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)
        )
        
        # Gated modulation for residual-friendly updates
        if use_gating:
            self.gate = nn.Sequential(
                nn.Linear(vision_dim + hidden_dim, vision_dim),
                nn.Sigmoid()
            )
        
        self.out_proj = nn.Linear(vision_dim, vision_dim)
        self.norm = nn.LayerNorm(vision_dim)
        
        self._init_weights()
        
    def _init_weights(self):
        """Initialize with small weights for stable training."""
        for module in [self.lang_proj, self.vision_proj, self.out_proj]:
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        
        # Initialize attention scorer to output near-uniform attention initially
        nn.init.zeros_(self.attn_scorer[-1].weight)
        nn.init.zeros_(self.attn_scorer[-1].bias)
        
        if self.use_gating:
            # Initialize gate to ~0.5 (neutral modulation)
            nn.init.zeros_(self.gate[0].weight)
            nn.init.zeros_(self.gate[0].bias)
        
    def forward(
        self, 
        vision_feat: torch.Tensor, 
        lang_feat: torch.Tensor,
        return_attention: bool = True
    ):
        """
        Args:
            vision_feat: (B, N_tokens, vision_dim) - e.g., camera/spatial tokens
            lang_feat: (B, 1, lang_dim) or (B, lang_dim) - CLIP text embedding
            return_attention: whether to return attention weights for visualization
            
        Returns:
            grounded_feat: (B, N_tokens, vision_dim) - language-grounded vision features
            attn_weights: (B, N_tokens) - attention weights (if return_attention=True)
        """
        B, N, D_v = vision_feat.shape
        
        # Handle lang_feat shape
        if lang_feat.dim() == 2:
            lang_feat = lang_feat.unsqueeze(1)  # (B, 1, lang_dim)
        
        # Project to common hidden space
        L = self.lang_proj(lang_feat)        # (B, 1, hidden_dim)
        V = self.vision_proj(vision_feat)    # (B, N, hidden_dim)
        
        # Broadcast language to each vision token
        L_expanded = L.expand(-1, N, -1)     # (B, N, hidden_dim)
        
        # Compute relevance score for each vision token
        combined = torch.cat([V, L_expanded], dim=-1)  # (B, N, hidden_dim*2)
        scores = self.attn_scorer(combined)            # (B, N, 1)
        attn_weights = F.softmax(scores, dim=1)        # (B, N, 1)
        
        # Modulate vision features based on language relevance
        if self.use_gating:
            # Gated modulation: learn how much to amplify relevant regions
            gate_input = torch.cat([vision_feat, L_expanded], dim=-1)
            g = self.gate(gate_input)  # (B, N, vision_dim)
            modulated = vision_feat * (1.0 + attn_weights * g)
        else:
            # Simple weighted modulation
            modulated = vision_feat * (1.0 + attn_weights)
        
        # Output projection with residual
        out = self.norm(vision_feat + self.out_proj(modulated - vision_feat))
        
        if return_attention:
            return out, attn_weights.squeeze(-1)
        return out


class CrossModalAttention(nn.Module):
    """
    Standard cross-attention between vision and language.
    Alternative to LanguageGuidedAttention for comparison.
    """
    def __init__(
        self,
        vision_dim: int,
        lang_dim: int,
        hidden_dim: int = 256,
        num_heads: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        
        self.vision_proj = nn.Linear(vision_dim, hidden_dim)
        self.lang_proj = nn.Linear(lang_dim, hidden_dim)
        
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        self.out_proj = nn.Linear(hidden_dim, vision_dim)
        self.norm = nn.LayerNorm(vision_dim)
        
    def forward(
        self,
        vision_feat: torch.Tensor,
        lang_feat: torch.Tensor,
        return_attention: bool = True
    ):
        """
        Args:
            vision_feat: (B, N_tokens, vision_dim)
            lang_feat: (B, 1, lang_dim) or (B, lang_dim)
        """
        if lang_feat.dim() == 2:
            lang_feat = lang_feat.unsqueeze(1)
            
        V = self.vision_proj(vision_feat)  # (B, N, hidden_dim)
        L = self.lang_proj(lang_feat)      # (B, 1, hidden_dim)
        
        # Vision queries attend to language key/value
        attn_out, attn_weights = self.cross_attn(
            query=V,
            key=L,
            value=L,
            need_weights=return_attention
        )
        
        out = self.norm(vision_feat + self.out_proj(attn_out))
        
        if return_attention:
            return out, attn_weights.squeeze(1)  # (B, N)
        return out