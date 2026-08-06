import torch
import torch.nn as nn
import einops
import math
from typing import Optional, Any
import logging
logger = logging.getLogger(__name__)



class TimeEmbedding(nn.Module):
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        half = dim // 2
        freqs = 1000 * torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half) / half
        ).to(t.device)
        args = t[:, None] * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat(
                [embedding, torch.zeros_like(embedding[:, :1])], dim=-1
            )
        return embedding

    # @torch.compile()
    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size).to(
            dtype=next(self.parameters()).dtype
        )
        t_emb = self.mlp(t_freq)

        if len(t_emb.shape) == 2:
            t_emb = einops.rearrange(t_emb, 'b d -> b 1 d')

        return t_emb


class SigmaFiLMLayer(nn.Module):
    """Apply FiLM-style modulation to a sequence using the sigma embedding."""

    def __init__(self, embed_dim: int):
        super().__init__()
        self.scale = nn.Linear(embed_dim, embed_dim)
        self.shift = nn.Linear(embed_dim, embed_dim)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.zeros_(self.scale.weight)
        nn.init.zeros_(self.scale.bias)
        nn.init.zeros_(self.shift.weight)
        nn.init.zeros_(self.shift.bias)

    def forward(self, inputs: torch.Tensor, sigma_embedding: torch.Tensor) -> torch.Tensor:
        if sigma_embedding.dim() == 3:
            cond = sigma_embedding[:, 0, :]
        elif sigma_embedding.dim() == 2:
            cond = sigma_embedding
        else:
            cond = sigma_embedding.view(sigma_embedding.size(0), -1)

        scale = self.scale(cond).unsqueeze(1)
        shift = self.shift(cond).unsqueeze(1)
        return inputs * (1 + scale) + shift


# [SPATIAL_FILM_FIX] SigmaFiLMLayer 재사용 대신 별도 클래스로 분리 — cold start 방지
class SpatialFiLMLayer(nn.Module):
    """
    SigmaFiLMLayer와 동일한 구조지만 초기화 전략이 다름.
    zeros 초기화 대신 small random으로 초기화해서 cold start 방지.
    """
    def __init__(self, embed_dim: int, init_scale: float = 0.01):
        super().__init__()
        self.scale = nn.Linear(embed_dim, embed_dim)
        self.shift = nn.Linear(embed_dim, embed_dim)
        self.init_scale = init_scale
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.normal_(self.scale.weight, std=self.init_scale)
        nn.init.zeros_(self.scale.bias)
        nn.init.normal_(self.shift.weight, std=self.init_scale)
        nn.init.zeros_(self.shift.bias)

    def forward(self, inputs: torch.Tensor, cond_embedding: torch.Tensor) -> torch.Tensor:
        if cond_embedding.dim() == 3:
            cond = cond_embedding[:, 0, :]
        elif cond_embedding.dim() == 2:
            cond = cond_embedding
        else:
            cond = cond_embedding.view(cond_embedding.size(0), -1)
        scale = self.scale(cond).unsqueeze(1)
        shift = self.shift(cond).unsqueeze(1)
        return inputs * (1 + scale) + shift


# [SPATIAL_FILM_2D] GAP 전 2D feature map에 language-conditioned FiLM 적용
class SpatialFiLM2D(nn.Module):
    """
    GAP 전 2D feature map (B, C, H, W)에 language embedding을 직접 conditioning.

    흐름:
        lang_emb (B, lang_dim)
        → gamma_proj → (B, C, 1, 1)  |  beta_proj → (B, C, 1, 1)
        → feature_map * (1 + gamma) + beta
        → (B, C, H, W)  — spatial 위치별 정보가 language에 의해 선택적으로 강조/억제

    기존 SpatialFiLMLayer (1D token 용)과 달리 2D spatial 차원을 보존하므로
    진정한 spatial grounding이 가능.

    cold start 보장 (순수 FiLM):
        gamma_proj / beta_proj 가중치를 std=init_scale 로 초기화하면
        초기 상태에서 gamma≈0, beta≈0 이므로 출력 = feature_map 그대로.
        GroupNorm 미사용 → baseline과 동일한 분포로 시작, 수렴 안정.
    """

    def __init__(
        self,
        feature_dim: int,
        lang_dim: int,
        init_scale: float = 0.01,
    ):
        super().__init__()
        self.feature_dim = feature_dim

        # language → channel-wise scale/shift (broadcast over H, W)
        self.gamma_proj = nn.Linear(lang_dim, feature_dim)
        self.beta_proj  = nn.Linear(lang_dim, feature_dim)

        self.reset_parameters(init_scale)

    def reset_parameters(self, init_scale: float = 0.01):
        nn.init.normal_(self.gamma_proj.weight, std=init_scale)
        nn.init.zeros_(self.gamma_proj.bias)
        nn.init.normal_(self.beta_proj.weight, std=init_scale)
        nn.init.zeros_(self.beta_proj.bias)

    def forward(self, feature_map: torch.Tensor, lang_emb: torch.Tensor) -> torch.Tensor:
        """
        Args:
            feature_map : (B, C, H, W)
            lang_emb    : (B, lang_dim) or (B, 1, lang_dim)
        Returns:
            (B, C, H, W) — language-conditioned feature map
            init 시 gamma=0, beta=0 → output = feature_map (baseline 동일)
        """
        if lang_emb.dim() == 3:
            lang_emb = lang_emb[:, 0, :]                                      # (B, lang_dim)

        gamma = self.gamma_proj(lang_emb).view(-1, self.feature_dim, 1, 1)   # (B, C, 1, 1)
        beta  = self.beta_proj(lang_emb).view(-1, self.feature_dim, 1, 1)    # (B, C, 1, 1)

        return feature_map * (1.0 + gamma) + beta                             # cold-start: output ≈ feature_map


class LanguageGuidedSpatialProj(nn.Module):
    """
    [ENHANCED_SPATIAL_PROJ] 카메라별 concat + Language-gate + MLP + residual + LayerNorm.

    문제: spatial_states.mean(dim=1)이 두 카메라의 차이를 평균화해서 조건 신호 소실.
    해결:
      1. concat (mean 대신) — 카메라 간 차이 보존
      2. Language gate   — 어떤 카메라/채널을 강조할지 언어로 결정
      3. MLP + residual  — 표현력 확대, cold-start 방지

    입력:
        spatial_flat : (B, input_dim)   — num_cameras × latent_dim concat, e.g. (B, 512)
        lang_emb     : (B, lang_dim)    — raw CLIP embedding, e.g. (B, 512)
    출력:
        spatial_cond : (B, output_dim)  — FiLM conditioning signal, e.g. (B, 256)
    """

    def __init__(
        self,
        input_dim: int,             # num_cameras * latent_dim (e.g. 2*256=512)
        output_dim: int,            # spatial_film_dim (e.g. 256)
        lang_dim: int,              # CLIP raw embedding dim (e.g. 512)
        hidden_dim: int = 512,
        init_scale: float = 0.01,
    ):
        super().__init__()

        # Language gate: selects which spatial dimensions to emphasize
        self.lang_gate = nn.Sequential(
            nn.Linear(lang_dim, input_dim),
            nn.Sigmoid(),
        )

        # MLP: gated spatial → output_dim
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim),
        )

        # Residual projection (input_dim → output_dim)
        self.residual_proj = nn.Linear(input_dim, output_dim)

        # Output normalization (stabilises FiLM conditioning distribution)
        self.norm = nn.LayerNorm(output_dim)

        self._init_weights(init_scale)

    def _init_weights(self, init_scale: float):
        # Small init for MLP and gate to avoid dominating early training
        for module in list(self.mlp) + list(self.lang_gate):
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=init_scale)
                nn.init.zeros_(module.bias)
        # Residual proj: standard scale (acts as the base signal)
        nn.init.normal_(self.residual_proj.weight, std=0.02)
        nn.init.zeros_(self.residual_proj.bias)

    def forward(self, spatial_flat: torch.Tensor, lang_emb: torch.Tensor) -> torch.Tensor:
        gate   = self.lang_gate(lang_emb)           # (B, input_dim)
        gated  = spatial_flat * gate                # (B, input_dim)
        return self.norm(self.mlp(gated) + self.residual_proj(gated))


class ActionQueryDecoder(nn.Module):
    """Lightweight decoder that lets action queries re-attend to encoder memories."""

    def __init__(
        self,
        embed_dim: int,
        num_queries: int,
        num_heads: int = 4,
        mlp_ratio: float = 2.0,
        dropout: float = 0.0,
        use_action_tokens: bool = True,
    ):
        super().__init__()

        self.use_action_tokens = use_action_tokens
        self.query_embed = nn.Parameter(torch.zeros(1, num_queries, embed_dim))
        self.self_attn = nn.MultiheadAttention(
            embed_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.cross_attn = nn.MultiheadAttention(
            embed_dim, num_heads, dropout=dropout, batch_first=True
        )
        hidden_dim = int(embed_dim * mlp_ratio)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embed_dim),
        )
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.norm3 = nn.LayerNorm(embed_dim)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

        nn.init.normal_(self.query_embed, mean=0.0, std=0.02)

    def forward(
        self,
        memory: torch.Tensor,
        action_tokens: Optional[torch.Tensor] = None,
        sigma_embedding: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        batch_size = memory.size(0)
        query = self.query_embed.expand(batch_size, -1, -1)

        if self.use_action_tokens and action_tokens is not None:
            query = query + action_tokens

        if sigma_embedding is not None:
            if sigma_embedding.dim() == 3:
                sigma_tokens = sigma_embedding.expand(-1, query.size(1), -1)
            else:
                sigma_tokens = sigma_embedding.unsqueeze(1).expand(-1, query.size(1), -1)
            query = query + sigma_tokens

        attn_output = self.self_attn(query, query, query, need_weights=False)[0]
        query = self.norm1(query + self.dropout1(attn_output))

        cross_output = self.cross_attn(query, memory, memory, need_weights=False)[0]
        query = self.norm2(query + self.dropout2(cross_output))

        ffn_output = self.ffn(query)
        query = self.norm3(query + self.dropout3(ffn_output))

        return query


class MambaVLAPolicy(nn.Module):
    def __init__(
            self,
            encoder: Any,
            latent_dim: int,
            action_dim: int,
            lang_emb_dim: int,
            device: str,
            goal_conditioned: bool,
            embed_dim: int,
            embed_pdrob: float,
            lang_tok_len: int,
            obs_tok_len: int,
            action_seq_len: int,
            linear_output: bool = False,
            use_ada_conditioning: bool = False,
            use_pos_emb: bool = True,
            use_sigma_film: bool = False,
            use_action_decoder: bool = False,
            action_decoder_heads: int = 4,
            action_decoder_mlp_ratio: float = 2.0,
            action_decoder_dropout: float = 0.1,
            decoder_use_action_tokens_as_queries: bool = True,
            # [SPATIAL_FILM] Spatial Token Separation + FiLM parameters
            use_spatial_film: bool = False,
            spatial_film_dim: int = 256,
            num_global_tokens: int = 2,
            num_spatial_tokens: int = 2,
            # [SPATIAL_FILM_2D] handled by SpatialBypassResNetEncoder, not this class
            use_spatial_film_2d: bool = False,
            # [LANG_ATTN_POOL] encoder-level param; accepted here so BackboneConfig can pass it through
            use_lang_attn_pool: bool = False,
            # [SPATIAL_SKIP] Spatial→Action Skip Connection
            use_spatial_skip: bool = False,
            # [SPATIAL_SCALE] Learnable scale factor for spatial FiLM conditioning
            use_spatial_scale: bool = False,
            # [ENHANCED_SPATIAL_PROJ] Language-guided concat projection (replaces mean+Linear)
            use_enhanced_spatial_proj: bool = False,
            enhanced_spatial_proj_hidden_dim: int = 512,
            # [SPATIAL_DIRECT_BYPASS] Direct LangAttnPool output → action head (bypasses Mamba dilution)
            use_spatial_direct_bypass: bool = False,
            # [SPATIAL_PERSTEP_COND] Per-step spatial re-injection into decoded_actions (after Mamba, before action head)
            use_spatial_perstep_cond: bool = False,
            # [DIRECT_REGRESSION] Bypass flow matching: direct action prediction from pre_action_feat (debugging/ablation)
            use_direct_regression: bool = False,
            # [DEEP_ACTION_HEAD] Replace action_pred_direct Linear → MLP for richer action projection
            use_deep_action_head: bool = False,
    ):
        super().__init__()

        self.encoder = encoder

        self.device = device

        # mainly used for language condition or goal image condition
        self.goal_conditioned = goal_conditioned
        if not goal_conditioned:
            lang_tok_len = 0

        # the seq_size is the number of tokens in the input sequence
        self.seq_size = lang_tok_len + obs_tok_len + action_seq_len

        # linear embedding for the state
        self.tok_emb = nn.Linear(latent_dim, embed_dim)

        # linear embedding for the goal
        self.lang_emb = nn.Linear(lang_emb_dim, embed_dim)

        # linear embedding for the action
        self.action_emb = nn.Linear(action_dim, embed_dim)

        self.sigma_emb = TimeEmbedding(embed_dim)
        self.use_pos_emb = use_pos_emb
        if use_pos_emb:
            # [SPATIAL_FILM_FIX] +1 for emb_t token that prepends the sequence
            self.pos_emb = nn.Parameter(torch.zeros(1, self.seq_size + 1, embed_dim))

        self.drop = nn.Dropout(embed_pdrob)
        self.drop.to(self.device)

        self.action_dim = action_dim
        self.obs_dim = latent_dim
        self.embed_dim = embed_dim

        self.lang_tok_len = lang_tok_len
        self.obs_tok_len = obs_tok_len
        self.action_seq_len = action_seq_len

        self.use_ada_conditioning = use_ada_conditioning
        self.use_sigma_film = use_sigma_film
        self.use_action_decoder = use_action_decoder

        # [SPATIAL_FILM]
        self.use_spatial_film = use_spatial_film
        self.num_global_tokens = num_global_tokens
        self.num_spatial_tokens = num_spatial_tokens

        # action pred module
        if linear_output:
            self.action_pred = nn.Linear(embed_dim, action_dim)
        else:
            self.action_pred = nn.Sequential(
                nn.Linear(embed_dim, 100),
                nn.GELU(),
                nn.Linear(100, self.action_dim)
            )
        self.action_pred.to(self.device)

        if self.use_sigma_film:
            self.state_film = SigmaFiLMLayer(embed_dim)
            self.action_film = SigmaFiLMLayer(embed_dim)
            self.output_film = SigmaFiLMLayer(embed_dim)
            if self.goal_conditioned:
                self.goal_film = SigmaFiLMLayer(embed_dim)

        # [SPATIAL_FILM_FIX] spatial_proj에 LayerNorm 추가 — conditioning 신호 분포 안정화
        # [SPATIAL_FILM_FIX] SigmaFiLMLayer → SpatialFiLMLayer — cold start 방지
        if self.use_spatial_film:
            self.spatial_proj = nn.Sequential(
                nn.Linear(latent_dim, spatial_film_dim),
                nn.LayerNorm(spatial_film_dim),
            )
            self.spatial_state_film = SpatialFiLMLayer(embed_dim, init_scale=0.01)
            self.spatial_action_film = SpatialFiLMLayer(embed_dim, init_scale=0.01)
            self.spatial_output_film = SpatialFiLMLayer(embed_dim, init_scale=0.01)
            if self.goal_conditioned:
                self.spatial_goal_film = SpatialFiLMLayer(embed_dim, init_scale=0.01)

        # [ENHANCED_SPATIAL_PROJ] Language-guided concat projection
        # Replaces mean(dim=1) + spatial_proj with concat + language gate + MLP + residual
        self.use_enhanced_spatial_proj = (
            use_enhanced_spatial_proj and use_spatial_film
        )
        if self.use_enhanced_spatial_proj:
            # input_dim = num_spatial_tokens * latent_dim (cameras concatenated)
            enh_input_dim = num_spatial_tokens * latent_dim
            self.enhanced_spatial_proj = LanguageGuidedSpatialProj(
                input_dim=enh_input_dim,
                output_dim=spatial_film_dim,
                lang_dim=lang_emb_dim,          # raw CLIP dim (512)
                hidden_dim=enhanced_spatial_proj_hidden_dim,
                init_scale=0.01,
            )
            logger.info(
                f"  [ENHANCED_SPATIAL_PROJ] enabled: "
                f"LanguageGuidedSpatialProj(in={enh_input_dim}, out={spatial_film_dim}, "
                f"lang={lang_emb_dim}, hidden={enhanced_spatial_proj_hidden_dim})"
            )

        if self.use_action_decoder:
            self.action_decoder = ActionQueryDecoder(
                embed_dim=embed_dim,
                num_queries=self.action_seq_len,
                num_heads=action_decoder_heads,
                mlp_ratio=action_decoder_mlp_ratio,
                dropout=action_decoder_dropout,
                use_action_tokens=decoder_use_action_tokens_as_queries
            )
        else:
            self.action_decoder = None

        # [SPATIAL_SKIP] Spatial→Action Skip Connection
        # Requires use_spatial_film (spatial_cond must be available) to be meaningful.
        self.use_spatial_skip = use_spatial_skip
        if self.use_spatial_skip and self.use_spatial_film:
            # Direct linear: (embed_dim + spatial_film_dim) → action_dim
            # Initialized via _init_weights (std=0.02) to match action_pred scale.
            self.action_pred_skip = nn.Linear(embed_dim + spatial_film_dim, action_dim)
            self.action_pred_skip.to(self.device)
            logger.info(
                f"  [SPATIAL_SKIP] enabled: action_pred_skip Linear({embed_dim + spatial_film_dim}, {action_dim})"
            )

        # [SPATIAL_SCALE] Learnable scale factor for spatial FiLM conditioning.
        # Initial value 2.0 ensures spatial tokens have stronger influence from the start.
        self.use_spatial_scale = use_spatial_scale
        if self.use_spatial_scale:
            self.spatial_scale = nn.Parameter(torch.ones(1) * 2.0)
            logger.info("  [SPATIAL_SCALE] enabled: spatial_scale init=2.0, clamp=[0.5, 5.0]")

        # [SPATIAL_DIRECT_BYPASS] Direct LangAttnPool output → action head.
        # Requires use_spatial_film (spatial_states must be available).
        # When active, takes priority over use_spatial_skip for action prediction.
        self.use_spatial_direct_bypass = use_spatial_direct_bypass
        self.use_deep_action_head = use_deep_action_head
        if self.use_spatial_direct_bypass and self.use_spatial_film:
            # spatial_dim = latent_dim (LangAttnPool output dim, e.g. 256)
            # Projection: LayerNorm → Linear(latent_dim, embed_dim) → GELU
            self.spatial_direct_proj = nn.Sequential(
                nn.LayerNorm(latent_dim),
                nn.Linear(latent_dim, embed_dim),
                nn.GELU(),
            )
            _direct_in = embed_dim + embed_dim
            # [DEEP_ACTION_HEAD] MLP(512,256,7) instead of Linear(512,7)
            if use_deep_action_head:
                _head_hidden = 256
                self.action_pred_direct = nn.Sequential(
                    nn.Linear(_direct_in, _head_hidden),
                    nn.LayerNorm(_head_hidden),
                    nn.GELU(),
                    nn.Linear(_head_hidden, action_dim),
                )
                logger.info(
                    f"  [SPATIAL_DIRECT_BYPASS+DEEP_ACTION_HEAD] enabled: "
                    f"spatial_direct_proj LayerNorm({latent_dim})→Linear({latent_dim},{embed_dim})→GELU, "
                    f"action_pred_direct MLP({_direct_in},{_head_hidden},{action_dim})"
                )
            else:
                self.action_pred_direct = nn.Linear(_direct_in, action_dim)
                logger.info(
                    f"  [SPATIAL_DIRECT_BYPASS] enabled: "
                    f"spatial_direct_proj LayerNorm({latent_dim})→Linear({latent_dim},{embed_dim})→GELU, "
                    f"action_pred_direct Linear({_direct_in},{action_dim})"
                )
            self.action_pred_direct.to(self.device)

        # [SPATIAL_PERSTEP_COND] Per-step spatial conditioning injected into decoded_actions.
        # Requires use_spatial_film (spatial_states / _spatial_direct_feat must be available).
        self.use_spatial_perstep_cond = use_spatial_perstep_cond
        if self.use_spatial_perstep_cond and self.use_spatial_film:
            self.spatial_perstep_proj = nn.Sequential(
                nn.LayerNorm(latent_dim),
                nn.Linear(latent_dim, embed_dim),
            )
            logger.info(
                f"  [SPATIAL_PERSTEP_COND] enabled: "
                f"LayerNorm({latent_dim})→Linear({latent_dim},{embed_dim}), additive injection into decoded_actions"
            )

        self.apply(self._init_weights)

        if self.use_sigma_film or self.use_spatial_film:
            self._reset_film_parameters()

        # [SPATIAL_PERSTEP_COND] Small init for linear layer — cold start: near-zero perturbation at step 0.
        if self.use_spatial_perstep_cond and self.use_spatial_film:
            nn.init.normal_(self.spatial_perstep_proj[1].weight, std=0.01)
            nn.init.zeros_(self.spatial_perstep_proj[1].bias)

        # [DIRECT_REGRESSION] Direct regression head: pre_action_feat → action (bypasses flow matching denoising).
        # pre_action_feat dim depends on which action head path is active:
        #   use_spatial_direct_bypass : embed_dim + embed_dim (= 2×embed_dim)
        #   use_spatial_skip          : embed_dim + spatial_film_dim
        #   default                   : embed_dim
        self.use_direct_regression = use_direct_regression
        if self.use_direct_regression:
            if use_spatial_direct_bypass and use_spatial_film:
                _dr_input_dim = embed_dim + embed_dim
            elif use_spatial_skip and use_spatial_film:
                _dr_input_dim = embed_dim + spatial_film_dim
            else:
                _dr_input_dim = embed_dim
            self.direct_regression_head = nn.Sequential(
                nn.LayerNorm(_dr_input_dim),
                nn.Linear(_dr_input_dim, _dr_input_dim),
                nn.GELU(),
                nn.Linear(_dr_input_dim, action_dim),
            )
            self.direct_regression_head.to(self.device)
            logger.info(
                f"  [DIRECT_REGRESSION] enabled: {_dr_input_dim}→{action_dim}, NO flow matching denoising"
            )

        # logger.info(
        #     "number of parameters: %e", sum(p.numel() for p in self.parameters())
        # )

    def _reset_film_parameters(self):
        film_layers = []
        if self.use_sigma_film:
            film_layers.extend([self.state_film, self.action_film, self.output_film])
            if self.goal_conditioned:
                film_layers.append(self.goal_film)
        # [SPATIAL_FILM_FIX] SpatialFiLMLayer도 reset_parameters() 보유 — 동일하게 호출
        if self.use_spatial_film:
            film_layers.extend([
                self.spatial_state_film,
                self.spatial_action_film,
                self.spatial_output_film,
            ])
            if self.goal_conditioned:
                film_layers.append(self.spatial_goal_film)

        for layer in film_layers:
            layer.reset_parameters()
    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.zeros_(module.bias)
            torch.nn.init.ones_(module.weight)

    def forward(
            self,
            states,
            actions,
            lang_cond,
            sigma
    ):

        if len(states.size()) != 3:
            states = states.unsqueeze(0)

        # [SPATIAL_FILM] Split states into global tokens (sequence) and spatial tokens (conditioning)
        if self.use_spatial_film:
            global_states = states[:, :self.num_global_tokens, :]   # (B, num_global_tokens, latent_dim)
            spatial_states = states[:, self.num_global_tokens:, :]  # (B, num_spatial_tokens, latent_dim)
            # [SPATIAL_DIRECT_BYPASS] store LangAttnPool output before any projection
            # Shape: (B, latent_dim) — per-camera mean of spatial tokens
            self._spatial_direct_feat = spatial_states.mean(dim=1)
            if self.use_enhanced_spatial_proj:
                # [ENHANCED_SPATIAL_PROJ] concat cameras + language gate + MLP (preserves inter-camera difference)
                _b = spatial_states.shape[0]
                spatial_flat = spatial_states.reshape(_b, -1)       # (B, num_spatial * latent_dim)
                # Flatten lang_cond to (B, lang_emb_dim) for gate input
                _lc = lang_cond
                if _lc.dim() == 3:
                    _lc = _lc[:, 0, :]
                elif _lc.dim() == 1:
                    _lc = _lc.unsqueeze(0)
                spatial_cond = self.enhanced_spatial_proj(spatial_flat, _lc)  # (B, spatial_film_dim)
            else:
                spatial_cond = spatial_states.mean(dim=1)               # (B, latent_dim)
                spatial_cond = self.spatial_proj(spatial_cond)          # (B, spatial_film_dim)
            # [SPATIAL_SCALE] amplify spatial conditioning before FiLM application
            if self.use_spatial_scale:
                spatial_cond = spatial_cond * self.spatial_scale.clamp(0.5, 5.0)
            # [SPATIAL_DIAG] trainer / [SPATIAL_SKIP] 에서 접근할 수 있도록 저장
            self._last_spatial_cond = spatial_cond.detach()
            self._spatial_cond = spatial_cond                       # skip connection용 (gradient 있음)
            spatial_cond_emb = spatial_cond.unsqueeze(1)            # (B, 1, spatial_film_dim)
            states = global_states                                  # (B, num_global_tokens, latent_dim)

        # t for the states does not mean the time, but the number of inputs tokens
        b, t, dim = states.size()
        _, t_a, _ = actions.size()

        if not torch.is_tensor(sigma):
            sigma = torch.tensor(sigma, device=states.device, dtype=states.dtype)
        else:
            sigma = sigma.to(states.device)

        if sigma.dim() == 0:
            sigma = sigma.unsqueeze(0)
        elif sigma.dim() > 1:
            sigma = sigma.view(sigma.size(0))

        emb_t = self.sigma_emb(sigma)
        # [SPATIAL_FILM_FIX] emb_t에 pos_emb[0:1] 적용 — 오프셋 수정
        if self.use_pos_emb:
            emb_t = emb_t + self.pos_emb[:, 0:1, :]

        if self.goal_conditioned:
            lang_embed = self.lang_emb(lang_cond)
            if self.use_sigma_film:
                lang_embed = self.goal_film(lang_embed, emb_t)
            # [SPATIAL_FILM]
            if self.use_spatial_film:
                lang_embed = self.spatial_goal_film(lang_embed, spatial_cond_emb)
            if self.use_pos_emb:
                # [SPATIAL_FILM_FIX] 인덱스 +1 shift (emb_t가 index 0을 차지)
                lang_embed += self.pos_emb[:, 1:1 + self.lang_tok_len, :]
            goal_x = self.drop(lang_embed)

        state_embed = self.tok_emb(states)
        if self.use_sigma_film:
            state_embed = self.state_film(state_embed, emb_t)
        # [SPATIAL_FILM]
        if self.use_spatial_film:
            state_embed = self.spatial_state_film(state_embed, spatial_cond_emb)
        if self.use_pos_emb:
            # [SPATIAL_FILM_FIX] 인덱스 +1 shift
            state_embed += self.pos_emb[:, 1 + self.lang_tok_len:1 + self.lang_tok_len + t, :]
        state_x = self.drop(state_embed)

        action_embed = self.action_emb(actions)
        if self.use_sigma_film:
            action_embed = self.action_film(action_embed, emb_t)
        # [SPATIAL_FILM]
        if self.use_spatial_film:
            action_embed = self.spatial_action_film(action_embed, spatial_cond_emb)
        if self.use_pos_emb:
            # [SPATIAL_FILM_FIX] 인덱스 +1 shift
            action_embed += self.pos_emb[:, 1 + self.lang_tok_len + t:1 + self.lang_tok_len + t + t_a, :]
        action_x = self.drop(action_embed)

        if self.goal_conditioned:
            input_seq = torch.cat([emb_t, goal_x, state_x, action_x], dim=1)
        else:
            input_seq = torch.cat([emb_t, state_x, action_x], dim=1)

        if self.use_ada_conditioning:
            encoder_output = self.encoder(input_seq, emb_t)
        else:
            encoder_output = self.encoder(input_seq)

        if self.use_action_decoder:
            context_len = self.seq_size - self.action_seq_len
            context_with_time = context_len + 1
            encoder_memory = encoder_output[:, :context_with_time, :]
            action_tokens = encoder_output[:, -self.action_seq_len:, :]
            decoded_actions = self.action_decoder(
                encoder_memory,
                action_tokens=action_tokens,
                sigma_embedding=emb_t
            )
        else:
            decoded_actions = encoder_output[:, -self.action_seq_len:, :]

        if self.use_sigma_film:
            decoded_actions = self.output_film(decoded_actions, emb_t)
        # [SPATIAL_FILM]
        if self.use_spatial_film:
            decoded_actions = self.spatial_output_film(decoded_actions, spatial_cond_emb)

        # [SPATIAL_PERSTEP_COND] Re-inject spatial feature additively into decoded_actions at each denoising step.
        # _spatial_direct_feat: (B, latent_dim) — LangAttnPool output (raw, pre-proj), computed above.
        # spatial_perstep_proj(latent_dim → embed_dim) projects it to action embedding space.
        # Additive injection: decoded_actions += spatial_perstep_feat (broadcast over action_seq_len).
        # Cold start: linear layer init std=0.01 → near-zero perturbation at training start.
        if self.use_spatial_perstep_cond and self.use_spatial_film:
            spatial_perstep = self.spatial_perstep_proj(self._spatial_direct_feat)  # (B, embed_dim)
            decoded_actions = decoded_actions + spatial_perstep.unsqueeze(1)  # (B, action_seq_len, embed_dim)

        # ── Action head selection ─────────────────────────────────────────────
        # Build pre_action_feat (the feature fed into the action head) and bind action_head.
        # Unified structure allows [DIRECT_REGRESSION] to intercept before any action head.

        # [SPATIAL_DIRECT_BYPASS] LangAttnPool output directly → action head.
        # Takes priority over [SPATIAL_SKIP] when both are active (stronger shortcut signal).
        if self.use_spatial_direct_bypass and self.use_spatial_film:
            # self._spatial_direct_feat: (B, latent_dim) — raw LangAttnPool output (pre-proj)
            spatial_direct = self.spatial_direct_proj(self._spatial_direct_feat)  # (B, embed_dim)
            spatial_direct_expanded = spatial_direct.unsqueeze(1).expand(
                -1, decoded_actions.shape[1], -1
            )  # (B, action_seq_len, embed_dim)
            pre_action_feat = torch.cat(
                [decoded_actions, spatial_direct_expanded], dim=-1
            )  # (B, action_seq_len, embed_dim + embed_dim)
            action_head = self.action_pred_direct
        # [SPATIAL_SKIP] direct spatial_cond → action head (bypasses Mamba희석 문제)
        elif self.use_spatial_film and self.use_spatial_skip:
            # spatial_cond: (B, spatial_film_dim)
            # decoded_actions: (B, action_seq_len, embed_dim)
            spatial_expanded = self._spatial_cond.unsqueeze(1).expand(
                -1, decoded_actions.shape[1], -1
            )  # (B, action_seq_len, spatial_film_dim)
            pre_action_feat = torch.cat(
                [decoded_actions, spatial_expanded], dim=-1
            )  # (B, action_seq_len, embed_dim + spatial_film_dim)
            action_head = self.action_pred_skip
        else:
            pre_action_feat = decoded_actions
            action_head = self.action_pred

        # [DIRECT_REGRESSION] Bypass flow matching denoising entirely.
        # Directly predict action from pre_action_feat using a simple regression head.
        # Used for ablation: verify if pre_action_feat base/swap difference reaches final action.
        # Training: flowmatching.forward() passes zero actions + MSE loss (not velocity loss).
        # Inference: generate_actions() calls model once without denoising loop.
        if self.use_direct_regression:
            return self.direct_regression_head(pre_action_feat)

        pred_actions = action_head(pre_action_feat)
        return pred_actions
