"""
Quick check: compare HDF5 demo first frame vs sim init obs first frame
for the same task & init state. If they differ in orientation (flip /
channel order), that's a smoking-gun train-eval mismatch.
"""
import os, sys
import numpy as np
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = "/home/HDD/jpjang_HDD/KNU-Mamba/KNU_BrainAI"
DATASET_DIR = "/home/HDD/LIBERO/libero/datasets/libero_object"

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# Skip wandb
os.environ.setdefault("WANDB_MODE", "disabled")

from libero.libero import benchmark as libero_benchmark
from libero.libero.envs import OffScreenRenderEnv

TASK_NAME = "pick_up_the_alphabet_soup_and_place_it_in_the_basket"
TASK_ID = 0
INIT_IDX = 0

# 1. Read HDF5 first frame
h5_path = os.path.join(DATASET_DIR, f"{TASK_NAME}_demo.hdf5")
with h5py.File(h5_path, "r") as f:
    demo_keys = sorted(list(f["data"].keys()), key=lambda k: int(k[5:]))
    demo = f["data"][demo_keys[INIT_IDX]]
    h5_agent = demo["obs"]["agentview_rgb"][0]      # [H, W, 3]
    h5_eye = demo["obs"]["eye_in_hand_rgb"][0]
    h5_action0 = demo["actions"][0]
    h5_state0 = demo["states"][0] if "states" in demo else None

print(f"HDF5 agentview shape: {h5_agent.shape}, dtype: {h5_agent.dtype}")
print(f"HDF5 eye_in_hand shape: {h5_eye.shape}")
print(f"HDF5 actions[0]: {h5_action0}")

# 2. Sim init state, get obs
bm = libero_benchmark.get_benchmark_dict()["libero_object"]()
task_bddl = bm.get_task_bddl_file_path(TASK_ID)
init_states = bm.get_task_init_states(TASK_ID)

env = OffScreenRenderEnv(
    bddl_file_name=task_bddl, camera_heights=128, camera_widths=128
)
env.seed(0)
env.reset()
obs = env.set_init_state(init_state=init_states[INIT_IDX])

# Don't run dummy steps yet — capture initial obs first
sim_agent_init = obs["agentview_image"].copy()
sim_eye_init = obs["robot0_eye_in_hand_image"].copy()

# Now do 5 dummy steps (matches libero_sim warm-up)
dummy = np.zeros(7, dtype=np.float32); dummy[-1] = -1.0
for _ in range(5):
    obs, _, _, _ = env.step(dummy)
sim_agent_after5 = obs["agentview_image"].copy()
sim_eye_after5 = obs["robot0_eye_in_hand_image"].copy()

env.close()

print(f"Sim agentview shape: {sim_agent_init.shape}, dtype: {sim_agent_init.dtype}")
print(f"Sim agentview min/max: {sim_agent_init.min()}/{sim_agent_init.max()}")
print(f"HDF5 agentview min/max: {h5_agent.min()}/{h5_agent.max()}")

# 3. Show side-by-side and also flipped variants
fig, axes = plt.subplots(3, 4, figsize=(16, 12))

axes[0, 0].imshow(h5_agent); axes[0, 0].set_title("HDF5 agent (frame 0)")
axes[0, 1].imshow(sim_agent_init); axes[0, 1].set_title("SIM agent (after set_init, before dummy)")
axes[0, 2].imshow(sim_agent_after5); axes[0, 2].set_title("SIM agent (after 5 dummy)")
axes[0, 3].imshow(np.flip(sim_agent_init, axis=0)); axes[0, 3].set_title("SIM agent vert-flipped")

axes[1, 0].imshow(h5_eye); axes[1, 0].set_title("HDF5 eye_in_hand (frame 0)")
axes[1, 1].imshow(sim_eye_init); axes[1, 1].set_title("SIM eye_in_hand (init)")
axes[1, 2].imshow(sim_eye_after5); axes[1, 2].set_title("SIM eye_in_hand (after 5)")
axes[1, 3].imshow(np.flip(sim_eye_init, axis=0)); axes[1, 3].set_title("SIM eye vert-flipped")

# Compute pixel-space diff between candidate alignments and HDF5
def diff(a, b):
    return float(np.mean(np.abs(a.astype(np.int32) - b.astype(np.int32))))

if h5_agent.shape == sim_agent_init.shape:
    d_id   = diff(h5_agent, sim_agent_init)
    d_vf   = diff(h5_agent, np.flip(sim_agent_init, axis=0))
    d_hf   = diff(h5_agent, np.flip(sim_agent_init, axis=1))
    d_180  = diff(h5_agent, np.flip(np.flip(sim_agent_init, axis=0), axis=1))
    d_after_id   = diff(h5_agent, sim_agent_after5)
    d_after_vf   = diff(h5_agent, np.flip(sim_agent_after5, axis=0))
    print()
    print("== agentview pixel-MAE (HDF5 frame 0 vs SIM variants) ==")
    print(f"  identity (init):      {d_id:.2f}")
    print(f"  vertical-flip (init): {d_vf:.2f}")
    print(f"  horiz-flip (init):    {d_hf:.2f}")
    print(f"  180-rotate (init):    {d_180:.2f}")
    print(f"  identity (after 5):   {d_after_id:.2f}")
    print(f"  vert-flip (after 5):  {d_after_vf:.2f}")

    # Repeat for eye_in_hand
    e_id  = diff(h5_eye, sim_eye_init)
    e_vf  = diff(h5_eye, np.flip(sim_eye_init, axis=0))
    e_hf  = diff(h5_eye, np.flip(sim_eye_init, axis=1))
    e_180 = diff(h5_eye, np.flip(np.flip(sim_eye_init, axis=0), axis=1))
    print()
    print("== eye_in_hand pixel-MAE (HDF5 frame 0 vs SIM variants) ==")
    print(f"  identity:      {e_id:.2f}")
    print(f"  vertical-flip: {e_vf:.2f}")
    print(f"  horiz-flip:    {e_hf:.2f}")
    print(f"  180-rotate:    {e_180:.2f}")

# Pixel diff visualizations on row 2
axes[2, 0].imshow(np.abs(h5_agent.astype(int) - sim_agent_init.astype(int)).astype(np.uint8))
axes[2, 0].set_title("|HDF5 - SIM(init)| agent")
axes[2, 1].imshow(np.abs(h5_agent.astype(int) - np.flip(sim_agent_init, axis=0).astype(int)).astype(np.uint8))
axes[2, 1].set_title("|HDF5 - flip(SIM)|")
axes[2, 2].imshow(np.abs(h5_agent.astype(int) - sim_agent_after5.astype(int)).astype(np.uint8))
axes[2, 2].set_title("|HDF5 - SIM(after5)|")
axes[2, 3].imshow(np.abs(h5_agent.astype(int) - np.flip(sim_agent_after5, axis=0).astype(int)).astype(np.uint8))
axes[2, 3].set_title("|HDF5 - flip(SIM after5)|")

for ax in axes.ravel():
    ax.axis("off")

plt.suptitle(f"Image alignment check — {TASK_NAME}, init_idx={INIT_IDX}", fontsize=11)
plt.tight_layout()
out_png = os.path.join(PROJECT_ROOT, "diagnostics/baseline_recovery/image_alignment.png")
plt.savefig(out_png, dpi=110)
print(f"\nsaved → {out_png}")
