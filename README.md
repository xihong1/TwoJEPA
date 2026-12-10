# TwoJEPA — Hierarchical Latent World Model with an Inverse-Dynamics Bottom Head

**English** | [中文](README.zh-CN.md)

TwoJEPA is a two-level latent world model for embodied trajectory prediction:

- **Top (frozen):** a pretrained **ThinkJEPA** predictor. A vision-language model (VLM) is injected into a JEPA predictor through per-layer **FiLM**, and the predictor imagines the **future 32 latent frames** from the observed 32 frames.
- **Bottom (trained from scratch):** a lightweight **inverse-dynamics JEPA**. For every adjacent transition it takes the *current latent state* plus a *spatial cue of the (imagined) next frame*, and outputs

  ```
  [ next latent state (256) , action code (32) ]   # 288 dims
  ```

  The 32-dim action code is decoded into a **per-joint 3D pose residual (156 = 52 joints × 3)**, which is added to the previous pose. Rolling this over 32 steps reconstructs the future trajectory. The action is therefore a **residual on top of the previous pose**, exactly as in the original design note.

Only the bottom head is trained; the ThinkJEPA backbone and the V-JEPA encoder are **frozen**.

---

## Results (EgoDex, validation split = 139 clips)

Metrics are computed on **world-space 52-joint trajectories** (the same metric as ThinkJEPA).

| Method | Selected epoch | ADE ↓ | FDE ↓ | acc@5cm ↑ |
|---|---|---:|---:|---:|
| **TwoJEPA** (frozen top + bottom inverse-dynamics head) | 17 | **0.0364** | 0.0856 | **0.761** |
| TwoJEPA (final) | 40 | 0.0382 | 0.0876 | 0.752 |
| ThinkJEPA baseline (same top, original jointly-trained head) | 161 | 0.0663 | **0.0743** | 0.397 |

Highlights:

- **ADE −45%** and **acc@5cm +92%** versus the original baseline.
- **FDE +15% (worse)**: the residual action roll-out accumulates drift over the full 32-step horizon — an expected trade-off (long-horizon error compounding).
- Training on the **top-predicted** future distribution (phase 2) clearly beats training only on observed adjacent frames (phase 1).

See [`results/summary.md`](results/summary.md), [`results/metrics.json`](results/metrics.json), and [`results/validation_results.md`](results/validation_results.md).

---

## Method

### Data / tensors

- Cache: 32 observed frames + 32 future frames per clip; frozen V-JEPA patch latents `[T, 256 patches, 1024]` (tubelet = 2, aligned to frames).
- Pose: EgoDex `QUERY_TFS` = **52 joints**; camera-space positions `[T, 52, 3]`.

### Top: frozen ThinkJEPA (forward world model)

`CortexGuidedVideoPredictor` (12 layers, 384-d, 6 heads) predicts the 32 future latent frames. VLM features are fused per layer with a 4-way FiLM signature:

```
sig = [s_old, s_new, |s_old − s_new|, s_old ⊙ s_new]
γ, β = MLP(sig);   h ← h · (1 + tanh(g)·γ) + tanh(g)·β
```

### Bottom: inverse-dynamics JEPA (`cache_train/twojepa_head.py`)

```
h_t     = StateProj( mean_patch(z_t) )                 # 1024 → 256, frozen orthogonal
g_t     = StateProj( mean_patch(z_t') )                # "future frame" latent
[ĥ, â]  = Predictor( h_t ; FiLM(h_t, g_t) )            # 256 + 32 = 288
Δp̂_t    = W · â                                        # 32 → 156
p̂_t     = p̂_{t−1} + Δp̂_t
```

- **FiLM** uses the same 4-way signature as the top model, but the conditioning is `[current latent, future-frame latent]` instead of VLM tokens.
- **Spatially-aware action pathway:** a frozen patch projection (`1024→64`) + average pooling onto a **4×4 grid**, plus the **grid difference between the future and previous frame** (motion cue), is fed to the action MLP. This fixes the collapse to “always predict zero motion” that plain mean pooling suffered from.
- **Anti-collapse:** the state projection is frozen (orthogonal) and the next-state target is the same frozen projection of the ground-truth next frame.
- **Loss:** scale-normalized MSE on the next latent state + scale-normalized MSE on the pose residual:

  ```
  L = λ_h · MSE(ĥ, P(h_GT)) / E‖P(h_GT)‖²
    + λ_a · MSE(Δp̂, Δp_GT) / E‖Δp_GT‖²
  ```

  (Raw magnitudes differ by ~10⁷×, so normalization is required.)

### Two-phase training (backbone frozen)

| Phase | “Future frame” used as guidance | Supervision |
|---|---|---|
| 1 (epochs 0–9) | ground-truth adjacent frames inside the observed window | GT next latent + GT pose residual |
| 2 (epochs 10+) | **top-predicted** future latents (free-running bottom roll-out) | GT future latent + GT pose residual |

---

## Repository layout

```
TwoJEPA/
├── cache_train/
│   ├── twojepa_head.py          # NEW: bottom inverse-dynamics JEPA head
│   └── thinker_train.py         # ThinkJEPA trainer + `--twojepa` branch
├── scripts/train.sh             # launcher (adds TwoJEPA env passthrough)
├── run_twojepa.sh               # 4-GPU EgoDex training entry point
├── results/
│   ├── summary.md
│   ├── metrics.json
│   ├── validation_results.md
│   └── latent_metric_curves.png
└── docs/method_analysis.html    # feasibility / risk analysis (Chinese)
```

## Setup & training

TwoJEPA reuses the ThinkJEPA training environment (Python 3.11, PyTorch 2.10+cu128, V-JEPA2) and the released EgoDex causal cache. Because this repository contains only the TwoJEPA-relevant files, place these files inside a ThinkJEPA checkout (which provides `vjepa2/`, the dataset loader, etc.), then run:

```bash
export BUNDLE=/path/to/thinkjepa_iso        # supervision_hdf5/ + cache/ + manifests/
export INIT_PREDICTOR_FROM=/path/to/ThinkJEPA/ckpt_best.pt   # frozen top predictor
GPU_LIST=0,1,2,7 bash run_twojepa.sh
```

Key options:

- `--twojepa_stage1_epochs` (default 10): observed-window warm-up epochs.
- `--twojepa_hidden` (256), `--twojepa_action_dim` (32), `--twojepa_pose_dim` (156).
- `--twojepa_free_running` (1 = autoregressive latent roll-out).
- `--freeze_predictor --init_predictor_from <ckpt>` to reuse the trained top model.

## Notes & limitations

- The comparison to the original ThinkJEPA head is **not a clean ablation**: it also changes the action parameterization (residual) and adds the spatial action pathway.
- ADE improves while FDE worsens — an honest signal of long-horizon drift from residual roll-out.
- Evaluated with the last observed camera extrinsics held fixed across the horizon (same protocol as the baseline).

## Attribution

This work builds on **ThinkJEPA** (Haichao Zhang et al., Northeastern University; https://github.com/Hai-chao-Zhang/ThinkJEPA). The top model, the training pipeline, the V-JEPA2 subtree, and the EgoDex data pipeline are theirs. See `LICENSE` and `NOTICE`. The TwoJEPA bottom head and the two-phase inverse-dynamics training branch are the new contributions in this repository.
