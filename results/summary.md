# TwoJEPA — EgoDex Results Summary

Frozen top = ThinkJEPA predictor (`thinkjepa_4gpu_b4ga4_seed42/ckpt_best.pt`, epoch 161).
Bottom = `TwoJEPABottomHead` (256-d state + 32-d action + 4×4 spatial action pathway), trained 40 epochs
(10 observed-window warm-up + 30 on top-predicted future latents), 4×GPU (0,1,2,7), global batch 64.

## Headline (validation split, 139 clips)

| Method | Epoch | ADE ↓ | FDE ↓ | acc@5cm ↑ |
|---|---:|---:|---:|---:|
| **TwoJEPA (best)** | 17 | **0.0364** | 0.0856 | **0.761** |
| TwoJEPA (final) | 40 | 0.0382 | 0.0876 | 0.752 |
| ThinkJEPA baseline (same top, original head) | 161 | 0.0663 | **0.0743** | 0.397 |

Relative to baseline: **ADE −45.1%**, **FDE +15.3%**, **acc@5cm +91.8%**.

## Curve highlights

- Phase 1 (epochs 1–10, ground-truth adjacent frames): val ADE oscillates 0.044–0.076.
- Phase 2 (epochs 11–40, top-predicted future latents): val ADE drops to ~0.039 and stays ~0.038.
- Converges around epoch 15–17; epochs 18–40 plateau.
- Action loss (scale-normalized) dropped from ~2.5 to ~0.92 after adding the spatial action pathway
  (the previous mean-only version plateaued at ~1.01, i.e. "predict zero motion").

## Interpretation

- Positive: the frozen-top + inverse-dynamics bottom design is viable; average and per-joint accuracy improve substantially.
- Trade-off: FDE worsens — residual action roll-out over 32 steps accumulates drift (long-horizon compounding).
- Caveat: not a clean ablation vs. the baseline (also changes action parameterization and adds spatial features).

## Artifacts

- `metrics.json` — full per-epoch logs, best checkpoint metadata.
- `validation_results.md` — run config + selected checkpoint summary.
- `latent_metric_curves.png` — latent prediction metric curves.
