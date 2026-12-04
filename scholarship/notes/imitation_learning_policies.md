# Imitation Learning Policies Study Notes

## 1. Action Chunking with Transformers (ACT)
- **Core Idea:** Predicts a horizon (*chunk*) of `k` future actions rather than a single next-step action, reducing compounding covariate shift.
- **Architecture:** Conditional VAE (CVAE) encoder during training + Transformer encoder-decoder over visual observations and proprioceptive state.
- **Temporal Ensembling:** Overlapping predicted action chunks are weighted exponentially to produce smooth real-time control commands.
- **Codebase Location:** `src/lerobot/policies/act/`

## 2. Diffusion Policy
- **Core Idea:** Models the conditional action distribution $p(a_{t:t+H} \mid o_t)$ via iterative denoising (DDPM / DDIM).
- **Strengths:** Naturally handles multimodal action distributions (e.g., going left or right around an obstacle) without mode averaging.
- **Codebase Location:** `src/lerobot/policies/diffusion/`
