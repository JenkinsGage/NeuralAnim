# Project: Topology-Invariant Rig Auto-Poser & In-Betweener

## Architecture Spec (Strict — Do Not Deviate)
- Model: Single Unified Masked Rectified Flow Transformer (`full_a100`: ~55M params, `d_model=512`, `8` layers, `8` heads, SwiGLU FFN; `pilot_l4`: ~25M params, `d_model=384`, `6` layers, `8` heads, SwiGLU FFN). No JEPA, no text encoder, no Spec-RoPE.
- State tensor `x` (noised): `(B, T, J, 13) = [p_root(3), R_canon_6d(6), v_root(3), contact(1)]`.
  - **Explicit Joint 0 convention**: Joint 0 stores world root delta $\Delta p_{\text{world}}$ (`0` when `T == 1`) in `x[..., 0, 0:3]` and world canonical 6D orientation in `x[..., 0, 3:9]`. Differentiable FK anchors Joint 0 at the origin `(0, 0, 0)` for all root-relative child positions `j >= 1`.
- Conditioning tensor `c` (unnoised): `(B, T, J, 19) = [rest_pos(3), bone_len(1), is_root(1), is_leaf(1), chain_u(1), mask_pos(1), mask_rot(1), mask_keyframe(1), target_pos(3), target_rot_6d(6)]`, plus `joint_role_ids` embedding (`nn.Embedding(12, 16)`, 70% full-rig dropout to `0=unknown` + 15% per-joint dropout during training) concatenated onto `c`.
- Lightweight Global & Per-Frame Tag Conditioning (summed into AdaLN-Zero: `c_global = e_tau + e_rig + e_rig_tag + e_anim_tag + e_root_vel`):
  - `rig_morphology_id` (7 classes: `0=none, 1=biped, 2=quadruped, 3=avian, 4=multi_limb, 5=serpentine, 6=other`) + `rig_build_id` (4 classes: `0=none, 1=light, 2=medium, 3=heavy`), 40% independent dropout to `none`.
  - `anim_tags` (16-dim multi-hot: 12 actions `[idle, walk, run, sprint, jump, sneak, attack, hit, fly, swim, turn, crouch]` + 4 styles `[realistic, stylized, heavy, injured]`), 50% dropout to zero.
  - Optional `target_root_vel` `(B, T, 3)` + `mask_root_vel` `(B, T, 1)` projected into per-frame AdaLN conditioning (50% dropout; strictly zeroed when `T == 1`).
  - Optional Classifier-Free Guidance (CFG) in offline `sample_heun` (`cfg_scale=1.0` default; disabled during live `T=1` Auto-Poser).
- Normalization: Initial root at origin, Y-up, facing +Z, scaled by geodesic topology diameter $D_{\text{topo}}$ (never height).
- Bone axes: Canonicalize each bone's rest frame (+Y along bone) and cache static $Q_{\text{dcc}} = (R_{\text{canon,rest}}^T R_{\text{dcc,rest}})$. Recover DCC local rotations in closed form.
- Packed shards: Static per-rig fields (`rest_pos`, `offsets_canon`, `offsets_dcc`, `Q_dcc`, `d_topo`) stored in `float32`; dynamic per-frame motion tensors in `float16` at 30 FPS; optional deform-tree sanitizer (default on) prunes zero-weight non-deforming leaf helpers when `skin_matrix` is present.
- Topology inductive bias (3 scales):
  1. Geodesic Graph Attention Bias $B^{(h)}$ from normalized shortest-path tree length `d_geo`, rest Euclidean distance `d_euc`, and discrete relation type (`self/parent/child/ancestor/descendant/sibling/other`). Do NOT use raw integer hop counts.
  2. Kinematic-Chain Pooling side-path on even layers (partition degree-2 chains deterministically -> mean-pool -> chain self-attention -> gated broadcast; pooled chain latents optionally exposed for paired twin consistency).
  3. Global rig embedding `e_rig` (attention-pooled rest pose) + flow time `e_tau` + lightweight tags + optional `target_root_vel` via AdaLN-Zero.
- Topology-breaking augmentations & sampling:
  - Online augmentations preserving exact world motion: collinear bone subdivision, fake rest-pose perturbation, random leaf pruning, random joint index permutation (Joint 0 fixed as root), root yaw, and bone-length scaling.
  - Paired topology-invariance consistency loss on 25% of training batches (matching Kinematic-Chain pooled latents and root-space trajectories on shared joints between clip $S$ and mutated twin $S'$ at the same $\tau$).
  - Major-chain-weighted Auto-Poser pin sampling (avoiding clustered fingertip leaves), morphology-balanced batching (biped capped at ~40–45%), and strict skeleton-level train/val split.
- Dual-speed support: Train with 30% `T=1` batches and 70% `T=16..64` batches; bypass Temporal Attention cleanly when `T=1`.
- Inference budget & post-processing:
  - Auto-Poser (`T=1`, `J<=96`): `<33ms` total on RTX 3070 Ti (`<1.5 ms/step` CUDA Graph Native BF16 at `T=1, J=64`, 4–6 steps cold / 2–3 warm-started) + 4-iteration Damped Least-Squares (DLS) IK pin/contact snapping.
  - In-Betweener (`T=16..120`, offline): 30–50 Heun steps with exact Rectified Flow bridge replacement hard-clamping, optional CFG, DLS IK contact cleanup, and `generate_seamless_loop()`.

## Hard Engineering Rules
1. Never mock or skip differentiable FK checks.
2. Every milestone must pass an automated local verification test on RTX 3070 Ti before moving to the next.
3. All training scripts must support BF16, joint-count length bucketing, Drive checkpointing every 20 min, and `--resume auto`.
