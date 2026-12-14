# Fitting status (Phase B)

**The fitting pipeline is not yet finalized.**

This includes:

- `lib/fitting.py` — PCA projection, Umeyama alignment, head-pose fitting, MediaPipe/OpenCV landmark detection
- **GNM Fit To Landmarks** — photo or JSON → GNM params
- Pose fitting helpers used by **GNM Extract Identity From Photo**, **GNM Drive Expression**, and **GNM Animate Portrait**

## What works today

- Loading GNM's 68-point barycentric landmark layout
- Projecting model landmarks to image space (**GNM Project Landmarks**, **GNM Landmark Overlay**)
- A first-pass iterative fit from detected 2D landmarks

## What is still WIP

- Robust identity/expression separation from a single photo
- Consistent results across pose, lighting, and detector choice (MediaPipe vs OpenCV)
- Solver defaults (`regularization`, identity vs expression toggles)
- Parity with Google's `gnm_head_demo.ipynb` fitting quality

Expect breaking changes until this phase is marked stable in the README.
