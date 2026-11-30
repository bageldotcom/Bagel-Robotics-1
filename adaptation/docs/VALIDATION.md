# Implementation validation

The joint full-architecture adaptation pipeline and 50/50 broad/critical recipe are established by the model team. This package review checks the generic implementation, not a new scientific experiment.

Local verification updated on 2026-11-29:

- **26 CPU checks passed**, including actual upstream tiny video/action models, native mixed attention, joint objective parity for full EE16, and backward gradients reaching both experts with activation checkpointing enabled.
- BR-1 compatibility aliases resolve the exact pinned native model, preserve public policy-factory arguments, retain all 54 source hashes, and reject changed source content. Encoder resolution preserves the complete native asset metadata and checkpoint identity. Download metadata is resolved temporarily without modifying the packaged manifest.
- A source naming check requires original component-name references to appear only in license notices.
- Client CSV indexing, single/dual-arm raw-camera conversion, canonical data validation and a no-model 50/50 schedule preview are exercised end to end. Invalid held-out critical annotations are rejected before a manifest is written.
- Masked action loss excludes absent features and terminal padding.
- CPU FP32 master-weight AdamW matches standard FP32 AdamW across multiple updates with separate video/action learning rates.
- Single-arm denoising projects absent features to the original noisy-zero trajectory before each prediction, and produces seeded repeatable outputs.
- Broad/critical sampling alternates exactly 50/50, covers each pool without replacement before reshuffling, and rejects held-out critical annotations.
- Dataset checks cover causal history, future targets isolated from observation inputs, train-only statistics, normalization round trips, timing, quaternion signs, split leakage and changed file hashes.
- Dense video/action/proprio checkpoint tensors reload correctly; a changed checkpoint fails its hash check.
- Synthetic schema creation and validation work through the CLI. Synthetic data cannot enter the trainer.
- The installed upstream implementation matches the 54 recorded model/runtime file hashes.
- Public checkpoint metadata was downloaded and hash-verified at the corrected immutable revision. The public index exposes the original video/action tensor hashes; encoder index sizes and LFS hashes match their pinned manifest.

The local numerical environment was macOS arm64, Python 3.12, Torch 2.15.0, NumPy 2.5.5 and pytest 9.2.0. Native import checks used the pinned BR-1 source. The documented Linux GPU environment follows upstream's Torch 2.11.0/CUDA 13.0 pins and was not installed or executed here.

No full-size model tensors were downloaded, no GPU training or simulator experiment was launched, and no physical robot was controlled. These tests establish their specific implementation checks; they do not guarantee the absence of every bug or establish performance on a client's task. The tiny native test uses random small expert weights and prepared latents, so full encoder/checkpoint loading remains an environment integration check.

Run the checks with:

```bash
python -m pip install -e '.[dev]'
python -m pytest -q
python -m compileall -q src scripts checks
python scripts/package_source.py
```

The native tiny-model test runs when the pinned upstream dependency and its import dependencies are installed; otherwise it is explicitly skipped. Full-size model assets are never required for the CPU test suite.

Checks use `checks/check_*.py`, configured only in this folder's `pyproject.toml`, so ordinary parent-repository test discovery does not collect this separate package's checks.
