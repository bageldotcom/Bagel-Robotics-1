# Source and model identity

Reviewed on 2026-11-29.

| Input | Pin |
| --- | --- |
| BR-1 implementation | [bageldotcom/Bagel-Robotics-1, `5ee3367`](https://github.com/bageldotcom/Bagel-Robotics-1/tree/5ee336773d06019ff3d260ac4a9124f69d7dd7f7) |
| Released policy bundle | [Hugging Face revision `399fa70`](https://huggingface.co/bageldotcom/Bagel-Robotics-1/tree/399fa70b50987a2e7287e1fccf5294406aa4a647) |
| Shared checkpoint identity | `790bffc9464fa7a026aa43b217aec2033d186895cad643166daa0bcc01914d5c` |
| Video expert parameter count | `12,468,409,664` |
| BR-1 encoder/tokenizer assets | Revision `04824ddb3aae11f13db50984ed7d540c3b77dd9f`; the repository is resolved from the pinned BR-1 runtime. |

The artifact manifest starts from the pinned upstream inference configuration and retains every file hash and encoder identity. Its Hugging Face revision is corrected to the reachable immutable revision above: the upstream-configured revision returned 404 during verification. The current public index reports the same video/action SHA-256 identities and sizes; all four small checkpoint metadata files were downloaded and their hashes verified. The encoder revision resolves and its indexed file sizes and LFS hashes match. Full model tensors and encoder bytes were not downloaded in this preparation.

`upstream.json` records package-relative path identities and content hashes for the same 54 reviewed model/inference source files. Each path identity is the SHA-256 of the POSIX package-relative path; each value is the file's SHA-256. Semantic bindings expose the joint model through a BR-1 compatibility alias. Source integrity checks cover all 54 files, including the runtime's encoder metadata. Changing the dependency requires updating that record and requalifying joint loss, camera processing and inference.

The compatibility layer uses the runtime's public policy factory and resolves the native joint model by its verified source binding. It preserves the existing runtime symbols and computations. Encoder repository coordinates are read from that verified runtime, checked against the unchanged revision and file hashes, and resolved temporarily during download. The adaptation package does not rename remote repositories or change the model/encoder assets.

This repository's integration code calls upstream implementations. `joint.install_masked_loss` reconstructs the native joint method on one model instance, replacing only its action-error reduction to exclude absent feature dimensions. It fails on a changed reduction and does not edit the upstream files. The video loss, noise schedules, mixed attention and model architecture remain the native implementations. The generic joint video target timeline follows upstream's `bagel_robotics/_internal/data/data.py` history-plus-future construction.

Upstream components and assets retain their own terms.
