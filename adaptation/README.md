# BR-1 Task Adaptation

A minimal, generic starting point for adapting the released **Bagel-Robotics-1** model to a client's downstream task.

This is a standalone package inside the BR-1 repository. Clone the parent repository and work from this folder:

```bash
git clone https://github.com/bageldotcom/Bagel-Robotics-1.git
cd Bagel-Robotics-1/adaptation
```

Its dependencies, configuration, README and tests are contained here. The model implementation is installed from an immutable upstream revision; no edits to the parent package or root configuration are required.

The kit uses the pinned Bagel-Robotics-1 runtime and verifies the checkpoint and encoder asset hashes on download. Upstream components retain their own terms.

Implementation checks live under `checks/check_*.py` and are selected by this folder's pytest configuration. They are intentionally separate from the parent repository's normal test discovery. Run them from `adaptation/` with `python -m pytest -q`.

The recipe **jointly fine-tunes the full compact video expert and action expert**, together with the proprioception projection. VAE, text and image encoders stay fixed. The compact architecture is preserved; clients start from the shared BR-1 checkpoint rather than repeating pruning or pretraining.

**Training uses exactly 50% broad-exposure windows and 50% critical windows.** The trainer alternates one update from each pool. Broad windows cover the training trajectories on a 32-tick grid; critical windows are explicit, training-only annotations. Both pools use shuffled coverage cycles. Selected checkpoints are saved only after complete pairs of updates. See [the data contract](docs/DATA.md#the-5050-window-recipe).

```text
Client demonstrations + critical-window annotations
                    ↓
          validate and normalize
                    ↓
Shared BR-1 → joint video/action fine-tuning, 50/50 windows
                    ↓
       held-out replay → client task checkpoint
                    ↓
           generic prediction API
```

Start with [QUICKSTART.md](docs/QUICKSTART.md). [DATA.md](docs/DATA.md) defines the input format, and [CLIENT_PLAN.md](docs/CLIENT_PLAN.md) gives the concrete qualification and handoff plan.

```bash
cp configs/new_task.json configs/client.local.json
# Set the client's instruction and paths; export aligned NPZ episodes per docs/DATA.md.
# Edit examples/episodes.csv and examples/critical_windows.csv for the client's recordings.
python -m br1_adapt download --config configs/client.local.json
python -m br1_adapt index-data --config configs/client.local.json --source /path/to/raw_dataset --episodes examples/episodes.csv --critical examples/critical_windows.csv --raw
python -m br1_adapt prepare --config configs/client.local.json --source /path/to/raw_dataset
python -m br1_adapt validate --config configs/client.local.json
python -m br1_adapt plan-windows --config configs/client.local.json --output runs/window-plan.json
python -m br1_adapt train --config configs/client.local.json --output runs/first --smoke
python -m br1_adapt train --config configs/client.local.json --output runs/joint
python -m br1_adapt replay --config configs/client.local.json --output runs/base-test.json
python -m br1_adapt replay --config configs/client.local.json --checkpoint runs/joint/best --output runs/adapted-test.json
```

Installation, checkpoint download and dataset preparation are required before model operations. `configs/new_task.json` uses dual-arm EE16; `configs/single_arm.json` uses single-arm EE8 padded to the same model interface. Replace the generic instruction and paths with the client's values.

Broad windows are generated automatically; critical windows are client-reviewed start ticks with reasons. The package enforces their 50/50 mix and can preview the complete schedule without loading a model. Testing includes held-out action replay and a saved-observation prediction example. A client supplies its own recording/export integration and task-success or hardware evaluator.

The actual model stays in the pinned upstream dependency. No simulator, robot controller, cloud launcher, private recording or model weights are bundled.

**Validation:** the established joint architecture and 50/50 adaptation recipe are carried into this generic package. This repository is checked with targeted CPU tests, including native joint-loss parity, both-expert gradients, optimizer correctness and checkpoint reload. No full experiment is needed for this packaging task or has been launched. See [VALIDATION.md](docs/VALIDATION.md) for the exact evidence and limits. Full joint training needs substantial GPU and host memory; see the resource notes in the quickstart.

Upstream: [BR-1 source](https://github.com/bageldotcom/Bagel-Robotics-1/tree/5ee336773d06019ff3d260ac4a9124f69d7dd7f7) · [shared checkpoint](https://huggingface.co/bageldotcom/Bagel-Robotics-1/tree/399fa70b50987a2e7287e1fccf5294406aa4a647).
