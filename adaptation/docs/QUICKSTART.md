# Client workflow

## 1. Install

Use Linux, Python 3.10 and a BF16 CUDA GPU for model operations. Run the following commands from the standalone `adaptation/` folder, which contains its own `pyproject.toml`:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip 'setuptools>=77,<82'
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements-gpu.txt
python -m br1_adapt --help
```

The CUDA versions follow the [pinned upstream setup](https://github.com/bageldotcom/Bagel-Robotics-1/blob/5ee336773d06019ff3d260ac4a9124f69d7dd7f7/docs/EVALUATION.md). Check driver support on the actual machine. The package verifies the installed upstream model/runtime files against the pin before use.

For CPU schema development only, Python 3.10+ and `python -m pip install -e .` are sufficient; indexing, validation and window planning do not import Torch or load model weights. `python -m pip install -e '.[dev]'` adds numerical test dependencies. Camera conversion and the optional native tests need the pinned upstream installation and its import dependencies.

## 2. Configure and download the shared model

Copy `configs/new_task.json` or `configs/single_arm.json` to `configs/client.local.json`. Set the task instruction, local dataset/model paths, and actual coordinate-frame description. Paths resolve relative to the configuration file. The two examples have the same generic task instruction; their only difference is the robot/camera feature layout.

```bash
python -m br1_adapt download --config configs/client.local.json
```

This downloads the **pinned public BR-1 bundle**, matching compact architecture and normalization, plus separate Wan encoder/tokenizer assets. It verifies complete tensor hashes. The assets need about **45.7 GB**, excluding download cache, environments, training outputs and data. Existing assets can be reused by changing the paths; loading still verifies their identity.

The source pin is `5ee336773d06019ff3d260ac4a9124f69d7dd7f7`; the Hugging Face policy revision is `399fa70b50987a2e7287e1fccf5294406aa4a647`. The checkpoint identity and individual artifact hashes are in `src/br1_adapt/resources/base_model.json`. A model directory with only metadata is insufficient.

## 3. Prepare demonstrations

Implement the client's recorder/exporter against [DATA.md](DATA.md). Put the aligned episode NPZ files under a source directory. Copy and edit the two CSV templates in `examples/`: the episode inventory identifies independent recording groups and splits; the critical inventory identifies training-only start ticks and reasons. The CLI builds the manifest and calculates file hashes:

```bash
python -m br1_adapt index-data --config configs/client.local.json --source /absolute/path/to/raw_dataset --episodes examples/episodes.csv --critical examples/critical_windows.csv --raw
python -m br1_adapt prepare --config configs/client.local.json --source /absolute/path/to/raw_dataset
python -m br1_adapt validate --config configs/client.local.json
python -m br1_adapt plan-windows --config configs/client.local.json --output runs/window-plan.json
```

`index-data` checks the complete inventory before writing `dataset.json` and refuses to overwrite an existing manifest. Use `--synthetic` for generated fixtures; the trainer rejects them. `prepare` creates the configured dataset directory and refuses to overwrite an existing one. For already-composed canonical episodes, point the config's dataset at the source directory, omit `--raw`, and skip `prepare`. `validate` checks all episode hashes, the robot contract, split groups, timing, and critical windows, then derives normalization from the training split only.

`plan-windows` writes all scheduled episode/tick choices, pool sizes, unique-window counts and equal broad/critical update counts. It performs no training or model loading. Review that file before adapting. Critical-window importance is annotated by the client; the package does not claim to infer semantic criticality automatically.

For a CPU-only schema example:

```bash
python -m br1_adapt make-example --config configs/new_task.json
python -m br1_adapt validate --config configs/new_task.json
```

This creates clearly marked synthetic fixtures in `data/new_task`; the trainer rejects them. Use a different dataset path in the client configuration for real data.

## 4. Qualify, then train

```bash
python -m br1_adapt train --config configs/client.local.json --output runs/smoke --smoke
python -m br1_adapt train --config configs/client.local.json --output runs/joint
```

The smoke performs two **real-data** joint updates: one broad and one critical. It checks finite joint loss, nonzero gradients in both experts and finite global gradient norm, then evaluates generated actions. It exports no task checkpoint. Inspect the report and measured peak memory before starting the full run. These commands launch immediately; use the site's GPU scheduler when required.

Full training alternates broad/critical updates 1:1, uses separate video/action learning rates, preserves the native joint flow objectives and uses train-only normalization. If BF16 scheduler rounding produces a zero-weight objective, it redraws noise for the same scheduled window, with a bound of eight draws, and records the draw count. It never substitutes another pool or counts that draw as an optimizer update. The example learning rates and 500-update budget are starting settings to qualify, not a performance claim. The validation metric is generated normalized action MSE, using deterministic held-out windows and inference seeds. The best checkpoint is selected on validation only, at an even update count. The test split is never used for selection.

The optimizer uses **FP32 CPU master weights and AdamW states** with BF16 model parameters and GPU gradients. This avoids adding a distributed training stack. It transfers gradients and weights each update and can be slow. Checkpointing reduces activation memory.

Plan host RAM from `16 × trainable_parameter_count` bytes for masters, moments and staged gradients, plus a BF16 checkpoint copy, encoders, data and process overhead. The trainer checks Linux available host memory before creating the optimizer. A starting capacity envelope to investigate is a **large-memory GPU and at least 384–512 GiB host RAM**. This is an estimate, not a verified fit or throughput figure. The upstream 96-GB inference reference does not establish full joint training capacity. GPU allocation and cgroup limits still need site preflight. Distributed training and exact optimizer resume are outside this minimal implementation.

Outputs:

| Path | Meaning |
| --- | --- |
| `runs/joint/metrics.jsonl` | Losses, update number, broad/critical pool, episode and tick |
| `runs/joint/report.json` | Baseline/validation error, actual 50/50 counts, coverage, environment, source/data identity and status |
| `runs/joint/best/model.json` | Generic task/robot contract, normalization, step, sampling recipe and weights hash |
| `runs/joint/best/task_weights.pt` | Dense video/action/proprio tensors; approximately the combined expert weight size |

The selected task checkpoint contains full updated expert tensors, so it is large. It reuses the public base bundle and encoders at load time. Keep it in artifact storage, outside source Git. A partial/failed run or interrupted weight write must not be shipped as a qualified client result.

## 5. Compare held-out replay and predict

```bash
python -m br1_adapt replay --config configs/client.local.json --output runs/base-test.json
python -m br1_adapt replay --config configs/client.local.json --checkpoint runs/joint/best --output runs/adapted-test.json
python scripts/predict.py --config configs/client.local.json --checkpoint runs/joint/best --request observation.npz --output actions.npy
```

Replay uses the same original test manifest, first/middle/final windows and seeds for both checkpoints. The unadapted baseline uses the same client normalization as training; it is not the published benchmark score. MSE is an offline diagnostic, not task success. Record task-level outcomes separately using the client's fixed evaluation protocol.

The observation NPZ has `images` (causal history `[9,240,416,3]`) and `state` (measured EE8/EE16). `TaskPolicy.predict` returns raw absolute `[32,D]` predictions. The integration layer must validate quaternion norms, workspace/rate limits, timestamp freshness and gripper values before robot execution. It must maintain the 25-Hz observation timeline and reset the episode anchor. The example does not connect to hardware.

Prediction keeps the reference 32-action horizon, ten Euler steps and shift 1. The model API does not implement the controller's 16-action replan or temporal blending; those belong to the client's explicitly qualified executor. It has no asynchronous queue and should have only one active caller. Do not infer realtime control capability from inference throughput alone.
