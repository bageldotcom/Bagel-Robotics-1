# Generic data contract

This release adapts task behavior using the existing BR-1 **absolute end-effector** interface. It supports one or two arms. Joint-angle actions, delta actions, a different action rate, or another camera composition require a separate implementation and qualification.

For each arm the feature order is:

```text
x_m, y_m, z_m, qw, qx, qy, qz, gripper_opening_fraction
```

Use a documented robot base frame, meters, unit quaternions in scalar-first order, and `0=closed, 1=calibrated maximum opening`. Resolve quaternion sign discontinuities consistently through an episode. For two arms, concatenate left then right. A single arm occupies features 0–7; features 8–15 are absent, zero after normalization and excluded from the loss. At inference absent dimensions follow the native noisy-zero schedule and become exactly zero at the output.

`state[t]` is **measured robot state aligned with the observation**, not a copied command. `action[t]` is the demonstrated absolute command target associated with that tick. The exporter owns synchronization and this alignment; the package does not silently shift commands, repair dropped timestamps or resample recordings. Keep acquisition timestamps and calibration evidence in the client's original data store.

## Episode files

Every episode is an NPZ readable with `allow_pickle=False`, with exactly:

| Key | Shape/type | Content |
| --- | --- | --- |
| `images` | `[N,240,416,3]`, uint8 | Canonical composite RGB at 25 Hz |
| `state` | `[N,8]` or `[N,16]`, floating | Measured absolute robot state |
| `action` | Same shape as state | Demonstration command targets |
| `timestamp` | `[N]`, floating seconds | Strict 25-Hz timeline, 0.001-second tolerance |

At least 33 ticks are needed per episode to form a full action/video target window. Train/validation/test must have separate recording groups. Derived clips from the same original recording or session share a `group`; putting them in different splits is rejected. Exact duplicate file bytes are also rejected. Renaming or re-encoding duplicate content is not automatically detectable; clients must preserve original group identities.

For raw camera conversion, use `schema: br1-raw-episodes-v1` and episode NPZ keys `head`, `left_wrist`, `right_wrist`, `state`, `action`, `timestamp`. Camera arrays are `[N,H,W,3]` uint8 RGB and must be synchronized. Single-arm input omits `right_wrist`; the config explicitly chooses a black absent view. `prepare` calls upstream's exact bilinear/antialiased composition: a 480×640 head image next to two vertically stacked 240×240 wrist images, then resize to 240×416. Training and prediction must use this same composition and quantization.

NPZ is intentionally a small reference interchange format. It decodes an episode into host RAM. For very long recordings, add a memory-mapped/video-backed reader with the same contract before scaling; do not split a recording across evaluation boundaries.

## Dataset manifest

Clients can generate this manifest using `index-data` and the CSV templates under `examples/`. No manual hash calculation or JSON editing is needed. The episode CSV columns are `id,group,split,path`; paths are relative to `--source`. The critical CSV columns are `episode_id,tick,reason`. Review and replace the placeholder critical row. Use `--raw` when the episodes contain separate cameras; omit it for canonical composite episodes.

`dataset.json` sits alongside episode files. `contract` must equal the configuration's `task`, `fps`, `active_arms`, `coordinate_frame`, `gripper` and `camera_mapping` fields. File paths are relative to the manifest, remain inside its directory and have a SHA-256 hash.

```json
{
  "schema": "br1-episodes-v1",
  "synthetic": false,
  "contract": "REPLACE with an object containing the six task contract fields",
  "episodes": [
    {"id": "recording-001", "group": "session-a", "split": "train", "path": "episodes/001.npz", "sha256": "REPLACE"},
    {"id": "recording-002", "group": "session-b", "split": "validation", "path": "episodes/002.npz", "sha256": "REPLACE"},
    {"id": "recording-003", "group": "session-c", "split": "test", "path": "episodes/003.npz", "sha256": "REPLACE"}
  ],
  "critical_windows": [
    {"episode_id": "recording-001", "tick": 100, "reason": "Annotated precision-sensitive transition"}
  ]
}
```

The placeholder JSON above illustrates fields; `make-example` generates a complete runnable synthetic manifest. To build the real manifest, use `br1_adapt.io.task_contract(config(...))` and `br1_adapt.io.sha256(episode_path)` in the client's exporter. A critical start tick must satisfy `0 <= tick <= N-33`; it denotes the start of the 32-action window, not necessarily the exact event time. Add enough starts around each event to cover its approach and transition.

## The 50/50 window recipe

**Exactly half of optimizer updates use broad exposure and half use critical windows.** This is a ratio of window/update sources, not half of episodes or half of frames.

| Pool | Construction | Role |
| --- | --- | --- |
| Broad exposure, 50% | Every training episode, starts at 0,32,64,… plus the last fully valid start | Retain behavior across trajectories, including approaches and transitions |
| Critical, 50% | Explicit `critical_windows` entries, with episode, start tick and reason | Increase exposure to contact, precision-sensitive transitions, grasp/release changes, failure recovery, or client-defined important phases |

Training alternates `broad, critical, broad, critical, …`. Each pool is shuffled with the configured seed and consumed without replacement until exhausted, then reshuffled. Critical windows can overlap the broad grid; the two sampling roles are intentional. Broad exposure is uniform over this window grid, so longer episodes contribute more candidates. The report gives pool sizes and unique windows actually visited; a short budget does not imply complete broad coverage.

Run `python -m br1_adapt plan-windows --config configs/client.local.json --output runs/window-plan.json` to inspect the complete planned mixture before loading a model. The broad pool is automatic; the critical pool comes from the client's reviewed CSV annotations.

Use an even update budget and even validation cadence. This keeps **each selectable checkpoint** at a completed 50/50 pair. If a run fails between updates, retain its partial counts as incomplete; do not claim its prefix has the final ratio. There is no automatic failure retry or silent pool substitution.

Critical annotations must reference training episodes only, have nonempty reasons and unique episode/tick identities. Annotate before evaluation; do not inspect held-out outcomes to choose critical windows. Validation and test use deterministic held-out probes rather than the 50/50 training sampler.

## Temporal conditioning and targets

For a window beginning at tick `t`, causal condition frames are the episode's first frame plus eight frames at offsets `[-175,-150,-125,-100,-75,-50,-25,0]`. Before episode start, repeat the first frame. This produces nine frames and preserves the checkpoint's native history contract.

The **17-frame joint training target** consists of those nine frames plus eight demonstration frames at `t+[4,8,12,16,20,24,28,32]`. Action labels cover `t…t+31`. Joint training supplies future demonstration images to the video objective. The condition remains independently supplied causal history. Prediction never receives `video_target` or future action labels.

Terminal replay windows repeat the last available target image and action as storage padding; temporal masks remove those labels from loss/evaluation. Broad and critical training starts have complete future targets. Train-only min/max normalization is saved with the task checkpoint and reused at inference. It leaves out-of-range data visible instead of silently clipping it.
