# Concrete client pilot and release plan

The deliverable is a generic task-adaptation repository using the public compact BR-1 policy. The established recipe jointly trains the dense video expert, dense action expert and proprioception projection with **50% broad exposure / 50% critical training windows**. The architecture-level pipeline has already been verified by the model team; this packaging task checks implementation correctness without launching a full experiment. The plan below describes a client's eventual use of the package.

| Stage | Work | Completion evidence |
| --- | --- | --- |
| 1. Freeze the client interface | Choose single/dual-arm EE features, base frame, gripper calibration, camera mapping and one fixed task instruction; pin source and shared checkpoint | Config and model hashes; inspect an observation/command alignment sample |
| 2. Prepare demonstrations | Export aligned 25-Hz measured state, command targets and RGB; split by original recording/session; annotate training-only critical windows | `validate` passes, train-only normalization, reviewed critical annotations |
| 3. Qualify the runtime | Install on a clean Linux GPU machine, verify full base/encoder hashes, run the two-update smoke | Finite losses, nonzero gradients in **both** experts, measured RAM/VRAM/runtime, one broad + one critical update |
| 4. Adapt and compare | Run even-budget joint training; inspect paired window counts and coverage; select using validation; compare base and selected weights on the sealed test split | Complete run report, 50/50 counts, source/data identities, held-out replay report, no test-driven checkpoint selection |
| 5. Test the actual downstream task | Integrate `TaskPolicy` with a separately validated executor; fix resets, conditions, timing, success definition and trial budget before comparison | Baseline/candidate task outcomes, failures/interventions, observed-to-executed-action latency and completion rate with trial counts |
| 6. Hand off a client release | Re-run installation and prediction from a clean machine; package source and dense task weights separately | Reproducible setup, checksums, dependency/license notices, measured supported hardware, model card and known limitations |

For an initial data-collection proposal, collect independent sessions spanning the client's expected conditions, reserve complete sessions for validation/test, and review all critical-event annotations. Choose episode counts from coverage and variability rather than promising a fixed number will suffice. The loader requires at least one recording group in each split; that is a software minimum, not evidence of generalization.

On a client's new GPU environment, a **two-update joint smoke** can check installation and memory before their adaptation run. It is not a requirement to repeat a full experiment to review this package. Do not change learning rates, instruction, critical annotations and evaluation conditions together after looking at test outcomes. Preserve the base baseline under the same client preprocessing/normalization and inference settings.

The current CLI replay measures generated action errors at first/middle/final held-out windows. Before a commercial task-success claim, extend evaluation to the client's independently specified trajectory coverage and task outcomes. Set acceptance thresholds before testing: for example, a target completion rate over a predeclared number of trials, acceptable safety-stop/intervention rate, and a maximum measured observation-to-execution age. Those values depend on the actual client task and executor.

## What to give clients

- The source repository or source ZIP, generic config, quickstart, input format and tests.
- The pinned public base-model download manifest; clients download the shared BR-1/encoder assets once.
- For an adapted model, `best/model.json` and `best/task_weights.pt`, transferred through artifact storage. The task model remains tied to its compact base and encoder assets.
- A short model card recording the supported robot/input contract, training data scope, 50/50 pool sizes and counts, selected update, hardware measured, held-out replay, actual task trials and limitations.

Source weights are about 29 GB for the two released experts before client training. Full dense adaptation also produces a large task checkpoint. Keep raw demonstrations, recordings, credentials and training output outside source Git. Upstream components and assets retain their own terms.

## Scope of this minimal implementation

Included: pinned shared checkpoint loading; CSV manifest creation; raw-camera conversion; generic EE8/EE16 data contract; causal history; train-only normalization; a deterministic 50/50 sampler with a no-model preview; joint video/action loss; CPU AdamW offload; gradient checks for both experts; validation selection; held-out replay; dense checkpoint loading; and a saved-observation prediction example.

The implementation review uses CPU tests and the pinned native model implementation. This repository has not itself run full-size CUDA training; no new experiment is part of this packaging task. A client still needs environment-specific memory/latency measurements and task-specific outcomes when making claims about their own deployment. The code does not provide distributed training, exact optimizer resume, a LeRobot dataset adapter, a simulator integration, or a hardware executor. Add an integration only when a client needs it and qualify its observation/action contract separately.
