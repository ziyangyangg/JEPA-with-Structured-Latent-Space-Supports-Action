# LIBERO data sources and annotation contract

[Home](../README.md) · [Architecture](ARCHITECTURE.md) · [Clock audit](../reports/libero_clock.json) · [Data skill](../.agents/skills/exwm-data-training/SKILL.md)

Three inputs have distinct provenance. The public LIBERO demonstrations supply native recordings. LIBERO-Plus supplies evaluation cases. The signed D293 training view adds project-specific verification that is absent from the public files. This repository distributes code, hashes and aggregate checks.

## Public LIBERO demonstrations

The [upstream LIBERO repository](https://github.com/Lifelong-Robot-Learning/LIBERO) documents the download script. The [40-task catalog](../configs/libero40.json) records each suite, task UID, BDDL hash, public relative path, byte count and LFS SHA-256. The source is [yifengzhu-hf/LIBERO-datasets at the pinned revision](https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets/tree/f13aa24a3da8c43c7225569f28c562979fa0e35a). Suite indices refer to the source order. Use the UID when matching a reordered benchmark.

Install the upstream simulator separately from this project. Inside that checkout, run the upstream command for an authorized suite, for example `python benchmark_scripts/download_libero_datasets.py --datasets libero_spatial --use-huggingface`. Check the downloaded hash against the pinned catalog. A newer revision can be valid upstream and still be incompatible with this release.

Back in EX-WM, point `LIBERO_DATA` at the folder containing the suite directories. All inspection commands below are read-only.

```bash
python -m benchmarks.libero
python -m benchmarks.libero --root "$LIBERO_DATA" --suite libero_spatial --index 0
python -m tools.audit_libero --root "$LIBERO_DATA" \
  --suites libero_spatial libero_object libero_goal --metadata-only
```

The single-file command verifies the full file digest by default. The last command explicitly skips that digest to reproduce the clock audit. It still reads the commands, simulator time, joint and finger coordinates and checks RGB array storage. No pixels are decoded. These checks do not grant training permission.

### The one-row shift

Across the examined Spatial, Object and Goal files, `obs/joint_states[t]` and `obs/gripper_states[t]` agreed with `states[t+1,1:10]` to absolute tolerance 1e−8. Each compared interval lasted 50 ms. [Reproducible counts](../reports/libero_clock.json) follow.

| Suite | Demos | Adjacent pairs | Next only | Same only | Ambiguous / neither |
|---|---:|---:|---:|---:|---:|
| Spatial | 500 | 61,750 | 61,750 | 0 | 0 / 0 |
| Object | 500 | 74,007 | 74,007 | 0 | 0 / 0 |
| Goal | 500 | 63,228 | 63,228 | 0 | 0 / 0 |
| **Total** | **1,500** | **198,985** | **198,985** | **0** | **0 / 0** |

This supports the joint-state clock on these files. It does not establish the RGB clock, command polarity, realized controller target, applied force or wrist extrinsics. The last row has no next-state comparison. Keep the native indices, test action alignment by replay and test camera timing separately before constructing causal windows. The Long suite is catalogued, excluded from this audit and remains subject to the split policy.

### From raw evidence to a usable row

| Field | Storage or derivation | Acceptance condition |
|---|---|---|
| Native observations | `data/demo_i/obs/agentview_rgb` and `eye_in_hand_rgb`, each `uint8[T,128,128,3]` | Verify camera orientation, pixel layout and observation boundary using an independent replay or a trusted frame receipt |
| State | `states [T,S]`, `joint_states [T,7]`, `gripper_states [T,2]` | Monotone 20 Hz clock and unambiguous boundary. A missing successor stays unavailable |
| Command | `actions [T,7]` in native order | Verify Panda OSC_POSE, sign, scale, issued interval and expert permission before BC. Retain the original float values |
| Language | Original task definition, released instruction or approved correction | Record exact instruction source and hash. Do not silently rewrite or infer it from future object motion |
| Future observations | Same episode and camera, actual subsequent boundary | Only the teacher reads future pixels. Require a continuous signed prefix, matching time and command history |
| Execution | Actual controller target, flags, realized motion, substeps when measured | A stored command is insufficient for a measured execution claim. Record absent fields and rejection reasons |

## D293 · project-specific fit view

This is the Spatial task of moving the black bowl between the plate and the ramekin onto the plate. The task definition and tokenizer are pinned in [task.json](../exwm_joint/task.json). The fit view contains 100 ancestors, 744 short roots and 11,076 long roots after history checks. The [30 training files](../exwm_joint/fit_files.json) are obtained only through a separately authorized mirror. [Preparation commands](../.agents/skills/exwm-data-training/references/data.md) and [statistics](DATA_ANALYSIS.md) document the exact scope.

For D293, `Fit.batch` returns observation, prior roots, issued physical records and detached future teachers. `signed_views(root, records)` in [annotation.py](../exwm_joint/annotation.py) constructs the following five uses. A single physical row can supply several uses with different masks.

| Use | Teacher | Missing evidence rule |
|---|---|---|
| BC | Verified expert commands `[B,H,7]` and prefix validity | Recovery labels begin at authorized takeover. Policy failures and intervention commands do not become expert actions |
| Trajectory | Bound object origins, rotations, tool and finger motion | Establish correspondence at H0. No future rematching. Six derived rigid points are correlated readouts |
| Jacobian | Same-snapshot state A and action B interventions | D293 returns None for both. Keep model JVP/VJP separate from experimental directions |
| Code | INTENT, continuous and discrete OSC, velocity, angular velocity and verified events | Measured SCENE/RELATE data, derived fields and predicted effects have distinct provenance |
| Joint | Matched physical unit, time, branch, horizon, prefix and task | Missing reward and episode outcome remain absent. A supervised loss is not a reward |

D293 global events are single-finger touch, bilateral touch, strict slip, release, physical empty grasp and plate contact. Each interval has separate validity. In particular, the current training pool contains no verified positive empty grasp. The [data analysis](DATA_ANALYSIS.md) reports the denominators.

For a new intervention, restore the same world, controller state, clock, random state and prefix. Record nominal repeats, positive and negative commands at two doses, and execution receipts. Keep state and action perturbations distinct. Screen each coordinate for replay, signal, symmetry, contact mode and dose consistency. Unstable or switching contacts retain finite effects. `directional_review` implements the numerical screen only. It never changes training authorization. Keep causal evidence attached to Code and joint supervision.

## LIBERO-Plus

Use the [official benchmark and setup instructions](https://github.com/sylvestf/LIBERO-plus) and [upstream assets](https://huggingface.co/datasets/Sylvest/LIBERO-plus). Both simulator projects import as `libero`. Use separate environments and pin each evaluator commit, asset revision and instruction file. Official perturbations, initial states and labels stay out of training. See [the evaluation contract](BENCHMARKS.md) for running the task adapter and comparing results.
