<p align="center">
  <img src="docs/assets/overview.svg" alt="EX-WM, a structured latent world model with alternative predicted object trajectories" width="100%">
</p>

<h1 align="center">JEPA with Structured Latents for Robot Action</h1>

<p align="center">
  <a href="docs/ARCHITECTURE.md"><strong>Architecture</strong></a> ·
  <a href="docs/DATA.md"><strong>Data &amp; labels</strong></a> ·
  <a href="docs/api/README.md"><strong>API reference</strong></a> ·
  <a href="docs/RUNBOOK.md"><strong>Training</strong></a> ·
  <a href="docs/BENCHMARKS.md"><strong>Evaluation</strong></a> ·
  <a href="docs/README.zh-CN.md"><strong>中文指南</strong></a>
</p>

**Does a robot choose a better action when it can query the predicted motion of the objects it touches?** EX-WM studies this question with a joint-embedding predictive architecture. It represents a scene with 32 structured latent rows, proposes eight control steps and predicts how alternative commands change the same initial scene.

The policy reads language and observation latents. The world accepts language, a candidate command sequence, or both. A typed [World Code](exwm_joint/code.py) keeps intent, proposed actions, specified commands and predicted consequences distinguishable throughout a rollout.

> [!IMPORTANT]
> **Research release · LIBERO and LIBERO-Plus.** The CPU example and public tests need no checkpoint. The signed training path currently covers one LIBERO task. The benchmark adapters check task catalogs and paired reports. This release includes no pretrained policy, private demonstrations or leaderboard scores.

## Run a forward pass

Use Python 3.11. The small example starts from synthetic visual and text embeddings. It runs the real query blocks, physical transition, rigid readout and Jacobian products on CPU.

```bash
git clone https://github.com/ziyangyangg/JEPA-with-Structured-Latent-Space-Supports-Action.git exwm
cd exwm
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-cpu.txt
python -m examples.quickstart
python -m pytest -q
```

| Output | Shape in the example | Meaning |
|---|---|---|
| Action plan | `[1, 8, 7]` | Six OSC axes and a binary gripper |
| Future latent | `[1, 2, 32, 96]` | Two candidate futures from a common observation |
| 3D trajectories | `[1, 2, 9, 19, 6, 3]` | H0 through H8, 19 bodies, six attached points, XYZ in metres |
| H2 action JVP | `[2, 32, 96]` | Local response of the future latent to a continuous command perturbation |

See the [complete example](examples/quickstart.py) and [input contracts](docs/ARCHITECTURE.md). The Jacobian is a derivative of the model. Independent intervention data is needed to establish its physical accuracy.

## Trace one decision

1. [Encode](exwm_core/model/encoder.py) two camera views and robot history. [Form](exwm_core/model/latent_formation.py) a single reusable state with explicit body, controller, visual and context rows.
2. [Propose](exwm_joint/model.py) a task-conditioned future and action sequence. Only selected ablations let actions attend to predicted states at 100 and 400 ms.
3. [Roll out](exwm_core/model/predictor_v9.py) one or more specified commands using the same initial conditions. Compare the goal with the resulting object motion. The final policy proposal can itself be rolled out as a candidate.
4. [Read out](exwm_joint/code.py) trajectories, contacts and relative geometry. [Differentiate](exwm_core/model/predictor_linear.py) the same transition for small perturbations. Use a full nonlinear rollout across contact or gripper changes.

## Four experiments, one shared world

| Model | Action reads predicted world | Goal world reads earlier action draft | Question |
|:---:|:---:|:---:|---|
| **M00** | — | — | What does shared training alone provide? |
| **M10** | ✓ | — | Does querying a predicted future help the policy? |
| **M01** | — | ✓ | Does a self-generated draft improve the goal forecast? |
| **M11** | ✓ | ✓ | Do the two directions reinforce each other? |

The [experiment registry](configs/experiments.json) includes ten additional controls. A separate [frozen-weight comparison](tools/frozen_query.py) removes the future read at inference. The [experimental protocol](docs/ABLATIONS.md) defines parent-level pairing, exposure counts and decision criteria.

## Work with data

| Source | Available here | Access boundary |
|---|---|---|
| [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) | [40-task file catalog](configs/libero40.json), HDF5 clock checks, suite adapter | Public source files are acquired separately |
| [LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus) | 10,030-task catalog validator, per-task language callback and paired result audit | Install the official evaluator separately. Keep perturbations evaluation-only |
| D293 · LIBERO Spatial | [Verified reader](exwm_joint/fitpack.py), geometry and dynamics training, joint training | Requires the authorized, fit-only pack. 100 ancestors and 11,820 eligible windows |

```bash
python -m benchmarks.libero
python -m exwm_joint.plan
```

[Data provenance and annotation rules](docs/DATA.md) explain which observations, commands and future labels can be combined. [Training instructions](docs/RUNBOOK.md) cover acquiring assets, verification, distributed execution, resume and offline measurement. [Observed data limitations](docs/DATA_ANALYSIS.md) include rare rotation, unmatched physical derivatives and substantial window overlap.

## Navigate the code

| Start here | Responsibility |
|---|---|
| [`exwm_joint/`](docs/api/joint.md) | Public policy interface, conditioning, Code, losses, training, inference and comparison |
| [`exwm_core/bridge/`](docs/api/bridge.md) | Calibration, model assembly, signed observation windows and teacher alignment |
| [`exwm_core/model/`](docs/api/foundation.md) | Versioned encoder, latent formation, rigid dynamics and differential operators |
| [`benchmarks/`](docs/api/libero.md) | LIBERO clocks, tasks, and the calibrated policy callback |
| [`tools/`](docs/api/tools.md) · [`tests/`](docs/api/tests.md) | Reproduction scripts, shape checks, leakage tests and diagnostics |

The [research note](docs/RESEARCH.md) derives the model and states the hypotheses. The [evidence log](reports/README.md) separates real fit-set diagnostics from synthetic tests. Follow the [contributor guide](CONTRIBUTING.md) to change a module and refresh its linked API documentation.

## Research context

The project builds on questions studied in [V-JEPA 2](https://arxiv.org/abs/2506.09985), [JEPA-WMs](https://github.com/facebookresearch/jepa-wms), [La-JEPA](https://arxiv.org/abs/2611.08156) and [reciprocal world-action pretraining](https://arxiv.org/abs/2612.00657). Our empirical question concerns the contribution of **object-level physical predictions** to action quality under a fixed control budget. See the [comparison protocol](docs/BENCHMARKS.md) for the evidence required to support such a claim.

Dataset and weight licenses remain with their original providers. See [third-party notices](NOTICE.md) for asset sources and reuse boundaries.
