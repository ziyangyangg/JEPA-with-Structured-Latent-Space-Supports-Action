# LIBERO and LIBERO-Plus evaluation

[Home](../README.md) · [Data](DATA.md) · [Task adapter](../benchmarks/libero.py) · [Policy callback](../benchmarks/policy.py) · [Pairing code](../exwm_joint/benchmark.py)

## 1 · Match the protocol before comparing scores

| Profile | Task definitions | Trials | Primary internal audit |
|---|---|---|---|
| `libero40` | Spatial, Object, Goal and Long · 10 tasks each | 50 per task, 2,000 total | Mean of four suite rates |
| `plus_released` | Official released instructions · 10,030 variants | One per variant | Episode-weighted success |
| `plus_corrected` | Same count with a separately verified instruction mapping | One per variant | Separate episode-weighted result |

The [official LIBERO project](https://github.com/Lifelong-Robot-Learning/LIBERO) provides task API, environments and demonstrations. The [Plus project](https://github.com/sylvestf/LIBERO-plus) specifies one trial for each perturbation. Its seven evaluation dimensions are layout, camera, robot initialization, language, light, background and noise. Report every group, its size and the worst group together with the overall mean. Keep the exact task ordering and prompt files in the evaluation record.

## 2 · Connect the evaluator

Install only one upstream `libero` package per environment. After configuring its official assets, an authorized evaluator can load the task descriptors without resetting the simulator.

```python
from libero.libero import benchmark
from benchmarks.libero import SUITES, evaluation_tasks

installed = benchmark.get_benchmark_dict()
suites = {name: installed[name](task_order_index=0) for name in SUITES}
cases = list(evaluation_tasks(suites, "libero40"))
print(len(cases), sum(c.trials for c in cases))
```

Use `"plus_released"` in the separate Plus installation. The [upstream suite implementation](https://github.com/sylvestf/LIBERO-plus/blob/main/libero/libero/benchmark/__init__.py) lists 2,402 Spatial, 2,518 Object, 2,591 Goal and 2,519 Long variants. The adapter verifies those dimensions, unique names within a suite and nonempty native language. It does not read held initial states or create a corrected prompt file. A corrected run needs a separately reviewed mapping. Only its resulting paired reports can be checked here.

[`TaskPolicy.for_case(session, case)`](../benchmarks/policy.py) binds the native instruction once. Pass a calibrated current `StepRoot` and the approved earlier roots to `propose(root, history)`. The callback returns `[8,7]` normalized OSC commands on CPU. The external evaluator owns camera orientation, timestamp checks, startup history, jaw convention, clipping, executed action count, timeout, reset, success and terminal observations. Do not fabricate missing camera or command history. Verify a known trajectory before using the callback in a closed loop.

The unit tests use simulated task descriptors. No official online result is claimed. The public checkout does not supply a validated native-pixel-to-calibrated-root adapter for all tasks or a multi-task trained policy.

## 3 · Pair two reports

Run `python -m exwm_joint.benchmark manifest.json baseline.json candidate.json` on exports from the same authorized evaluator. [The profile registry](../configs/benchmarks.json) defines the expected scope.

- The manifest includes `profile`, `evaluator_commit`, `task_catalog_sha256`, `instructions_sha256`, `controller`, `step_limits`, `views`, `training_scope` and ordered `cases`. Each case has a unique `id`, `group` and `task`. For LIBERO use the public task UID and `spatial`, `object`, `goal` or `long`. For Plus use a suite-qualified variant UID and the corresponding perturbation group.
- Each result includes `protocol_sha256`, `checkpoint_sha256`, `model`, `seed` and `episodes`, each with `id` and Boolean `success`. Hash the UTF-8 JSON manifest using `hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()).hexdigest()`.
- A missing result fails the audit. Any timeout counted as a failure must come from the evaluator's own outcome. The audit compares supplied metadata, task coverage, paired wins and losses, episode means, suite and task means. It cannot authenticate the upstream executor. Report the official score separately.

## 4 · External references

[La-JEPA, Tables 1–2 and Appendix A](https://arxiv.org/html/2611.08156v1) reports 98.1% LIBERO for its L model, 84.1% on the released Plus instructions and 88.0% on corrected instructions. Its study reports a 2.1 percentage point mean gain from future-feature supervision on Plus. Compare M00 with the no-goal-loss control before testing the incremental benefit of M10. These comparisons answer distinct questions.

The [Motubrain 2.0 technical summary](https://www.motubrain.com/en/blog/motubrain-2/) reports 95.1% on Plus under its own system and data regime. Check training exposure, exact prompts, views, sampling, pretraining and inference budget before any head-to-head claim. These are author reports. EX-WM has no matched score yet.

Measure failure modes separately, especially wrong object selection, initial displacement, gripper timing, loss of contact, slip, collision and recovery. For all comparisons record training seeds, environment seeds, model size, number of commands actually executed per replan, latency distribution and novel failures on matched initial conditions.
