# LIBERO and LIBERO-Plus

[Index](README.md) · [Tensor guide](../ARCHITECTURE.md)
## [benchmarks/__init__.py](../../benchmarks/__init__.py)

Benchmark-specific, read-only data and evaluation interfaces.


## [benchmarks/libero.py](../../benchmarks/libero.py)

Read official LIBERO demonstration clocks and enumerate LIBERO or Plus evaluation tasks.

| Symbol and definition | Contract |
|---|---|
| [`catalog()`](../../benchmarks/libero.py#L28) | Return four suites of ten public file identities, keyed by (suite, task UID). |
| [`check_episode(ep)`](../../benchmarks/libero.py#L41) | Return one demo's clock/command diagnostics. No permission or action shift is inferred. |
| [`inspect_file(root: Path, entry, *, limit=0, metadata_only=False)`](../../benchmarks/libero.py#L91) | Check one catalog entry locally. Return aggregate counters, never pixels or a fit mask. |
| [`class TaskCase`](../../benchmarks/libero.py#L136) | A simulator-side task handle. Only the unmodified instruction is a policy condition.<br>`suite: str, index: int, uid: str, instruction: str, trials: int` |
| [`evaluation_tasks(suites: Mapping, profile: str) → Iterator[TaskCase]`](../../benchmarks/libero.py#L146) | Validate an installed suite, then yield its native task order without loading initial states. |
| [`main()`](../../benchmarks/libero.py#L184) | List the pinned public catalog or inspect a single explicitly chosen HDF5 file. |

## [benchmarks/policy.py](../../benchmarks/policy.py)

Language-conditioned policy callback for an external LIBERO or LIBERO-Plus evaluator.

| Symbol and definition | Contract |
|---|---|
| [`class TaskPolicy`](../../benchmarks/policy.py#L21) | One instruction embedding bound to one evaluation episode. No success labels are inputs.<br>`session: Session, words: TaskWords` |
| [`TaskPolicy.for_case(cls, session: Session, case: TaskCase) → TaskPolicy`](../../benchmarks/policy.py#L28) | Encode the exact environment string to [1,T,E] once per reset. Discard IDs and suite names. |
| [`TaskPolicy.propose(self, root: StepRoot, history: tuple[StepRoot, ...]) → torch.Tensor`](../../benchmarks/policy.py#L37) | Return the native OSC proposal [8,7] on CPU. The caller enforces timing and execution limits. |
