# Runnable examples

[Index](README.md) · [Tensor guide](../ARCHITECTURE.md)
## [examples/__init__.py](../../examples/__init__.py)

Reproducible examples with no external assets.


## [examples/quickstart.py](../../examples/quickstart.py)

A fully offline forward pass on synthetic tensors, including a two-step action JVP.

| Symbol and definition | Contract |
|---|---|
| [`example_root(tick: int) → StepRoot`](../../examples/quickstart.py#L17) | Compile one artificial [1,32,96] Z with valid rotation columns and a 20 Hz timestamp. |
| [`main()`](../../examples/quickstart.py#L39) | Inspect proposal, physical rollout, structured Code and derivative shapes on CPU. |
