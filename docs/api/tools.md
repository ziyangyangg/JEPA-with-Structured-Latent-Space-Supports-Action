# Audits and reproducibility

[Index](README.md) · [Tensor guide](../ARCHITECTURE.md)
## [tools/audit_cold_start.py](../../tools/audit_cold_start.py)

Single-root gradient reachability on signed fit samples. No optimizer or weight updates.

| Symbol and definition | Contract |
|---|---|
| [`run()`](../../tools/audit_cold_start.py#L12) | Backpropagate one real H8 geometry sample and H2/H8 dynamics samples on CPU. Print finite gradient counts without taking a step. |

## [tools/audit_frontend.py](../../tools/audit_frontend.py)

Offline, read-only V9 wiring audit. Outputs aggregate diagnostics, never weights.

| Symbol and definition | Contract |
|---|---|
| [`base(overlay)`](../../tools/audit_frontend.py#L21) | Return a frozen model loaded with the optional signed step-128 diagnostic overlay. Never accept arbitrary partial weights. |
| [`main()`](../../tools/audit_frontend.py#L62) | Inspect two-camera inputs, instruction and action isolation and directional response on one verified fit root. |
| [`main.encode(w)`](../../tools/audit_frontend.py#L85) | Encode a camera and robot window into the canonical structured latent with the frozen frontend. |
| [`main.probe(ti, vi)`](../../tools/audit_frontend.py#L93) | Mask one time and view combination to quantify its effect on visual latent rows. |
| [`main.mm(v, good=good)`](../../tools/audit_frontend.py#L148) | Return the mean Euclidean position error in millimetres for the eligible bodies. |

## [tools/audit_libero.py](../../tools/audit_libero.py)

Summarize Panda control clocks for explicitly selected public LIBERO source files.

| Symbol and definition | Contract |
|---|---|
| [`main()`](../../tools/audit_libero.py#L10) | Check every demo of each selected suite and print per-suite counts with audit scope. |

## [tools/audit_panel.py](../../tools/audit_panel.py)

Small stratified fit-only smoke panel. It cannot select a checkpoint or estimate benchmark performance.

| Symbol and definition | Contract |
|---|---|
| [`choose(fit, n)`](../../tools/audit_panel.py#L16) | Select n different ancestors per diagnostic stratum. Return label and row pairs without reusing an ancestor. |
| [`main()`](../../tools/audit_panel.py#L47) | Evaluate the signed partial overlay on a stratified fit-only panel and print root and stratum metrics. |
| [`main.mm(v, take=take)`](../../tools/audit_panel.py#L71) | Compute mean Euclidean position error in millimetres over selected body slots. |
| [`main.avg(rr)`](../../tools/audit_panel.py#L96) | Aggregate per-root metrics within one preselected stratum. |

## [tools/build_reference.py](../../tools/build_reference.py)

Build a linked API index from the exact checkout without importing a single model.

| Symbol and definition | Contract |
|---|---|
| [`summary(doc)`](../../tools/build_reference.py#L100) | Return the first logical paragraph as escaped single-line Markdown. |
| [`symbols(node, prefix='')`](../../tools/build_reference.py#L111) | Yield dotted symbols recursively, including private helpers local to a method. |
| [`render(path)`](../../tools/build_reference.py#L122) | Build the source-linked table for a Python file and count its classes and functions. |
| [`main()`](../../tools/build_reference.py#L164) | Write deterministic API pages or verify that all checked-in pages match the source. |

## [tools/check_portable.py](../../tools/check_portable.py)

No-update CPU test of real portable fit data, text, vision and policy gradients.

| Symbol and definition | Contract |
|---|---|
| [`run(f, text_dir)`](../../tools/check_portable.py#L27) | Verify portable statistics, real input gradients, proposal feedback and the four modes. Return a JSON-ready diagnostic dictionary. |

## [tools/frozen_query.py](../../tools/frozen_query.py)

Within-checkpoint W-&gt;A read ablation. Fit-only, paired, no optimizer or action execution.

| Symbol and definition | Contract |
|---|---|
| [`without_future(net)`](../../tools/frozen_query.py#L21) | Share all weights in an evaluation-only view with W-to-A reading disabled. Preserve the second bit. |
| [`score(net, root, past, words, records)`](../../tools/frozen_query.py#L34) | Measure actual and masked action errors on identical observations and signed targets. Return keyed on/off metric pairs. |
| [`summarize(rows)`](../../tools/frozen_query.py#L54) | Bootstrap paired differences across ancestors. Positive off-minus-on errors favor reading the predicted future. |
| [`main()`](../../tools/frozen_query.py#L83) | Load a main M10 or M11 checkpoint and compare its own two readout paths on a deterministic fit panel. |

## [tools/verify_pack.py](../../tools/verify_pack.py)

Verify portable loading against native signing without exporting any dataset to disk. Redirect only file transport to compressed in-memory bytes. All digests are checked.

| Symbol and definition | Contract |
|---|---|
| [`run()`](../../tools/verify_pack.py#L21) | Rebuild the fit transport in memory, compare clocks and tensor values and optionally run the real frontend. |
| [`run.capture(path, value)`](../../tools/verify_pack.py#L27) | Keep compressed NPZ bytes in memory without publishing a training file. |
| [`run.check(path, h)`](../../tools/verify_pack.py#L32) | Check a virtual file against the same digest used by the disk reader. |
| [`run.load(path)`](../../tools/verify_pack.py#L41) | Decompress one virtual file into a dictionary of typed arrays. |
