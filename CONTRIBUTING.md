# Working on EX-WM

Start from [the architecture](docs/ARCHITECTURE.md). The public reference path is `exwm_joint`. The frozen model files under `exwm_core/model` are pinned as a set by existing checkpoints. For a new architecture, version its source and checkpoint contract together and keep the original release readable. Do not change a digest simply to bypass a mismatch.

## Before sharing a change

```bash
python -m examples.quickstart
python -m pytest -q
python -m exwm_joint.plan
python -m pip install ruff
ruff check .
ruff format --check .
python tools/build_reference.py --check
```

Describe every module, class and function. State input and output axes, units, clock and mask semantics for tensor functions. Explain why an operation is necessary, especially when a missing value is intentionally excluded. After changing signatures or line numbers, run `python tools/build_reference.py` and review the generated Markdown diff. The generator parses Python without loading model weights.

Keep examples runnable from a clean checkout. Add a negative test for leakage, identity drift or mismatched units when relevant. Tests needing the original private training source skip unless its environment is present. Use [the portable check](tools/check_portable.py) on a separately authorized fit pack.

Do not include raw HDF5 files, images, private keys, checkpoints, device logs, account information or absolute machine paths in commits. Document new training sources with a stable ID, original license, code revision, clock evidence, masks, split permissions and aggregate statistics. The reference release manifest `SHA256SUMS` covers the shipped files except itself. Regenerate it only for a reviewed release from a clean list of intended files.

## Interpreting changes

Compare identical roots and seed schedules with one experimental variable changed. Report the cost of extra future queries. Logs from the training fold diagnose the implementation. Reserve performance statements for independently evaluated data with a fixed protocol and a matched baseline.
