# Observations and model assembly

[Index](README.md) · [Tensor guide](../ARCHITECTURE.md)
## [exwm_core/bridge/__init__.py](../../exwm_core/bridge/__init__.py)

D293 observation, clock, identity and provenance checks.


## [exwm_core/bridge/binding.py](../../exwm_core/bridge/binding.py)

Deterministic tie handling for the existing matcher. All transformations are teacher-side.

| Symbol and definition | Contract |
|---|---|
| [`bind(root, t)`](../../exwm_core/bridge/binding.py#L12) | Make equal-cost assignments invariant to input teacher order using H0-only SI coordinates. Undo the sort on all outputs before binding future identities, events and directions. This changes neither the objective nor the set of feasible matches. It cannot resolve a genuinely ambiguous physical slot. Count collisions separately in evaluation. |
| [`bind.sorted_label(y)`](../../exwm_core/bridge/binding.py#L42) | Permute each H0 teacher and validity mask by the same deterministic position ordering. |
| [`bind.restore(y)`](../../exwm_core/bridge/binding.py#L56) | Undo the teacher permutation after slot matching, preserving missing optional fields. |

## [exwm_core/bridge/build.py](../../exwm_core/bridge/build.py)

Strict assembly for V9. No model edits, no frozen student map, no trainable loss head.

| Symbol and definition | Contract |
|---|---|
| [`category(name)`](../../exwm_core/bridge/build.py#L21) | Map a named parameter to its original training group for verifying diagnostic overlays. |
| [`class Chain`](../../exwm_core/bridge/build.py#L60) | Own exactly one instance of each approved module. Policy is added from a specific world. |
| [`Chain.__init__(self, seed=71, *, packaged=None, fit_view=False)`](../../exwm_core/bridge/build.py#L63) | Assemble vision, latent formation, compiler and transition with a pinned workspace or packaged release metadata. |
| [`Chain.encode(self, w, support=())`](../../exwm_core/bridge/build.py#L130) | Map an ObservationWindow and optional support episodes to canonical latent [B,32,96] and formation diagnostics. |

## [exwm_core/bridge/manifest.py](../../exwm_core/bridge/manifest.py)

Pinned model, visual asset and D293 digests for the LIBERO release.

| Symbol and definition | Contract |
|---|---|
| [`require(ok, msg)`](../../exwm_core/bridge/manifest.py#L19) | Raise ValueError with a descriptive reason if a data or model invariant fails. |
| [`sha(path)`](../../exwm_core/bridge/manifest.py#L25) | Stream a file into SHA-256 and return the hexadecimal digest. |
| [`checked(path, expected)`](../../exwm_core/bridge/manifest.py#L31) | Compare a file digest with the expected value and return it only on a match. |
| [`verify_model()`](../../exwm_core/bridge/manifest.py#L38) | Verify the exact frozen Python source tree and return the model digest used by GC1 release files. |
| [`verify_visual()`](../../exwm_core/bridge/manifest.py#L48) | Validate the three local DINO and Wan assets and return their content hashes by filename. |
| [`publish(path, data)`](../../exwm_core/bridge/manifest.py#L60) | Publish one complete, fsynced result. Refuse to overwrite an earlier run. |

## [exwm_core/bridge/routes.py](../../exwm_core/bridge/routes.py)

Native fit input paths. Teacher bytes never reach the student observation window.

| Symbol and definition | Contract |
|---|---|
| [`move(window, device)`](../../exwm_core/bridge/routes.py#L17) | Copy an observation window to device without converting masks or integer pixels into floats. |
| [`move.to(x)`](../../exwm_core/bridge/routes.py#L20) | Move tensor fields of one camera or robot dataclass while retaining metadata. |
| [`class D293`](../../exwm_core/bridge/routes.py#L34) | Public keys below are original batch row IDs, checked *before* all gathers. |
| [`D293.__init__(self)`](../../exwm_core/bridge/routes.py#L37) | Verify the transfer and extract fit rows only. Check prefix continuity, parent identity and subsequent command history. |
| [`D293.indices(self, rows)`](../../exwm_core/bridge/routes.py#L94) | Translate original row IDs [B] to compact signed fit indices [B]. Reject any missing key. |
| [`D293._shard(self, j)`](../../exwm_core/bridge/routes.py#L104) | Read a verified delta-coded RGB shard and reconstruct the original uint8 values by cumulative sum. |
| [`D293.window(self, rows, device='cpu')`](../../exwm_core/bridge/routes.py#L115) | Build two-camera RGB [B,4,2,3,96,96], robot state [B,17,18] and issued history [B,16,7] at time zero. |
| [`D293.calibrate(self, root)`](../../exwm_core/bridge/routes.py#L148) | Apply the fit-only finger transformation to a StepRoot while retaining every observation identity. |
| [`observed(net, w, keys, support=(), calibration=None, decode=True)`](../../exwm_core/bridge/routes.py#L156) | Exactly one compiler call. Observation keys have no post-action fields. |
