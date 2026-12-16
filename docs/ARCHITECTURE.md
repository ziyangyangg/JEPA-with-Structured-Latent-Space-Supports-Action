# Architecture and tensor contracts

[Home](../README.md) · [Symbol index](api/README.md) · [Mathematical derivation](RESEARCH.md) · [Example](../examples/quickstart.py)

Start with [`Joint.forward`](../exwm_joint/model.py). It chooses between a language-conditioned proposal and a physical simulation of a specified command. A joint call returns both at the same H0. The action decoder has no argument for the current expert command.

```mermaid
flowchart LR
  obs["Two RGB views + robot history"] --> enc["Observation encoder"]
  enc --> z["Structured Z · 32 × 96"]
  z --> state["H0 state + fixed conditions"]
  z --> ctx["Current and earlier Z"]
  lang["Task instruction"] --> txt["Frozen FLAN-T5"]
  txt --> ctx
  ctx --> A["Action queries"]
  ctx --> W["Goal queries"]
  A -. "second bit · earlier draft" .-> W
  W --> goal["Goal rollout"]
  goal -. "first bit · H2 and H8" .-> A
  A --> plan["8 × 7 proposed actions"]
  state --> goal
  state --> F["Command rollout"]
  u["Specified controls"] --> F
  F --> out["Future Z, trajectories, events, JVP"]
  goal --> gap["Predicted goal discrepancy"]
  out --> gap
```

## 1 · Units and clocks

Here `B` counts observations, `K` candidate sequences per observation, `H` action intervals, `P` extra historical roots, `T` instruction tokens and `d` the internal width. Native predictor files also use `L` for candidates and sometimes `K` for the number of boundaries. Inspect the signature linked from the [API](api/README.md) before changing an axis.

An action at tick j advances boundary j to j+1 in 50 ms. Each H-step forecast has H+1 boundary states, including H0, and H interval events. World coordinates use metres, radians and seconds. Rotations map body columns into the world. Latent axes store the first two rotation columns, with the third reconstructed by the compiler.

| Input | Shape | Source and permission |
|---|---|---|
| RGB history | `uint8[B,4,2,3,96,96]` | Two views at −16, −6, −2, 0 ticks. No privileged future pixels |
| Proprioception | `float[B,17,18]` | 7 arm joints, 3 tool coordinates, 6 rotation entries, 2 signed finger positions |
| Commands already issued | `float[B,16,7]` | Past controls in the observation encoder. No proposed or future command enters here |
| Text | `[B,T,512]` and `bool[B,T]` | Frozen FLAN-T5-small. T varies by batch. The measured D293 instruction used 24 tokens |
| Candidate controls | `float32[B,K,H,7]` | Native normalized OSC, H from 1 to 8. Last axis closes at +1 and opens at −1 |
| Command codes | `int64[B,K,H,7]` | Optional WC1. The supplied codes must agree with a continuous command if both are present |

[`D293.window`](../exwm_core/bridge/routes.py) builds an [`ObservationWindow`](../exwm_core/model/encoder.py). [`Chain.encode`](../exwm_core/bridge/build.py) forms the latent. [`observed`](../exwm_core/bridge/routes.py) compiles it once per root. Finger calibration uses only the approved training parents. Observations include historical control information. The readout also masks the raw previous-command coordinates and their validity bits before action attention.

## 2 · Read a state

[`StructuredLatent`](../exwm_core/model/latent_formation.py) has shape `[B,32,96]`. The table uses Python slices with exclusive upper bounds.

| Rows | What they encode | How the downstream model uses them |
|---|---|---|
| `0:8` | Visual summaries | Future endpoint teacher and forecast memory |
| `8:24` | 16 exchangeable environment slots | Geometry, existence, movement and object-level residuals |
| `24` | 38 native controller values, 38 validity flags, 20 free coordinates | Controller support and motion history |
| `25:28` | Palm, left finger, right finger | Same body representation as objects |
| `28:32` | Interaction context | Conditions fixed during a rollout |

A body row splits into `0:3` origin, `3:9` rotation, `9:12` linear velocity, `12:15` angular velocity, `15:18` local centre-of-mass offset and `18:96` learned features. H0 teacher-to-slot assignment stays fixed through the forecast. An entity index alone carries no semantic identity.

## 3 · Follow a query

[`Joint.context`](../exwm_joint/model.py) projects state and text to `[B,32*(P+1)+T,192]` with a matching Boolean mask. `True` means readable in this mask. The attention layer inverts it for PyTorch padding. There are three shared query blocks with six attention heads. Each refinement updates a goal from prior queries, rolls the goal forward, then updates action queries. Both model bits select attention edges, independently of the commanded physical branch.

| Call | Returned values |
|---|---|
| `net(root, language=words, history=past)` | `proposal.arm [B,8,6]`, `close_logit [B,8]`, `commands [B,8,7]` and a proposed goal world |
| `net(root, query=q)` | `physical.latent(h) [B,K,32,96]`, `trajectory() [B,K,H+1,19,6,3]` and `code(h)` |
| `net(root, language=words, history=past, query=q)` | Both predictions and an existence-weighted `goal_gap_m [B,K]` |
| `net.commanded(root, proposal.query())` | The physical forecast under the **final** proposal. The earlier draft seen by W can differ |

The code separates intent, quantization and physical precision. A text prompt does not uniquely determine a control. A command forecast never receives a new physical law because the text changed. `executed=False` on predicted Code is intentional. No actual force or contact receipt is fabricated.

A commanded world exposes [`TangentMap`](../exwm_core/model/predictor_linear.py). Local `U` operates on `[B*K,h,6]` with no binary jaw derivative. `X.origin_ref` and `X.rotation` use `[B*K,19,3]` with the latter a left tangent in radians. `X.visual` uses `[B*K,8,96]`. The default JVP produces `[B*K,32,96]`, and the VJP returns an input-shaped cotangent. `total_z0` additionally differentiates the compiler before overrides. Changing contact mode requires finite physical interventions.

## 4 · Modify the right module

| Change | Implementation | Tests to run |
|---|---|---|
| Observation clock, cameras or H0 alignment | [routes](../exwm_core/bridge/routes.py), [fit reader](../exwm_joint/data.py), [binding](../exwm_core/bridge/binding.py) | [reader and resume](../tests/test_run.py), [LIBERO clocks](../tests/test_libero.py) |
| Query edges, history or conditioning | [Joint](../exwm_joint/model.py), [ControlCode](../exwm_joint/conditions.py), [variants](../exwm_joint/variants.py) | [gradients and leakage](../tests/test_model.py), [frozen read](../tests/test_query_control.py) |
| Teachers or loss weights | [annotation](../exwm_joint/annotation.py), [loss](../exwm_joint/loss.py), [registry](../configs/experiments.json) | [qualification and ablations](../tests/test_handoff.py) |
| Closed-loop integration | [catalog](../benchmarks/libero.py), [policy](../benchmarks/policy.py), [paired audit](../exwm_joint/benchmark.py) | [task protocol](../tests/test_libero.py), then a separately authorized environment test |

The original [frozen model tree](api/foundation.md) includes historical modules required by its source fingerprint. `text_encoder.py` and `predicter_actor_coupling.py` are empty historical placeholders. The active text path uses `instruction.FrozenText` and `exwm_joint.task`. The active policy is `exwm_joint.model.Joint`, independent of the archived `world_action.py` flow experiments. No legacy run command is needed.
