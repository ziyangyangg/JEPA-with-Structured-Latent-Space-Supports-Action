# Contract tests

[Index](README.md) · [Tensor guide](../ARCHITECTURE.md)
## [tests/probe_routes.py](../../tests/probe_routes.py)

Exercise the full GC1 width on a synthetic observation, no training or downloads.

| Symbol and definition | Contract |
|---|---|
| [`probe(mode)`](../../tests/probe_routes.py#L13) | Exercise both gradient directions for one mode using synthetic text and return norms and command invariance diagnostics. |

## [tests/test_handoff.py](../../tests/test_handoff.py)

Integration contracts for data receipts, quantization, interfaces and fair comparisons.

| Symbol and definition | Contract |
|---|---|
| [`test_code_fidelity_and_injection()`](../../tests/test_handoff.py#L20) | Check WC1 round trips and the priority of continuous commands over quantized codes. |
| [`test_variants(arm)`](../../tests/test_handoff.py#L52) | Check that a selected intervention affects only the intended control. |
| [`test_bad_arms_and_paired_effect()`](../../tests/test_handoff.py#L76) | Reject unsupported combinations and recover the constructed paired effect. |
| [`test_jacobian_qualification()`](../../tests/test_handoff.py#L92) | Require valid directions and verify that a numerical screen never grants training permission. |
| [`test_fetch_and_integrity(tmp_path)`](../../tests/test_handoff.py#L121) | Reject untrusted or changed content and verify immutable local acquisition. |
| [`test_matrix_and_qualified_views()`](../../tests/test_handoff.py#L138) | Check four registered arms, ten controls and one caption per repeated text embedding. |
| [`test_signed_views()`](../../tests/test_handoff.py#L151) | Require common keys, no unobserved derivatives, and identical BC and Code command tensors. |
| [`test_benchmark_pairing()`](../../tests/test_handoff.py#L173) | Reject incomplete or unmatched LIBERO reports and count wins in a paired panel. |
| [`test_action_shortcut(mode)`](../../tests/test_handoff.py#L221) | For each mode compare direct actions with complete generation and count required world calls. |
| [`test_eval_measurements()`](../../tests/test_handoff.py#L239) | Check H2 error signals and the reduced short-prefix schedule using signed fit records. |

## [tests/test_libero.py](../../tests/test_libero.py)

No simulator or evaluation data is required for these adapter contracts.

| Symbol and definition | Contract |
|---|---|
| [`test_clock_disambiguation()`](../../tests/test_libero.py#L20) | A row shift must be visible even with correct image dimensions. A static pair stays ambiguous. |
| [`class Suite`](../../tests/test_libero.py#L48) | Tiny implementation of the official benchmark task lookup contract. |
| [`Suite.__init__(self, name, ids)`](../../tests/test_libero.py#L51) | Keep synthetic IDs in native test order. |
| [`Suite.get_num_tasks(self)`](../../tests/test_libero.py#L55) | Return the number of task definitions, independent of trials. |
| [`Suite.get_task(self, i)`](../../tests/test_libero.py#L59) | Return a task identity and a prompt, without loading any scene assets. |
| [`test_standard_and_plus_do_not_mix()`](../../tests/test_libero.py#L64) | Reject missing suites and swapped protocol versions before a policy is called. |
| [`test_only_language_enters_policy()`](../../tests/test_libero.py#L79) | Two task IDs with the same text must pass the same tokens to the policy. |

## [tests/test_model.py](../../tests/test_model.py)

Model contracts for masked attention, histories, derivative support and branch causality.

| Symbol and definition | Contract |
|---|---|
| [`fixture(mode='M11', b=2, tick=17, keys=None, horizon=8)`](../../tests/test_model.py#L21) | Create a small differentiable root, text and policy for CPU contract tests without any test-set data. |
| [`test_ablation_gradient(mode)`](../../tests/test_model.py#L55) | Verify which query embeddings receive the two cross-stream gradients in each mode. |
| [`test_ablation_gradient.active(g)`](../../tests/test_model.py#L69) | Inspect the selected gradient path under the requested information-flow mask. |
| [`test_fit_labels(h)`](../../tests/test_model.py#L85) | Real released training labels. Deliberately synthetic Z, no released weights. |
| [`qbatch(b=2, candidates=2, h=2)`](../../tests/test_model.py#L140) | Create a bounded [B,K,H,7] command query and a matching interval clock. |
| [`test_three_routes_no_teacher_leakage(mode)`](../../tests/test_model.py#L149) | Verify language, command and joint routing on the same root, with external commands isolated. |
| [`test_history_and_bad_inputs()`](../../tests/test_model.py#L191) | Reject invalid history identities, clocks and malformed conditions before generation. |
| [`test_code_wc1()`](../../tests/test_model.py#L230) | Check normalized command bounds, rotation sensitivity and jaw encoding. |
| [`test_tangent_adjoint_and_finite_differences()`](../../tests/test_model.py#L261) | Compare JVP to numerical differences and check the VJP inner-product identity. |
| [`test_long_proposal_short_physics(h)`](../../tests/test_model.py#L281) | Allow longer proposals without silently extending the physical forecast horizon. |
| [`test_candidates_causal_and_structured_joint_export()`](../../tests/test_model.py#L290) | Verify causal candidate independence and the shape of joint WC1 output. |

## [tests/test_query_control.py](../../tests/test_query_control.py)

Isolate the contribution of future reads while keeping joint weights fixed.

| Symbol and definition | Contract |
|---|---|
| [`test_only_readout_changes(mode)`](../../tests/test_query_control.py#L11) | Mask only the W-to-A read and check numerical equality of the unmodified original policy. |
| [`test_independent_unit()`](../../tests/test_query_control.py#L27) | Verify per-ancestor aggregation when two ancestors have unequal window counts. |

## [tests/test_run.py](../../tests/test_run.py)

No real fit optimization. All optimizer state tests use random toy latents.

| Symbol and definition | Contract |
|---|---|
| [`test_roundtrip_resume_immutable()`](../../tests/test_run.py#L25) | Round-trip model and optimizer state and verify that checkpoint names are immutable. |
| [`test_roundtrip_resume_immutable.step()`](../../tests/test_run.py#L32) | Apply one isolated test update for the resume-equivalence assertions. |
| [`test_no_unreleased_world(kind, diagnostic)`](../../tests/test_run.py#L81) | Reject a diagnostic model presented as a completed world release. |
| [`test_fair_init()`](../../tests/test_run.py#L87) | Assert identical initial weights and capacities across the four graph masks. |
| [`test_native_camera_batch_with_stub_encoder()`](../../tests/test_run.py#L102) | Real camera/history routing and calibration, no DINO/Wan weights or updates. |
| [`class test_native_camera_batch_with_stub_encoder.Stub`](../../tests/test_run.py#L118) | Mimic the encoder output interface to inspect the exact observation history passed by the fit reader. |
| [`test_native_camera_batch_with_stub_encoder.Stub.encode(self, w, support=())`](../../tests/test_run.py#L123) | Record the window and supply the mock encoder output expected by the test. |
| [`test_comparison_protocol()`](../../tests/test_run.py#L148) | Reject a four-arm comparison when the saved experiment settings disagree. |
| [`test_inference_history_contract()`](../../tests/test_run.py#L171) | Ensure deployment cannot silently use a different observation lag. |
