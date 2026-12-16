# Action and world queries

[Index](README.md) · [Tensor guide](../ARCHITECTURE.md)
## [exwm_joint/__init__.py](../../exwm_joint/__init__.py)

Joint action proposals and structured world prediction for LIBERO.


## [exwm_joint/acquire.py](../../exwm_joint/acquire.py)

Obtain only pinned assets. A private mirror or directory must be supplied by its owner.

| Symbol and definition | Contract |
|---|---|
| [`class SecureRedirect`](../../exwm_joint/acquire.py#L20) | Prevent download redirects from leaving HTTPS. |
| [`SecureRedirect.redirect_request(self, req, fp, code, msg, headers, newurl)`](../../exwm_joint/acquire.py#L23) | Check the redirect scheme before delegating to the standard URL opener. |
| [`copy_pinned(source, path, digest, size=None)`](../../exwm_joint/acquire.py#L29) | Stream a mirror file or HTTPS asset to a temporary file. Verify content before publishing a new destination. |
| [`plan(kind, mirror=None)`](../../exwm_joint/acquire.py#L58) | Yield local name, source URL, expected digest and optional byte length for each requested asset. |
| [`main()`](../../exwm_joint/acquire.py#L104) | Fetch or verify the selected files and print the count. No weights are loaded into the model. |

## [exwm_joint/annotation.py](../../exwm_joint/annotation.py)

Read-only per-use label views. Never promote a finite difference or a missing field.

| Symbol and definition | Contract |
|---|---|
| [`signed_views(root, r)`](../../exwm_joint/annotation.py#L12) | For a record obtained through Fit/PortableFit. No label is an observation input. |
| [`directional_review(key, delta, values, noise, *, replay_ok, receipt_ok, mode_stable, source_mask)`](../../exwm_joint/annotation.py#L50) | Numerical screening of an already paired R03-style continuous output, never training authority. Rows are [nominal, -eps, +eps, -2eps, +2eps]. Columns are matching SI coordinates. Supply tangent vectors relative to nominal for rotations, never quaternion differences. |

## [exwm_joint/benchmark.py](../../exwm_joint/benchmark.py)

Check a complete, paired, one-seed success panel. No simulator, score submission or test discovery.

| Symbol and definition | Contract |
|---|---|
| [`compare(manifest, base, ours)`](../../exwm_joint/benchmark.py#L19) | Align two episode reports by case identity under one hashed protocol. Return paired counts and three success summaries. |
| [`compare.read(run)`](../../exwm_joint/benchmark.py#L71) | Check a model result against the complete case panel and return successes ordered by manifest ID. |

## [exwm_joint/checkpoint.py](../../exwm_joint/checkpoint.py)

Strict V9 world import and compact, non-overwriting joint-head checkpoints.

| Symbol and definition | Contract |
|---|---|
| [`code_id()`](../../exwm_joint/checkpoint.py#L29) | Hash the public training code, data pins, task and bridge implementation. Used to reject incompatible resumes. |
| [`read(path)`](../../exwm_joint/checkpoint.py#L42) | Verify a checkpoint against its adjacent SHA-256 file before loading a CPU tensor dictionary and returning its digest. |
| [`validate_recipe(payload)`](../../exwm_joint/checkpoint.py#L50) | Require a non-diagnostic GC1 release, its update history and the signed model, clock and event schema. |
| [`load_world(path, device='cpu', bank=None)`](../../exwm_joint/checkpoint.py#L86) | Restore the frozen GC1 Chain and verify its training calibration. Return the model and content digest. |
| [`head_state(net)`](../../exwm_joint/checkpoint.py#L114) | Return head weights and calibration buffers, omitting the separately versioned physical predictor. |
| [`save(path, net, optimizer, step, meta)`](../../exwm_joint/checkpoint.py#L119) | Atomically publish one joint checkpoint and its SHA-256 without overwriting existing results. |
| [`install(net, payload, meta)`](../../exwm_joint/checkpoint.py#L151) | Check experiment metadata, tensor shapes, scale positivity and dtype before applying a saved head to a joint model. |
| [`load_joint(physics, world_digest, head_path)`](../../exwm_joint/checkpoint.py#L178) | Use with the frozen predictor returned by load_world and matching digest. |

## [exwm_joint/code.py](../../exwm_joint/code.py)

Typed, differentiable World Code. No prediction is a measured execution receipt.

| Symbol and definition | Contract |
|---|---|
| [`osc_tokens(u: Tensor) → Tensor`](../../exwm_joint/code.py#L32) | Match WC1's seven discrete action slots. Keep u for continuous computations. |
| [`class World`](../../exwm_joint/code.py#L50) | A single language draft or L distinct commanded futures. H0 is explicit.<br>`root: StepRoot, states: tuple[WorldState, ...], events: tuple[IntervalCode, ...], batch: int, candidates: int, rollout: Rollout &#124; None` |
| [`World.from_rollout(cls, r)`](../../exwm_joint/code.py#L61) | Retain the original CommandBatch and branch layout so directional derivatives use the same operating point. |
| [`World.__post_init__(self)`](../../exwm_joint/code.py#L66) | Require one more state than event intervals and B*K physical keys. |
| [`World.H(self)`](../../exwm_joint/code.py#L76) | Count control intervals, excluding the explicitly stored H0 state. |
| [`World.branches(self, x)`](../../exwm_joint/code.py#L80) | Undo the flattened candidate batch [B*K,...] to return [B,K,...] without copying state. |
| [`World.latent(self, h)`](../../exwm_joint/code.py#L84) | Return the canonical structured tensor [B,K,32,96] at one boundary in 0..H. |
| [`World.trajectory(self)`](../../exwm_joint/code.py#L90) | [B,L,H+1,19,6,3], metres in the world frame. |
| [`World.tangent(self, predictor, field='U', **kw)`](../../exwm_joint/code.py#L97) | Build a matrix-free suffix derivative from a commanded rollout. Local U directions are [B*K,h,6] for OSC. |
| [`World.code(self, h: int)`](../../exwm_joint/code.py#L103) | Convert the interval ending at h into eight WC1 blocks. State and relation tensors retain both batch and candidate axes. |
| [`World.code.prob(t)`](../../exwm_joint/code.py#L116) | Apply sigmoid to event logits, restore [B,K,...], and preserve missing event families. |
| [`World.code.sensed(start, stop)`](../../exwm_joint/code.py#L120) | Read a controller slice before the interval and return value, valid and observed masks with shape [B,K,width]. |
| [`World.export_code(self, h: int)`](../../exwm_joint/code.py#L211) | JSON-safe view. Unknown controller coordinates become null with masks. |
| [`as_json(value)`](../../exwm_joint/code.py#L216) | Convert a tree of tensors to plain Python lists and dictionaries. Reject nonfinite values except where masked as unobserved. |
| [`as_json.export(x)`](../../exwm_joint/code.py#L219) | Recursively encode a leaf or mapping, preserving nulls only at unavailable controller coordinates. |

## [exwm_joint/compare.py](../../exwm_joint/compare.py)

Paired D293 offline comparison. Caller supplies an approved split and predictions. No reads, split discovery, actuation, rankings or automatic job starts.

| Symbol and definition | Contract |
|---|---|
| [`validate_comparison(metadata)`](../../exwm_joint/compare.py#L18) | Require the same model parent, exposure plan, language, head design and step. |
| [`measure(proposal, records)`](../../exwm_joint/compare.py#L38) | One observation per root and horizon. Only verified masks enter metrics. |
| [`measure.avg(v, mask)`](../../exwm_joint/compare.py#L69) | Return a finite scalar over valid entries or None when the metric has no support. |
| [`summarize(scores, seed=71)`](../../exwm_joint/compare.py#L93) | One seed, one horizon, physical windows keyed in every arm. Lower is better. |

## [exwm_joint/conditions.py](../../exwm_joint/conditions.py)

Coarse task text, discrete OSC and exact commands, bound to the same query. This type has no execution receipts, future state, event, reward or BC flag.

| Symbol and definition | Contract |
|---|---|
| [`decode_tokens(tokens)`](../../exwm_joint/conditions.py#L17) | Invert WC1 integer [...,7] codes to normalized float commands. Signed squares undo the angular companding. |
| [`class ControlCode`](../../exwm_joint/conditions.py#L38) | Typed condition at a single clock. texts has B instructions. Continuous u and discrete tokens each use [B,K,H,7].<br>`texts: tuple[str, ...] &#124; None, u: torch.Tensor &#124; None, tokens: torch.Tensor &#124; None, dt_ns: int` |
| [`ControlCode.__post_init__(self)`](../../exwm_joint/conditions.py#L46) | Validate 20 Hz, horizon 1 to 8, batch alignment, FP32 commands and equality of any duplicate token representation. |
| [`ControlCode.precision(self)`](../../exwm_joint/conditions.py#L77) | Return the authoritative command representation, or None for language alone. |
| [`ControlCode.query(self, device)`](../../exwm_joint/conditions.py#L83) | Build an OSC CommandBatch on device. When both are present the continuous tensor takes precedence over tokens. |
| [`ControlCode.predict(self, net, root, text_encoder=None, history=())`](../../exwm_joint/conditions.py#L94) | Encode the optional instruction and route the condition into Joint. Return a Prediction with its command precision recorded. |

## [exwm_joint/data.py](../../exwm_joint/data.py)

D293 fit only. The input encoder and target builder never share future windows.

| Symbol and definition | Contract |
|---|---|
| [`class FutureTeacher`](../../exwm_joint/data.py#L21) | Teacher rows are tied to a particular root and issued prefix, even after collation.<br>`keys: tuple[SampleKey, ...], values: torch.Tensor` |
| [`combine(records)`](../../exwm_joint/data.py#L28) | Gather packed records by row and concatenate their tensors and time-major identity keys into a single PhysicalRecords batch. |
| [`combine.stack(xs)`](../../exwm_joint/data.py#L31) | Select one row per cached physical block and concatenate along the observation batch dimension. |
| [`combine.cat(xs, **override)`](../../exwm_joint/data.py#L42) | Rebuild a nested record with batched tensors and explicit identity overrides. |
| [`class Fit`](../../exwm_joint/data.py#L73) | All row numbers inside this object are *fit-local*. Convert only at the RGB boundary. |
| [`Fit.__init__(self, physical, lag=2)`](../../exwm_joint/data.py#L76) | Verify the signed fit sources and derive disjoint H2 and H8 root pools with valid earlier observations. |
| [`Fit.verify_rgb(self)`](../../exwm_joint/data.py#L159) | Read and authenticate the RGB shards needed by this fit view. Return the verified file count. |
| [`Fit.scale(self)`](../../exwm_joint/data.py#L165) | Compute [6] command centers and standard deviations over eligible prefixes. Clamp tiny scales to 0.01. |
| [`Fit.draw(self, seed, step, global_batch, *, short_period=4)`](../../exwm_joint/data.py#L177) | Draw distinct ancestors, one eligible row per ancestor, using the shared step seed. Return horizon and global row indices [B]. All ranks use the same deterministic global draw, with distinct parents. |
| [`Fit.records(self, h, k)`](../../exwm_joint/data.py#L191) | Return verified PhysicalRecords with commands [B,1,h,7], boundaries 0..h and events 1..h. Reject off-pool indices. |
| [`Fit.preload(self, chunk=1024)`](../../exwm_joint/data.py#L227) | Optional CPU cache. Avoid repeatedly unzipping the same NPZ in a training loop. |
| [`Fit.batch(self, net, h, k, device, *, with_history=True)`](../../exwm_joint/data.py#L237) | Encode B roots into current state, prior roots, teacher records and a dictionary of detached [B,8,96] visual endpoints. |
| [`Fit.batch.obs(rows, keys)`](../../exwm_joint/data.py#L241) | Gather RGB and robot histories for row IDs, compile the observation and apply training-fold finger calibration. |

## [exwm_joint/evaluate.py](../../exwm_joint/evaluate.py)

Offline fixed-panel reader for fit diagnostics. Never imports or discovers a hidden fold.

| Symbol and definition | Contract |
|---|---|
| [`physical_metrics(world, record, teacher)`](../../exwm_joint/evaluate.py#L23) | Measure one physical root. Report position, displacement, visual and contact errors versus static, velocity and copy baselines. |
| [`physical_metrics.mm(value)`](../../exwm_joint/evaluate.py#L36) | Average Euclidean object-origin errors over valid slots and time, converting metres to millimetres. |
| [`physical_metrics.mse(x)`](../../exwm_joint/evaluate.py#L45) | Return the scalar squared distance per feature to the masked endpoint visual teacher. |
| [`average(rows)`](../../exwm_joint/evaluate.py#L67) | Average each available metric within ancestor first, then average ancestors equally. Return counts as well as means. |
| [`main()`](../../exwm_joint/evaluate.py#L83) | Evaluate zero, one or four heads on a deterministic fit panel. Write a single JSON report to standard output. |

## [exwm_joint/fitpack.py](../../exwm_joint/fitpack.py)

Produce a private fit-only view. The default scan hashes every file in RAM. No mixed split, checkpoint, executable object or remote upload is included.

| Symbol and definition | Contract |
|---|---|
| [`arrays(blob)`](../../exwm_joint/fitpack.py#L30) | Load one NPZ stream into arrays without executing pickled objects. |
| [`encoded(items)`](../../exwm_joint/fitpack.py#L36) | Serialize sorted contiguous arrays deterministically as NPZ bytes for the signed view. |
| [`pack_physical(k, r)`](../../exwm_joint/fitpack.py#L43) | Store indices, [B,1,h,7] commands, WC1 codes, times, prefix masks and physical targets as typed arrays. |
| [`unpack_physical(source, slab)`](../../exwm_joint/fitpack.py#L64) | Reconstruct the source keys and teacher tensors from one slab and check the command precision and interval schema. |
| [`unpack_physical.tensor(name)`](../../exwm_joint/fitpack.py#L68) | Expose one named slab array as a CPU tensor with the original dtype. |
| [`build(source, dest=None)`](../../exwm_joint/fitpack.py#L113) | Hash and round-trip every fit-only slab. A new private destination enables materialization. Return the manifest. |
| [`build.emit(name, items)`](../../exwm_joint/fitpack.py#L127) | Encode one slab and verify its expected byte count and digest before publishing. Return reloaded arrays. |
| [`class FitBank`](../../exwm_joint/fitpack.py#L202) | Observation adapter for the fit-only index and compact multiview RGB shards. |
| [`FitBank.__init__(self, folder, d)`](../../exwm_joint/fitpack.py#L205) | Bind a pack directory and index arrays to the native observation interface. Keep only the fit calibration parents. |
| [`FitBank._read_shard(self, j)`](../../exwm_joint/fitpack.py#L232) | Expand signed sparse image IDs into the native 2048-frame lookup layout for this shard. |
| [`class PortableFit`](../../exwm_joint/fitpack.py#L246) | Strict reader for the 30 files named by fit_files.json. Reuses the original window and sampling methods. |
| [`PortableFit.__init__(self, folder)`](../../exwm_joint/fitpack.py#L249) | Check the pack and populate horizon pools, predecessor links and exactly one physical target per eligible window. |
| [`PortableFit.verify_rgb(self)`](../../exwm_joint/fitpack.py#L293) | Return the RGB file count. The constructor has already verified every digest. |
| [`PortableFit.preload(self, chunk=768)`](../../exwm_joint/fitpack.py#L297) | Return without allocation because the constructor has already loaded the physical slabs. |
| [`PortableFit.records(self, h, k)`](../../exwm_joint/fitpack.py#L301) | Gather a nonempty vector of eligible indices into PhysicalRecords for one horizon. |

## [exwm_joint/foundation.py](../../exwm_joint/foundation.py)

Optional D293-only cold-start path. It cannot issue an official V9 release. No physical Jacobian labels are present here. Use GC0, keep GC1 release loading separate.

| Symbol and definition | Contract |
|---|---|
| [`geometry(root, y)`](../../exwm_joint/foundation.py#L32) | Compare the five H0 object assignments against positions, rotations, velocities and occupancy. Return one masked scalar. |
| [`dynamics(predictor, root, r, y, teachers)`](../../exwm_joint/foundation.py#L67) | Roll the issued query from the observed root. Return scalar state, trajectory, contact and visual losses for h=2 or 8. |
| [`state(w)`](../../exwm_joint/foundation.py#L91) | Collect world tensors while excluding the pinned vision backbones and unused decoder. |
| [`restore(w, data)`](../../exwm_joint/foundation.py#L100) | Validate the exact tensor keys, shapes and dtypes before replacing the trainable world components. |
| [`load_foundation(path, device, bank=None, stage='dynamics')`](../../exwm_joint/foundation.py#L114) | Authenticate a completed phase and restore a frozen Chain plus its digest. Optionally verify fit calibration. |
| [`class Stage`](../../exwm_joint/foundation.py#L142) | One training phase with an explicit parameter whitelist. The fixed visual teachers stay out of gradient updates. |
| [`Stage.__init__(self, w, fit, phase)`](../../exwm_joint/foundation.py#L145) | Enable geometry components or the dynamical predictor on the supplied Chain for this phase. |
| [`Stage.forward(self, h, k, device)`](../../exwm_joint/foundation.py#L163) | Read B indices at a shared horizon and return a mapping of differentiable scalar terms. |
| [`save(path, w, opt, meta, step, tool)`](../../exwm_joint/foundation.py#L179) | Persist a phase checkpoint, optimizer, calibration and parameter provenance with a SHA-256 sidecar. |
| [`run()`](../../exwm_joint/foundation.py#L206) | Parse the world training command, distribute a single global root draw, update the selected phase and save on rank zero. |

## [exwm_joint/inference.py](../../exwm_joint/inference.py)

Read-only inference with the same observation compiler and calibration as training.

| Symbol and definition | Contract |
|---|---|
| [`class Session`](../../exwm_joint/inference.py#L20) | Frozen policy, its parent world, text encoder and checkpoint metadata. All tensors share a model device after encoding.<br>`world: torch.nn.Module, net: Joint, text: FrozenText, meta: dict` |
| [`Session.load(cls, world_path, head_path, text_dir, device='cpu', *, foundation=False)`](../../exwm_joint/inference.py#L29) | Load the exact parent and head, verify the tokenizer and recompute the training instruction embedding digest. |
| [`Session.device(self)`](../../exwm_joint/inference.py#L47) | Read the policy parameter device so generated text and observations can be colocated. |
| [`Session.words(self, strings)`](../../exwm_joint/inference.py#L52) | Turn B strings into TaskWords [B,T,E] and a valid mask [B,T] on the model device. |
| [`Session.observe(self, window, keys)`](../../exwm_joint/inference.py#L60) | Only a current or earlier D293 window, with raw episode@tick keys. |
| [`Session.check_history(self, root, words, history)`](../../exwm_joint/inference.py#L65) | Verify the number and age of past roots against the saved lag. Command-only queries need no extra history. |
| [`Session.predict(self, root, *, words=None, query=None, history=())`](../../exwm_joint/inference.py#L79) | Return a Prediction from a root, optional words, optional CommandBatch and the approved earlier roots. |
| [`Session.action_only(self, root, words, history=())`](../../exwm_joint/inference.py#L85) | Return normalized [B,H,7] candidate actions after checking the saved history protocol. |

## [exwm_joint/loss.py](../../exwm_joint/loss.py)

Post-generation D293 supervision. No clean, noisy or embedded label reaches Joint.

| Symbol and definition | Contract |
|---|---|
| [`signed_targets(root, r, run=Run.GC1)`](../../exwm_joint/loss.py#L29) | Verify every command-prefix digest and time key, then match H0 slots once to assemble masked PredictorTargets. |
| [`reduce_root(v, mask)`](../../exwm_joint/loss.py#L62) | Each root receives its own masked mean. Unsupported coordinates add no gradient. |
| [`joint_loss(p, records, future, arm_scale, *, variant='main')`](../../exwm_joint/loss.py#L69) | Compare a generated Proposal against H2 or H8 records and frozen visual endpoints. Return scalar loss and detached term values. |
| [`joint_loss.error(field, label, scale, *, delta=False)`](../../exwm_joint/loss.py#L96) | Compute per-coordinate Smooth L1 and validity over boundaries 1..h with optional H0 displacement subtraction. |

## [exwm_joint/model.py](../../exwm_joint/model.py)

Four attention ablations on one shared GC0 or GC1 world. Labels are not accepted here.

| Symbol and definition | Contract |
|---|---|
| [`class Config`](../../exwm_joint/model.py#L24) | Experiment switches for the two attention directions. The released D293 trainer supplies horizon 8 and text width 512.<br>`mode: str, horizon: int, text_width: int, rounds: int, variant: str` |
| [`Config.__post_init__(self)`](../../exwm_joint/model.py#L33) | Reject unsupported modes, text widths, horizons and controls before allocating parameters. |
| [`Config.a_reads_w(self)`](../../exwm_joint/model.py#L51) | Return the first bit, which enables action queries over predicted H2 and H8 states. |
| [`Config.w_reads_a(self)`](../../exwm_joint/model.py#L56) | Return the second bit, which exposes the preceding self-generated proposal to W. |
| [`episode(key)`](../../exwm_joint/model.py#L61) | D293 uses a signed episode@tick identifier, never a raw index as a clock. |
| [`history_times(root, past)`](../../exwm_joint/model.py#L77) | Require strictly increasing past observations, same physical episode per row. |
| [`class Proposal`](../../exwm_joint/model.py#L102) | Candidate commands have no execution status. Gripper 1=close, -1=open.<br>`arm: Tensor, close_logit: Tensor, goal: World` |
| [`Proposal.commands(self)`](../../exwm_joint/model.py#L110) | Concatenate normalized OSC controls and thresholded jaw sign into [B,H,7]. Positive closes. |
| [`Proposal.query(self, h=8)`](../../exwm_joint/model.py#L116) | Wrap the first h predicted actions as one [B,1,h,7] physics query at 50 ms intervals. |
| [`class Prediction`](../../exwm_joint/model.py#L129) | Both predictions share H0. physical has K specified branches, proposal has one goal and goal_gap_m is [B,K] or absent.<br>`physical: World &#124; None, proposal: Proposal &#124; None, goal_gap_m: Tensor &#124; None, captions: tuple[str, ...] &#124; None, precision: str &#124; None` |
| [`Prediction.code(self, h)`](../../exwm_joint/model.py#L139) | Build the interval ending at h. INTENT holds proposed commands [B,K,7] separately from externally specified OSC. |
| [`Prediction.export_code(self, h)`](../../exwm_joint/model.py#L170) | Return the interval as a JSON-compatible dictionary. Unobserved values become null with their masks. |
| [`class Block`](../../exwm_joint/model.py#L175) | Every query sees the same immutable context. No writes to context. |
| [`Block.__init__(self, d, heads)`](../../exwm_joint/model.py#L178) | Configure d-wide queries and heads attention heads. The feed-forward hidden size is 2d. |
| [`Block.forward(self, q, ctx, extra, keep, allow)`](../../exwm_joint/model.py#L187) | Update q [B,Q,d] from ctx [B,N,d], extra [B,M,d] and keep [B,N]. Output shape equals q. True in keep means readable. |
| [`class Joint`](../../exwm_joint/model.py#L208) | A sees only language, canonical Z history and optionally predicted Z. Physical queries run separately, never becoming actor context. No BC noising path. World weights may be frozen without losing derivatives through the world queries. |
| [`Joint.__init__(self, physics: Predictor, cfg: Config)`](../../exwm_joint/model.py#L214) | Reuse a GC0 or GC1 predictor. Initialize learned action and world queries with width d and independent readouts. |
| [`Joint.calibrate(self, center, scale)`](../../exwm_joint/model.py#L248) | Copy two training-fold [6] tensors into registered buffers without fitting on a test command. |
| [`Joint._memory(self, z, t)`](../../exwm_joint/model.py#L266) | Project canonical Z [B,32,96] into [B,32,d] with role and time offsets. Mask the previous raw command and availability bits. |
| [`Joint.context(self, root, language, history)`](../../exwm_joint/model.py#L277) | Join past and current Z with text [B,T,E] into [B,32*(P+1)+T,d] and a Boolean row mask. P is the number of past roots. |
| [`Joint._read(self, a)`](../../exwm_joint/model.py#L313) | Decode hidden queries [B,H,d] into bounded arm commands [B,H,6] and unthresholded jaw logits [B,H]. |
| [`Joint._prior(self, root, condition)`](../../exwm_joint/model.py#L322) | Map goal drives [B,8,64] through the shared GC0 or GC1 physics blocks to a one-branch World. The learned modulation is not a native command. No latch or unobserved action can enter the controller. Its free recurrent memory is still predicted. |
| [`Joint.action_only(self, root, language, history=())`](../../exwm_joint/model.py#L364) | Return [B,H,7] from past and current observations and text. In evaluation M00 and M01 can omit unread world rollouts. |
| [`Joint.generate(self, root: StepRoot, language: InstructionTokens, history: tuple[StepRoot, ...]=())`](../../exwm_joint/model.py#L383) | Produce a Proposal from StepRoot, masked text and strictly earlier roots. Neither issued nor noisy expert commands are arguments. Pure language mode. No action argument exists, even in training. |
| [`Joint.commanded(self, root, query)`](../../exwm_joint/model.py#L441) | Propagate [B,K,h,7] OSC plans independently to their physical World on the observed root. |
| [`Joint.forward(self, root: StepRoot, *, language: InstructionTokens &#124; None=None, query: CommandBatch &#124; None=None, history: tuple[StepRoot, ...]=())`](../../exwm_joint/model.py#L447) | Dispatch language, commands or both into a Prediction. A supplied plan can change physical outputs and gaps only. |

## [exwm_joint/plan.py](../../exwm_joint/plan.py)

Validate and print the isolated controls. This module never launches a process.

| Symbol and definition | Contract |
|---|---|
| [`matrix()`](../../exwm_joint/plan.py#L10) | Read the four modes and ten controls and validate them against executable configurations. Return the registry. |

## [exwm_joint/statistics.py](../../exwm_joint/statistics.py)

Aggregate signed targets without exporting identities or predictions. No training.

| Symbol and definition | Contract |
|---|---|
| [`distribution(x)`](../../exwm_joint/statistics.py#L19) | Summarize a one-dimensional numeric sample by mean, extremes, median and tail quantiles. |
| [`summarize(f)`](../../exwm_joint/statistics.py#L31) | Traverse verified prefixes and deduplicate issued physical ticks. Return coverage, sampling exposure and WC1 errors. |

## [exwm_joint/task.py](../../exwm_joint/task.py)

Preserve the task string as provenance. Only frozen contextual embeddings enter attention.

| Symbol and definition | Contract |
|---|---|
| [`class TaskWords`](../../exwm_joint/task.py#L16) | Masked text features [B,T,E], Boolean valid [B,T] and B unmodified captions for provenance.<br>`captions: tuple[str, ...]` |
| [`encode_task(encoder, strings)`](../../exwm_joint/task.py#L22) | Encode a nonempty sequence of B strings and return TaskWords with the original captions. |
| [`verify_text(folder)`](../../exwm_joint/task.py#L34) | Verify each pinned local FLAN file. Raise before inference on a missing or changed asset. |
| [`require_task(text)`](../../exwm_joint/task.py#L42) | Check that the single-task D293 training instruction matches the pinned BDDL text exactly. |

## [exwm_joint/train.py](../../exwm_joint/train.py)

Explicit opt-in trainer. No job submission, downloads or changes to upstream runs.

| Symbol and definition | Contract |
|---|---|
| [`parser()`](../../exwm_joint/train.py#L24) | Build the command-line options for data checks, frozen-world checks or explicit joint-head training. |
| [`text_batch(token, b)`](../../exwm_joint/train.py#L80) | Expand a single frozen instruction [1,T,E] to [B,T,E] and preserve its mask and any original captions. |
| [`text_digest(token)`](../../exwm_joint/train.py#L91) | Hash the exact text tensor and validity mask to detect a different tokenizer or embedding. |
| [`report(info)`](../../exwm_joint/train.py#L99) | Emit one finite JSON log record and flush it so progress can be read without buffered output. |
| [`audit(fit)`](../../exwm_joint/train.py#L107) | Verify the model hash and camera shards, then read four H2 and four H8 examples. Return only aggregate counts. |
| [`main()`](../../exwm_joint/train.py#L132) | Load the approved world and task, run requested checks or optimize one named joint ablation. |
| [`main.inputs()`](../../exwm_joint/train.py#L151) | Choose a portable fit directory or the native signed files. Both return the same observation and teacher interface. |

## [exwm_joint/variants.py](../../exwm_joint/variants.py)

A single experimental intervention per run. Factors Mxy keep their original meaning.

| Symbol and definition | Contract |
|---|---|
| [`loss_weights(arm)`](../../exwm_joint/variants.py#L18) | Return an independent scalar weight map with only the requested auxiliary terms disabled. |
