# EX-WM LIBERO Toolkit (`exwm_tcc`)

## Part I — Executive Overview

### Project scope and isolation

This package collects the LIBERO replay, training, evaluation, Jacobian finite-difference, and corrective-trajectory code with compact, redacted experiment reports. The upstream `SHA256SUMS` inventory is preserved unchanged (118/118); datasets, caches, weights, simulator assets, and run outputs stay outside version control. Configure local locations through environment variables such as `$EXWM_DATA`, `$EXWM_RUNS`, `$EXWM_NVME`, and `$EXWM_GRAPHICS`, or pass them as CLI arguments. No host-specific path is required by the package.

### Milestones at a glance

| Stage | Goal | Main modules | Representative historical result | Report |
|---|---|---|---|---|
| 1 | LIBERO CPU replay and two-level cache acceleration (MVP50) | `replay_libero.py`, `cache.py`, `dataset.py` | 50-episode MVP; replay/cache parity checks passed | [`reports/mvp50/`](reports/mvp50/) |
| 2 | Opt-0–3: profiling/compile speedup, GC0 selection, three-seed attribution, cosine-LR cold-start unlock | `profile_mvp.py`, `train_fast.py`, `eval_fast.py` | Opt-0 compiled path measured 1.19× legacy speed with equivalence passing; three-seed attribution remains separate | [`reports/mvp50_opt/`](reports/mvp50_opt/) |
| 3 | Batch-size/LR Pareto tuning, offline H2 diagnostics, and online closed-loop evaluation | `train_fast.py`, `eval_fast.py`, `eval_closed_loop.py` | 16 configurations. Historical H8 loss ranges from 0.701 at 186.6 windows/s to 0.776 at 571.4 windows/s along the measured frontier | [`reports/mvp50_bs_lr/`](reports/mvp50_bs_lr/) |
| 4 | Entity-attention diagnosis and repair, three seeds on Task 0, and independent replication of the same recipe on Tasks 1 and 8 | `diag_entity_attn.py`, `entity_fix.py`, `train_fast.py` | Historical Champ_M10 reached 9/10 on Task 1 and 10/10 on Task 8 at `warm_start=18, k=8`. On Task 8, `Base_M11` also reached 10/10 at that setting and all four groups scored 0/10 at cold start | [`reports/opt24h/`](reports/opt24h/) |
| 5 | H2 OSC finite-difference counterfactual tangent pipeline | `fd_data.py`, `collect_jacobian_fd.py`, `eval_jacobian_fd.py` | On 80 roots, object-slot cosine rises 0.058 baseline → 0.360 at FD weight 5 | [`reports/jacobian_fd/`](reports/jacobian_fd/) |
| 6 | CPU corrective-trajectory generation and zero-privilege System-2 closed loop | `corrective/` | `val_10` cold-start mean 45.0% → 92.5%; `M10` reaches 100% (10/10); independent `ood_random_20` recheck | [`reports/corrective_rsi/`](reports/corrective_rsi/) |

### Directory index and setup

Core modules: replay and dataset/cache (`replay_libero.py`, `dataset.py`, `cache.py`); optimization and evaluation (`profile_mvp.py`, `train_fast.py`, `eval_fast.py`, `eval_closed_loop.py`); entity diagnostics (`diag_entity_attn.py`, `entity_fix.py`); finite differences (`fd_data.py`, `collect_jacobian_fd.py`, `eval_jacobian_fd.py`); corrective data and selector evaluation (`corrective/`).

Reports are under [`reports/`](reports/).

Run these Bash examples from the repository root containing the sibling directories `exwm_core/`, `exwm_joint/`, and `exwm_tcc/`, using `python -m exwm_tcc.<module>`. The staged package alone does not include the two upstream packages. Use a Python environment with the project dependencies and PyTorch, plus a LIBERO/MuJoCo environment with the LIBERO checkout, original demo HDF5 files, BDDL assets, and renderer libraries for simulator commands.

Set `EXWM_NVME` for the local experiment volume, `EXWM_DATA` for datasets and caches, `EXWM_RUNS` for checkpoints and outputs, `EXWM_GRAPHICS` for renderer libraries, and `EXWM_SIM_PYTHON` to the Python executable in the simulator environment. Set `CUDA_VISIBLE_DEVICES` to the assigned numeric GPU index or list for closed-loop evaluation. Substitute local files for the example geometry, dynamics, and policy checkpoints and prepare TaskWords assets under `$EXWM_DATA/text`. Point `EXWM_RUNS` to a dedicated output directory outside source and reports. The HTTP example also needs `EXWM_SELECTOR_URL` for a compatible selector.

## Part II — Detailed Modules and Results

### 1. Replay, caching, and MVP50

The replay pipeline converts simulator demonstrations into aligned image/physical records. The cache has visual and physical levels so repeated training/evaluation avoids rebuilding unchanged inputs. The initial milestone established the replay and cache path over the 50-episode MVP dataset; detailed parity, split, and cache records are in `reports/mvp50/`.

Example:

```bash
python -m exwm_tcc.replay_libero --hdf5 "$EXWM_DATA/libero_raw/task_demo.hdf5" --out "$EXWM_DATA/mvp50"
python -m exwm_tcc.cache --dataset "$EXWM_DATA/mvp50" --out "$EXWM_DATA/visual_cache"
python -m exwm_tcc.cache --dataset "$EXWM_DATA/mvp50" --out "$EXWM_DATA/root_cache" \
  --visual-cache "$EXWM_DATA/visual_cache" --geometry "$EXWM_RUNS/geometry.pt"
```

The source bundle records only the tested split and parity checks. It does not establish broad benchmark coverage or simulator fidelity beyond those checks.

### 2. Optimization, GC0, and cosine learning rate

Profiling separated compile warm-up from steady-state throughput. GC0 selection compared candidate checkpoints on the frozen validation protocol, while the three-seed report preserves seed variability instead of presenting one run as a general guarantee. The cosine schedule was tested as a cold-start optimization; use the recipe report alongside the seed and closed-loop records.

```bash
python -m exwm_tcc.train_fast --stage joint --dataset "$EXWM_DATA/mvp50" --out "$EXWM_RUNS/opt" \
  --mode M00 --root-cache "$EXWM_DATA/root_cache" --dynamics "$EXWM_RUNS/dynamics.pt" \
  --text-dir "$EXWM_DATA/text" --lr-schedule cosine --steps 4096
python -m exwm_tcc.eval_fast --dataset "$EXWM_DATA/mvp50" --root-cache "$EXWM_DATA/root_cache" \
  --geometry "$EXWM_RUNS/geometry.pt" --dynamics "$EXWM_RUNS/dynamics.pt" \
  --text-dir "$EXWM_DATA/text" --heads "M00=$EXWM_RUNS/opt/M00_4096.pt" --split val \
  --out "$EXWM_RUNS/opt_eval_val.json"
```

Results: `reports/mvp50_opt/`. The protocol is task-specific and its offline validation losses do not substitute for closed-loop success.

### 3. Batch-size/LR Pareto search and evaluation

Four rounds cover the Trial 0 anchor and 16 measured configurations. Trial 16 (`bs=128`) has offline `eval_val` metrics, including endpoint and action metrics for short H2 windows where recorded. Its online closed-loop success is reported separately at `warm_start=0` (cold start) and `warm_start=18` (demonstration handoff).

```bash
python -m exwm_tcc.train_fast --stage joint --dataset "$EXWM_DATA/mvp50" --out "$EXWM_RUNS/trial16" \
  --mode M00 --root-cache "$EXWM_DATA/root_cache" --dynamics "$EXWM_RUNS/dynamics.pt" \
  --text-dir "$EXWM_DATA/text" --batch-size 128 --allow-repeat-parents --lr 0.003 --steps 832 \
  --lr-schedule cosine --warmup-frac 0.05 --min-lr 0.00003 --weight-decay 0.02 \
  --val-every 64 --log-every 16
```

See `reports/mvp50_bs_lr/`. The staged raw bundle contains H2 measurements but does not identify a separate object explicitly named “short-tail”; no absent diagnostic is inferred.

### 4. Entity attention and opt24h replication

Entity attention was diagnosed, repaired through a reversible patch, and evaluated with ablations. The staged summary includes R0–R3b records. Standalone raw `diag/` outputs are outside its coverage. See [`entity_diag_and_ablation_summary.json`](reports/opt24h/entity_diag_and_ablation_summary.json).

```bash
python -m exwm_tcc.diag_entity_attn --dataset "$EXWM_DATA/mvp50" --root-cache "$EXWM_DATA/root_cache" \
  --geometry "$EXWM_RUNS/geometry.pt" --dynamics "$EXWM_RUNS/dynamics.pt" \
  --text-dir "$EXWM_DATA/text" --heads "M00=$EXWM_RUNS/opt/M00_4096.pt" \
  --out "$EXWM_RUNS/entity_diag.json"
python -m exwm_tcc.eval_closed_loop --dataset "$EXWM_DATA/mvp50" \
  --heads "M00=$EXWM_RUNS/M00.pt" "M01=$EXWM_RUNS/M01.pt" "M10=$EXWM_RUNS/M10.pt" "M11=$EXWM_RUNS/M11.pt" \
  --dynamics "$EXWM_RUNS/dynamics.pt" --text-dir "$EXWM_DATA/text" \
  --libero-src "$EXWM_NVME/libero_src" --sim-python "$EXWM_SIM_PYTHON" \
  --hdf5 "$EXWM_DATA/libero_raw/task_demo.hdf5" --out "$EXWM_RUNS/closed_loop"
```

The Task 0 three-seed comparison and the Task 1 and Task 8 **同配方跨任务独立训练与复验** use separate protocols. Each task uses its own dataset and independently trained checkpoints. In the historical Task 8 run, `Champ_M10` and `Base_M11` each scored 10/10 at `warm_start=18, k=8`. At `warm_start=0, k=4`, `Base_M00`, `Base_M11`, `Champ_M10`, and `Champ_M11` each scored 0/10. [Task 0 seeds](reports/opt24h/task0_3seeds_summary.json) · [Task 1 and Task 8 results](reports/opt24h/cross_task_summary.json)

### 5. H2 OSC finite differences

The Jacobian-FD pipeline samples action perturbations, aligns finite-difference targets, and compares initialization, baseline, and two FD-loss weights. Contact-active labels follow the recorded MuJoCo root-boundary contact definition in the source evaluations.

```bash
python -m exwm_tcc.collect_jacobian_fd --dataset "$EXWM_DATA/mvp50" --libero-src "$EXWM_NVME/libero_src" \
  --hdf5-dir "$EXWM_DATA/libero_raw" --out "$EXWM_DATA/fd_pairs"
python -m exwm_tcc.eval_jacobian_fd --dataset "$EXWM_DATA/mvp50" --root-cache "$EXWM_DATA/root_cache" \
  --geometry "$EXWM_RUNS/geometry.pt" --dynamics "$EXWM_RUNS/dynamics.pt" \
  --fd-data "$EXWM_DATA/fd_pairs" --out "$EXWM_RUNS/fd_eval.json"
```

See `reports/jacobian_fd/exp1_summary.json`. FD metrics describe the staged held-out windows and contact strata; they do not establish causal improvement in physical-robot behavior.

### 6. Corrective trajectories and observation-only external System-2

The corrective pipeline collects physics-based failure and recovery trajectories on CPU and trains on the corrective trajectories. The isolation audit checks disjoint parent groups, zero exact initial-state overlap, and L2 separation of state vectors with the time column removed. The historical minimum distance to validation states is `min_val_state_l2 = 0.09995`.

The selector receives only allowlisted proprioception, observation history, and world-model candidate summaries. It selects one supplied candidate and a bounded override horizon. Invalid requests or responses, HTTP failures, and timeouts fall back to the world-model choice. C2/D2 were historically measured with an external selector backend, where `low` was a setting of that backend. The generic `external_http` client below passed local mocked HTTP and timeout fallback tests. The historical experiment has not been rerun with this client.

```bash
python -m exwm_tcc.corrective.collect_cpu --mvp-dataset "$EXWM_DATA/mvp50" --libero-src "$EXWM_NVME/libero_src" --out-dir "$EXWM_DATA/corrective" --num-episodes 150 --workers 24
python -m exwm_tcc.corrective.package_dataset --render-only --corrective-dirs "$EXWM_DATA/corrective" \
  --libero-src "$EXWM_NVME/libero_src" --graphics-dir "$EXWM_GRAPHICS"
python -m exwm_tcc.corrective.package_dataset --package --mvp-dataset "$EXWM_DATA/mvp50" --corrective-dirs "$EXWM_DATA/corrective" --libero-src "$EXWM_NVME/libero_src" --out-dir "$EXWM_DATA/merged"
python -m exwm_tcc.corrective.slowthink_eval --mode M10 --slowthink-mode external_http \
  --external-http-url "$EXWM_SELECTOR_URL" --dataset "$EXWM_DATA/merged" --head "$EXWM_RUNS/M10.pt" \
  --dynamics "$EXWM_RUNS/dynamics.pt" --text-dir "$EXWM_DATA/text" \
  --libero-src "$EXWM_NVME/libero_src" --sim-python "$EXWM_SIM_PYTHON" \
  --hdf5 "$EXWM_DATA/libero_raw/task_demo.hdf5" --val-count 10 --train-count 0 --out "$EXWM_RUNS/eval.json"
```

In the historical Task 0 evaluation, corrective training raised the `val_10` cold-start aggregate from 45.0% (18/40) to 92.5% (37/40). `M10` was 10/10. The same comparison on audited `ood_random_20` resets went from 28.75% (23/80) to 65.0% (52/80). `warm_start=18` changes the policy handoff and yields a different success profile. [Numerical summary](reports/corrective_rsi/summary.json) · [Technical report](reports/corrective_rsi/REPORT_20261219.md)

**Boundaries.** These are Task 0 simulator results on finite episode sets. The staged experiments do not establish cross-task zero-shot transfer from corrective training, multi-seed confidence intervals for the corrective RSI comparison, or real-robot sim-to-real recovery. MuJoCo contact-stage labels and the `ood_random_20` lift threshold have the measurement caveats described in the report. The independent validation parent split and minimum start-state distance are reported separately from training-window counts.
