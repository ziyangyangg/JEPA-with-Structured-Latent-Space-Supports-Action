# EX-WM TCC · LIBERO Spatial MVP50

`tcc` 是独立开发分支。本次训练代码与公开报告统一放在 `exwm_tcc/`，上游 `exwm_core/`、`exwm_joint/`、`SHA256SUMS` 和 `fit_files.json` 零修改。运行时复用上游模型、损失和评测。发布目录包含源码和轻量报告，数据、缓存、权重和 checkpoint 需另行准备。

## 训练与缓存

1. `replay_libero.py` 在 CPU 上从公开 LIBERO HDF5 读已录制的 RGB，用 MuJoCo `mj_forward` 从步边界状态重建运动学和接触，整个重放不创建 OpenGL 上下文。每个窗口只使用同 episode 的历史与未来，按母组隔离 train/val。
2. Level-1 将冻结的 DINOv3 和 Wan2.2 VAE RGB 特征缓存为 fp16，读出转回 FP32。`geometry` 仍更新可训练的视觉融合与几何模块。
3. Level-2 用训练完成并冻结的 geometry 生成 `StepRoot` 与 `FutureTeacher` 所需特征，供 `dynamics`、`joint` 和评测复用。缓存按数据集、geometry checkpoint 和样本身份校验。
4. `joint-matrix` 启动 `M00/M01/M10/M11` 四个独立任务，每卡一个。四组共享 `batch_manifest.json`，按相同步骤取样。`M10` 开启 W→A，`M01` 开启 A→W，`M11` 同时开启两者。
5. `GeometryReadout` 所在的编译路径局部禁用 CUDA matmul TF32 和 autocast，使用 IEEE FP32 做旋转计算，避免舍入误差破坏 `R^T R` 正交检验。

## Gate 0 与续训

NVIDIA A100-SXM4-40GB 上用同一组 H8、batch=16 比较在线与缓存模式的 FP32 更新。Level-1 特征、Level-2 root、teacher 的最大绝对误差分别为 7.69e-05、1.23e-04、2.38e-06。源报告的缓存检查均通过。[Gate 0 原始字段（已脱敏）](reports/mvp50/gate0_level2_report.json)

| 阶段 | 在线 (ms/step) | 缓存 (ms/step) | 加速 | 首步 loss 绝对差 |
| --- | --- | --- | --- | --- |
| `geometry` | 2210.32 | 303.70 | 7.3× | 5.96e-07 |
| `dynamics` | 6363.03 | 373.32 | 17.0× | 3.81e-06 |
| `joint M10` | 8441.67 | 438.69 | 19.2× | 0 |

以单卡串行、不开缓存地跑四组 `joint` 为基准，用 `M10` 单卡实测步时代理四组，再假设四卡并行无额外开销，估算 `joint` 阶段墙钟加速为 **约 77×**。矩阵报告记录四个任务均退出码为 `0`，没有四卡墙钟实测。Gate 0 源报告未包含 `ddp_check`，所以 **DDP 等价性未验证**。`pilot_audit.py --ddp-gpus` 可补跑单卡和 DDP 对照。[矩阵报告](reports/mvp50/matrix_report.json)

| 阶段 | 对照步数 | loss 最大绝对差 | consistent |
| --- | --- | --- | --- |
| `geometry` | 6 vs 3+3 | 2.38e-07 | `true` |
| `dynamics` | 6 vs 3+3 | 0 | `true` |
| `joint M10` | 6 vs 3+3 | 2.38e-07 | `true` |

上表比较连续和断点续训日志的逐步 loss，使用独立探针的 `atol=1e-05`。独立 `M10_3 → M10_4` 对照中，直接更新和恢复更新的 loss 都是 `1.17569899559021`，独立连续训练参考为 `1.1756988763809204`。相对独立参考，loss、参数、优化器的最大绝对差分别为 1.19e-07、2.67e-06、3.73e-09，`consistent=true`。[续训摘要与完整 loss 序列](reports/mvp50/resume_parity_summary.json)

## 数据集

| 数据集 | 任务 / 示范 / 帧 | Train 母组 | Train H2 / H8 | Val 母组 | Val H2 / H8 | parent_intersection_empty |
| --- | --- | --- | --- | --- | --- | --- |
| `libero_spatial_mvp` | 1 / 50 / 5,018 | 40 | 240 / 3,097 | 10 | 60 / 621 | `true` |
| `libero_spatial_500` | 10 / 500 / 61,750 | 400 | 2,400 / 39,244 | 100 | 600 / 9,506 | `true` |

MVP50 使用 `pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate`。500-demo 数据已完成重放和划分，尚未开训。H8 含完整长窗口，H2 只含末端的短尾窗口，两池互斥。两套数据的采样间隔均为 50 ms，最大时钟误差 1.67e-14 s。用 `states[f+1]` 对齐观测，转移使用 `actions[f+1]`，对齐后的关节和夹爪状态最大绝对误差均为 0。两套数据在各自训练折拟合指尖标定，最大残差分别为 1.19e-07 m 和 1.19e-07 m。[全部任务、划分与对齐摘要](reports/mvp50/dataset_summary.json)

| 接触事件 | MVP50 正例率（正例数 / 有效数） | 500-demo 正例率（正例数 / 有效数） |
| --- | --- | --- |
| `one_finger` | 12.914% (648/5,018) | 11.391% (7,034/61,750) |
| `bilateral` | 11.538% (579/5,018) | 11.456% (7,074/61,750) |
| `strict_slip` | 0.322% (16/4,968) | 0.390% (239/61,250) |
| `release` | 1.610% (80/4,968) | 1.256% (769/61,250) |
| `physical_empty_v1` | 0.000% (0/0) | 0.000% (0/0) |
| `plate_contact` | 7.553% (379/5,018) | 6.573% (4,059/61,750) |

接触标签来自公开 LIBERO 标准示范的步边界重建（`boundary_reconstructed`），不含 D293 路线 12 纠偏轨迹。正例用 `events & event_valid` 计数，分母为 `event_valid` 的计数。`physical_empty_v1` 无正例、`valid=0`，表中零值是存储约定，无有效正例率。

## MVP50 Held-out Val

同一任务的 10 个未见母组，`per_parent=0`，评估每个符合条件的窗口。下表的 GC0 指标在母组层面汇总。

| GC0 指标（↓） | H8（621 窗口） | H2（60 窗口） |
| --- | --- | --- |
| `h0_mm` | 15.78 | 14.50 |
| `fde_mm` | 15.91 | 13.97 |
| `copy_fde_mm` | 19.60 | 14.55 |
| `delta_ade_mm` | 3.00 | 1.80 |
| `zero_ade_mm` | 4.16 | 0.48 |
| `constant_velocity_ade_mm` | 26.80 | 9.30 |
| `event_brier` | 0.0643 | 0.1044 |
| `visual_mse` | 6.80e-03 | 1.12e-03 |
| `copy_visual_mse` | 6.23e-05 | 3.71e-06 |

H8 的 `visual_mse` **6.80e-03** 明显高于 `copy_visual_mse` **6.23e-05**。H2 短尾的 `delta_ade_mm` **1.80** 高于 `zero_ade_mm` **0.48**。[验证报告](reports/mvp50/eval_val.json)

四组使用相同的验证窗口。下表给出 `M00` 均值和各组相对 `M00` 的差值。区间按母组配对 bootstrap，负差值表示误差降低。`switch_*` 只看夹爪切换窗口，H8 为 153 窗口 / 10 母组，H2 为 3 窗口 / 2 母组。

**H8**

| 指标（↓） | M00 mean | M10 Δ [95% CI] | M01 Δ [95% CI] | M11 Δ [95% CI] |
| --- | --- | --- | --- | --- |
| `translation_cmd_l2` | 0.3913 | -0.0913 [-0.1121, -0.0716] | -0.0795 [-0.0940, -0.0655] | -0.0766 [-0.0981, -0.0543] |
| `rotation_cmd_l2` | 0.0853 | -0.0036 [-0.0074, -9.41e-05] | -0.0036 [-0.0067, -0.0009] | -0.0047 [-0.0066, -0.0022] |
| `jaw_error` | 0.0695 | +0.0029 [-0.0044, 0.0115] | -0.0012 [-0.0109, 0.0084] | +0.0029 [-0.0064, 0.0171] |
| `switch_translation_cmd_l2` | 0.3492 | -0.0856 [-0.1210, -0.0507] | -0.0606 [-0.1098, -0.0171] | -0.0626 [-0.0998, -0.0267] |
| `switch_jaw_error` | 0.5012 | +0.0295 [-0.0580, 0.1268] | +0.0723 [-0.0250, 0.1795] | -0.0685 [-0.1935, 0.0583] |
| `goal_object_delta_mm` | 3.4661 | -0.4193 [-0.4993, -0.2998] | -0.5347 [-0.6243, -0.4347] | -0.5177 [-0.6439, -0.3772] |
| `goal_contact_brier` | 0.0693 | -0.0004 [-0.0031, 0.0024] | -0.0023 [-0.0057, 0.0010] | +0.0003 [-0.0027, 0.0034] |

**H2**

| 指标（↓） | M00 mean | M10 Δ [95% CI] | M01 Δ [95% CI] | M11 Δ [95% CI] |
| --- | --- | --- | --- | --- |
| `translation_cmd_l2` | 0.3041 | -0.0392 [-0.0715, -0.0154] | +0.0223 [-0.0173, 0.0588] | -0.0313 [-0.0597, -0.0048] |
| `rotation_cmd_l2` | 0.0787 | -0.0020 [-0.0112, 0.0067] | +0.0111 [-0.0004, 0.0230] | -0.0053 [-0.0170, 0.0051] |
| `jaw_error` | 0.0917 | +0.0083 [-0.1000, 0.1250] | +0.0917 [0.0000, 0.2167] | -0.0333 [-0.1583, 0.0667] |
| `switch_translation_cmd_l2` | 0.4838 | -0.1353 [-0.1597, -0.1109] | -0.1034 [-0.1460, -0.0609] | -0.1598 [-0.2948, -0.0248] |
| `switch_jaw_error` | 0.5000 | +0.2500 [0.0000, 0.5000] | +0.2500 [0.0000, 0.5000] | 0.0000 [0.0000, 0.0000] |
| `goal_object_delta_mm` | 1.5324 | -0.0262 [-0.0689, 0.0086] | +0.0338 [-0.0340, 0.0796] | -0.0087 [-0.0495, 0.0439] |
| `goal_contact_brier` | 0.0746 | -0.0057 [-0.0147, 0.0034] | -0.0002 [-0.0111, 0.0098] | -0.0055 [-0.0142, 0.0045] |

**H8 的双因素对照**

| H8 指标 | W→A Δ [95% CI] | A→W Δ [95% CI] | interaction Δ [95% CI] |
| --- | --- | --- | --- |
| `translation_cmd_l2` | -0.0442 [-0.0625, -0.0267] | -0.0324 [-0.0399, -0.0241] | +0.0941 [0.0669, 0.1215] |
| `rotation_cmd_l2` | -0.0023 [-0.0047, -3.00e-05] | -0.0023 [-0.0044, -0.0004] | +0.0026 [-0.0008, 0.0076] |
| `jaw_error` | +0.0035 [-0.0038, 0.0122] | -0.0006 [-0.0070, 0.0066] | +0.0012 [-0.0081, 0.0100] |
| `switch_translation_cmd_l2` | -0.0438 [-0.0727, -0.0172] | -0.0188 [-0.0364, -0.0017] | +0.0835 [0.0133, 0.1702] |
| `switch_jaw_error` | -0.0557 [-0.1432, 0.0263] | -0.0129 [-0.0813, 0.0585] | -0.1703 [-0.2989, -0.0476] |
| `goal_object_delta_mm` | -0.2012 [-0.2733, -0.1217] | -0.3166 [-0.3825, -0.2427] | +0.4363 [0.2994, 0.5593] |
| `goal_contact_brier` | +0.0011 [-0.0002, 0.0026] | -0.0008 [-0.0028, 0.0011] | +0.0030 [-6.50e-05, 0.0065] |

H8 常规平移、旋转的 W→A 和 A→W 主效应为负，常规夹爪的区间跨零。H2 的对照来自短尾，切换子集尤其小。H2 双因素区间、各组完整均值和训练折诊断见报告。[验证报告](reports/mvp50/eval_val.json) · [训练折报告](reports/mvp50/eval_train.json)

**`frozen_query`**

| H8 / M10 指标 | W→A on | W→A off | off − on [95% CI] | 母组 / 窗口 |
| --- | --- | --- | --- | --- |
| `jaw_error` | 0.0723 | 0.1083 | +0.0360 [0.0183, 0.0544] | 10 / 621 |
| `rotation_cmd_l2` | 0.0817 | 0.1045 | +0.0228 [0.0135, 0.0310] | 10 / 621 |
| `switch_jaw_error` | 0.5307 | 0.1766 | -0.3541 [-0.5205, -0.1911] | 10 / 153 |
| `switch_translation_cmd_l2` | 0.2636 | 0.3907 | +0.1270 [0.0494, 0.1975] | 10 / 153 |
| `translation_cmd_l2` | 0.3000 | 0.4287 | +0.1287 [0.0976, 0.1589] | 10 / 621 |

在冻结的 `M10` 上关闭 W→A，H8 平移误差显著恶化，`switch_jaw_error` 反而从 **0.5307** 降至 **0.1766**。这是同一 checkpoint 的推理诊断。H2 和 `M11` 的诊断也保留在报告中。[验证报告](reports/mvp50/eval_val.json)

这批结果只覆盖单任务、单 seed（71）、短程训练（`geometry` 512 步、`dynamics` 2048 步、`joint` 每组 2048 步）和 10 个验证母组的离线评测。不构成多任务泛化或在线闭环成功率结论，也不直接对标 D293 绝对分数。

## 复现命令速查

在 Bash 中设置 `$EXWM_ROOT`（EX-WM 仓库根目录）、`$EXWM_NVME`（数据及运行输出目录）、`$EXWM_VENV`（带 CUDA 的 EX-WM Python 环境）和 `$LIBERO_VENV`（带 MuJoCo、robosuite、h5py、NumPy、Pillow 的重放环境）。按上游文档准备 EX-WM 模型资产、冻结文本权重和 `tools.frozen_query`，将公开 LIBERO Spatial HDF5 放到下例的数据目录。

```bash
cd "$EXWM_ROOT"

raw="$EXWM_NVME/datasets/libero_raw/libero_spatial"
dataset="$EXWM_NVME/datasets/libero_spatial_mvp"
run="$EXWM_NVME/runs/mvp50"
visual="$run/visual_cache"
roots="$run/root_cache"
text="$EXWM_ROOT/data/base/text"
geometry="$run/geometry/geometry_512.pt"
dynamics="$run/dynamics/dynamics_2048.pt"
matrix="$run/joint_matrix"
py="$EXWM_VENV/bin/python"

"$LIBERO_VENV/bin/python" -m exwm_tcc.replay_libero \
  --hdf5 "$raw/pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate_demo.hdf5" \
  --out "$dataset" --seed 71
# 500-demo 数据准备：将 --hdf5 改为 "$raw/"*_demo.hdf5，并指定新的 --out。

"$py" -m exwm_tcc.cache --dataset "$dataset" --out "$visual" --dtype float16
"$py" -m exwm_tcc.train_fast --stage geometry --dataset "$dataset" \
  --visual-cache "$visual" --out "$run/geometry" --steps 512 \
  --seed 71 --batch-size 16 --precision fp32 --device cuda
"$py" -m exwm_tcc.cache --dataset "$dataset" --out "$roots" \
  --geometry "$geometry" --visual-cache "$visual"
"$py" -m exwm_tcc.train_fast --stage dynamics --dataset "$dataset" \
  --geometry "$geometry" --root-cache "$roots" --out "$run/dynamics" \
  --steps 2048 --seed 71 --batch-size 16 --precision fp32 --device cuda
"$py" -m exwm_tcc.train_fast --stage joint-matrix --dataset "$dataset" \
  --geometry "$geometry" --dynamics "$dynamics" --root-cache "$roots" \
  --text-dir "$text" --out "$matrix" --gpus 0,1,2,3 --steps 2048 \
  --seed 71 --batch-size 16 --precision fp32

"$py" -m exwm_tcc.pilot_audit --dataset "$dataset" --visual-cache "$visual" \
  --root-cache "$roots" --geometry "$geometry" --dynamics "$dynamics" \
  --text-dir "$text" --seed 71 --out "$run/gate0_level2_report.json"
# DDP 对照可另加 --ddp-gpus 0,1,2,3。

"$py" -m exwm_tcc.eval_fast --dataset "$dataset" --root-cache "$roots" \
  --geometry "$geometry" --dynamics "$dynamics" --text-dir "$text" \
  --heads "M00=$matrix/M00/M00_2048.pt" "M10=$matrix/M10/M10_2048.pt" \
          "M01=$matrix/M01/M01_2048.pt" "M11=$matrix/M11/M11_2048.pt" \
  --seed 71 --split val --per-parent 0 --out "$run/eval_val.json"
# 训练折诊断使用 --split train --per-parent 1，并指定新的 --out。
```

续训对照中，连续与拆分运行都使用 `--steps 6`、同一 `--batch-manifest` 和其余相同的阶段参数。拆分运行先用 `--stop-at 3`，再用 `--resume` 指向第 3 步 checkpoint，保留同一输出目录以记录完整 loss 序列。下面复现 `M10` 的独立下一步对照。

```bash
probe="$run/resume_tests"
shared="$probe/batch_manifest.json"
joint_args=(--stage joint --mode M10 --dataset "$dataset"
  --geometry "$geometry" --dynamics "$dynamics" --root-cache "$roots"
  --text-dir "$text" --seed 71 --batch-size 16 --precision fp32
  --device cuda --val-every 0 --steps 6 --batch-manifest "$shared")

"$py" -m exwm_tcc.train_fast "${joint_args[@]}" --out "$probe/joint_res" --stop-at 3
"$py" -m exwm_tcc.train_fast "${joint_args[@]}" --out "$probe/joint_ref4" --stop-at 4
"$py" -m exwm_tcc.eval_fast --resume-only --dataset "$dataset" --root-cache "$roots" \
  --geometry "$geometry" --dynamics "$dynamics" --text-dir "$text" \
  --batch-manifest "$shared" --resume-check-ckpt "$probe/joint_res/M10_3.pt" \
  --resume-reference-ckpt "$probe/joint_ref4/M10_4.pt" --out "$probe/next_step.json"
```

运行生成的完整日志可能记录环境解析后的绝对路径，公开版报告使用 `<EXWM_ROOT>`、`<EXWM_NVME>` 占位。
