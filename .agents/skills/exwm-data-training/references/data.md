# 获取训练输入

环境使用 Python 3.11 和项目依赖。先检查仓库 SHA256SUMS。以下例子中 DATA 为仓库外的存储路径。使用下载前先核对上游许可和目标机器的访问权。

## 已有便携包或私有镜像

```bash
python -m exwm_joint.acquire fit --mirror "$FIT_MIRROR" --out "$DATA/fit"
python -m exwm_joint.acquire fit --verify-only --out "$DATA/fit"
python -m exwm_joint.train --check-data --fit-pack "$DATA/fit"
```

FIT_MIRROR 为已获授权的 HTTPS 前缀或挂载目录。已验签的文件会复用，中断可以按文件重跑。清单 [fit_files.json](../../../../exwm_joint/fit_files.json) 列出 30 份文件，合计 1,361,595,864 字节，只有摘要、名称和大小。不要把口令拼入地址。没有共享入口时，数据持有者可按下一节在私有存储制备。新仓库本身不包含私有数据。

## 数据持有者从签发原件复算

EXWM_TRANSFER 指向已签发的 a100_m00/transfer，EXWM_PHYSICAL 指向 D293_fit。不要移动、复制整份混合分折输入给训练者。以下前两步只在内存里重建。最后一条仅在用户授权生成私有训练视图时执行，目标必须是全新目录。

```bash
export EXWM_TRANSFER EXWM_PHYSICAL
python -m exwm_joint.train --check-data --transfer "$EXWM_TRANSFER" --physical-dir "$EXWM_PHYSICAL"
python tools/verify_pack.py
python -m exwm_joint.fitpack --physical-dir "$EXWM_PHYSICAL" --private-output "$DATA/fit"
```

读取批次、发令和物理原件时核对固定 SHA。split=0 的 15,392 个入口窗口来自 100 个母组。保留同母、同回合、同路线、控制历史和历史图像，核对 50 ms 时钟、连续前缀、物理掩码、图像后的实发命令及 H0 身份。只导出使用训练折的帧编号与实际取到的图像。短窗 744 个，长窗 11,076 个。窗口计数有重叠。没有额外 100 ms 历史的 248 个长窗保留在源端，不做联合训练。读取器从前缀重建每拍 SHA、关节、轨迹和区间事件。每个文件验签，若来源更新，换批次独立复核，禁止改摘要让旧包通过。

## 视觉与语言

```bash
python -m exwm_joint.acquire text --out "$DATA/base"
python -m exwm_joint.acquire base --out "$DATA/base"
python -m exwm_joint.acquire base --verify-only --out "$DATA/base"
```

正式 world.pt 已封装视觉主干，只需 text。冷启动使用 base，包含 text、transfer/model.safetensors 和 vae 目录。默认从 Hugging Face 获取 [FLAN-T5-small](https://huggingface.co/google/flan-t5-small)、[DINOv3 ViT-S](https://huggingface.co/timm/vit_small_patch16_dinov3.lvd1689m) 与 [Wan VAE](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers/tree/main/vae)。也可加 --mirror 指向与 base 同布局的授权镜像。下载后校验内容摘要。FLAN 固定修订，DINO 与 Wan 用上游文件名和内容指纹。若上游主分支变化必须找回匹配的版本。

## LIBERO 与 LIBERO-Plus

当前只处理这两个项目。读取[原件与标注说明](../../../../docs/DATA.md)和[评测范围](../../../../docs/BENCHMARKS.md)。先运行 `python -m benchmarks.libero` 确认任务身份，再对显式授权的 LIBERO 套件运行时钟核查。Plus 官方扰动只用于评测。图像时钟、动作执行回执和专家权限分开检查，缺项留空。不得把公开数据重命名为 D293 或改写原件指纹。
