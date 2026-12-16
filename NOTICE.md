# Sources and distribution

This checkout contains the EX-WM implementation, interface tests, research notes, metadata and aggregate diagnostics. No blanket license for the original project code is declared here. [LICENSE-Panda](LICENSE-Panda) is the retained third-party notice for Panda assets. It does not assign a license to every file in this repository.

Each external provider controls its own distribution terms. Review the versioned source before downloading or redistributing assets.

| Component | Upstream | Role |
|---|---|---|
| LIBERO | [Project](https://github.com/Lifelong-Robot-Learning/LIBERO) · [demonstrations](https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets) | Suite metadata, public demonstrations and simulator |
| LIBERO-Plus | [Project](https://github.com/sylvestf/LIBERO-plus) · [assets](https://huggingface.co/datasets/Sylvest/LIBERO-plus) | Evaluation perturbations |
| FLAN-T5-small | [Google](https://huggingface.co/google/flan-t5-small) | Frozen instructions |
| DINOv3 ViT-S | [timm model card](https://huggingface.co/timm/vit_small_patch16_dinov3.lvd1689m) | Semantic image features |
| Wan 2.2 | [Wan VAE](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers/tree/main/vae) | Per-frame visual features |

The documentation layout takes inspiration from [openpi](https://github.com/Physical-Intelligence/openpi), [JEPA-WMs](https://github.com/facebookresearch/jepa-wms) and [LeRobot](https://github.com/huggingface/lerobot). Their software, model weights and research results are separate from EX-WM.
