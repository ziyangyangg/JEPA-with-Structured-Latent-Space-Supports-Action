"""EX-WM 观测编码器。入口是 EncoderConfig 和 Encoder.forward。

每个决策时刻只编码一次，所有候选未来共享结果。输入只包括截至决策时刻的
相机记录、机器人实测状态、已执行的命令，以及可选的独立支持回合。
候选动作、未来标签、任务编号、仿真对象 ID 和文本条件均不进入这里。

数据流
    CameraHistory → MultiViewEncoder → 语义、局部 RGB、几何与可选 Wan 特征
    RobotHistory → ProprioEncoder / ActionEncoder → 状态行与历史命令行
    三类特征 → TokenPacker → SpacetimeEncoding → ObservationTokens

Encoder 对当前窗口和每个支持窗口分别执行上述流程，返回 EncoderOutput。
latent_formation.window_evidence 从同一批窗口和编码配置提取布局与实测字段，
TokenRouter 再据此拆分序列。tests/test_encoder.py 提供两类真实窗口的装配示例。

维度约定
    B 为批大小，T 为图像锚点数，V 为视角数，M = B*T*V，H、W 为原图高宽。
    S 为机器人状态边界数，N 为打包行数，D = 192。图像通道位于高宽之前。
    输入的最后一个锚点是当前帧。打包时当前帧在前，各视觉段按时间、视角、行、列展开。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from enum import IntEnum
from pathlib import Path
from typing import Literal

import torch
from torch import Tensor, nn
from torch.nn import functional as F

RobotInterface = Literal["D293_OSC", "L3_P", "L3_R1"]
ReferenceFrame = Literal["robot_base", "world"]
WanMode = Literal["W0", "W1", "W2", "W3"]
D = 192
# 每个接口依次给出状态总宽度、末尾可缺测的力字段宽度、实发命令宽度。
ROBOT_DIMS = {"D293_OSC": (18, 0, 7), "L3_P": (28, 5, 4), "L3_R1": (40, 9, 4)}
DINO_NAME = "vit_small_patch16_dinov3.lvd1689m"
LOCAL_DINO = (
    Path(__file__).resolve().parents[2]
    / "v71-run-1213/external/d3_timm/model.safetensors"
)


class TokenKind(IntEnum):
    """标记每一行的来源。TokenPacker 写入视觉、状态或命令编号，TokenRouter 据此核对布局。"""

    VISUAL = 0
    STATE = 1
    ACTION = 2


@dataclass(frozen=True)
class EncoderConfig:
    """配置 DINO 取层、融合与解冻范围、Wan 模式、历史网格边长和最大视角数。

    权重路径均为本地路径。W0 关闭 Wan，W1 预留离线教师，两者均不加载在线 VAE。
    W2 编码 RGB，W3 在有深度时还编码相机坐标系的 XYZ 点图。
    """

    # 以 1 为起点选取 Transformer 块，读取每块计算结束、池化前的特征。
    # (12,) 只读最后一层，(9,12) 为默认组合，(3,6,9,12) 等间隔取层。
    dino_layers: tuple[int, ...] = (9, 12)
    dino_fusion: Literal["concat", "mean"] = "concat"  # 取层结果沿通道拼接或逐位置取均值。
    trainable_dino_blocks: int = 0  # 仅解冻最后 k 块，最终归一化层保持冻结。
    dino_checkpoint: str | Path = LOCAL_DINO  # 未注入模型时读取的本地 .safetensors 文件。
    wan_mode: WanMode = "W0"  # 依次为关闭、离线教师、RGB、RGB 加相机系 XYZ。
    wan_checkpoint: str | Path | None = None  # W2/W3 本地 Diffusers vae/ 目录。
    wan_xyz_scale_m: float = 2.0  # 相机各轴的对称截断范围，单位为米。
    history_grid: int = 6  # 历史帧每个视角池化后的网格边长。
    max_views: int = 2  # 同一视角编号在各回合中须对应同一相机。

    def __post_init__(self) -> None:
        """检查本实例的层号顺序、尾层微调范围、融合方式、Wan 尺度和网格设置，非法时抛出 ValueError。"""
        layers = self.dino_layers
        if (
            not layers
            or tuple(sorted(set(layers))) != layers
            or any(type(i) is not int or not 1 <= i <= 12 for i in layers)
        ):
            raise ValueError(
                "dino_layers must be strictly increasing block numbers in 1..12"
            )
        if self.dino_fusion not in ("concat", "mean"):
            raise ValueError("dino_fusion must be concat or mean")
        k = self.trainable_dino_blocks
        if type(k) is not int or not 0 <= k <= 12 or (k and layers[-1] != 12):
            raise ValueError("Tail tuning needs 0..12 blocks and a readout at block 12")
        if self.wan_mode not in ("W0", "W1", "W2", "W3"):
            raise ValueError("Unknown Wan mode")
        if not math.isfinite(self.wan_xyz_scale_m) or self.wan_xyz_scale_m <= 0:
            raise ValueError("wan_xyz_scale_m must be positive and finite")
        if any(
            type(n) is not int or n < 1 for n in (self.history_grid, self.max_views)
        ):
            raise ValueError("history_grid and max_views must be positive integers")


@dataclass(frozen=True)
class CameraHistory:
    """保存一个窗口的 RGB、采集时间、内外参、有效位和可选轴向深度。

    像素中心取整数坐标。相机坐标轴依次向右、向下、向前，z 等于轴向深度。
    外参满足 X_ref = R_ref_from_camera @ X_camera + o_ref，ref 由 reference_frame 指定。
    静态标定可用 [V,3,3] 和 [V,4,4]，也可用批次或时间维为 1 的五维张量。
    移动腕部相机需要逐锚点提供位姿。RGB、标定和深度分别记录有效性。
    """

    reference_frame: ReferenceFrame  # 外参的目标坐标系，world 或 robot_base
    rgb: Tensor  # uint8 [B,T,V,3,H,W]，分支归一化前的原始图像
    time_s: Tensor  # float [B,T,V]，相对于决策时刻的实际采集时间，单位为秒
    frame_valid: Tensor  # bool [B,T,V]，RGB 帧可用性，与深度独立
    calibration_valid: Tensor  # bool [B,T,V]，内参 K 与相机位姿均可信
    intrinsics: Tensor  # float [B,T,V,3,3]，与图像变换后的像素坐标匹配
    reference_from_camera: Tensor  # float [B,T,V,4,4]，从相机系到参考系，平移单位为米
    depth_m: Tensor | None = None  # float [B,T,V,1,H,W]，沿光轴的深度，单位为米
    depth_valid: Tensor | None = None  # bool [B,T,V,1,H,W]，与 depth_m 成对提供


@dataclass(frozen=True)
class RobotHistory:
    """记录同一接口、同一参考系下的状态边界和相邻边界间已执行的命令。

    D293 状态依次为关节角 7、工具中心位置 3、旋转 6、带符号的手指位置 2。
    L3 状态依次为 q、dq、工具中心位置 3、旋转 6、锁存目标 4、上一区间的力矩或力。
    其中 q、dq 和力各占 m 维，P 的 m=5，R1 的 m=9。旋转按列连续存放前两列。
    工具位置、笛卡尔目标和命令轴须与相机参考系一致。各字段可用性由同形布尔掩码给出。
    """

    interface: RobotInterface  # 决定状态布局、命令维度与夹爪符号约定
    reference_frame: ReferenceFrame  # 须与同一窗口的相机参考系一致
    state: Tensor  # float [B,S,Dr]，Dr 依接口取 18、28 或 40
    state_valid: Tensor  # bool [B,S,Dr]，逐字段有效位
    time_s: Tensor  # float [B,S]，单位为秒，末边界为零
    actions: Tensor  # float [B,S-1,Du]，命令 j 在边界 j 到 j+1 之间执行
    action_valid: Tensor  # bool [B,S-1,Du]，实测值为零仍可有效

    def row_masks(self) -> tuple[Tensor, Tensor]:
        """根据接口和字段有效位返回状态行 [B,S]、命令行 [B,S-1] 的可读掩码。

        状态要求全部核心字段有效，L3 尾部的力可逐项缺失。命令要求整行完整，实测零值仍有效。
        """
        width, optional, _ = ROBOT_DIMS[self.interface]
        # 核心坐标必须全部可读，L3 尾部的力字段允许逐项缺测。
        # 命令中任一分量缺失，整条命令都不可用。
        core = self.state_valid[..., : width - optional]
        return core.all(-1), self.action_valid.all(-1)


@dataclass(frozen=True)
class ObservationWindow:
    """将相机历史 cameras 和机器人历史 robot 配成一次决策窗口或一个独立重置的支持回合。"""

    cameras: CameraHistory
    robot: RobotHistory


@dataclass(frozen=True)
class GeometryMaps:
    """汇集 CameraProjector 输出的相机中心、射线、两套坐标系下的三维点及有效位。

    GeometryEncoder 使用参考系几何，Wan 使用相机系点图。缺少深度时仍可使用标定有效的射线。
    """

    origin_ref: Tensor  # [B,T,V,3,H,W]，参考系下的相机中心
    ray_ref: Tensor  # [B,T,V,3,H,W]，无深度时也可得到的单位射线
    ray_valid: Tensor  # bool [B,T,V]，图像帧和标定均有效
    xyz_ref: Tensor  # [B,T,V,3,H,W]，供 GeometryEncoder 使用的参考系坐标，单位为米
    xyz_camera: Tensor  # [B,T,V,3,H,W]，供 Wan 使用的相机系坐标，单位为米
    depth_valid: Tensor  # bool [B,T,V,1,H,W]，射线和传感器读数有效，深度有限且为正


@dataclass(frozen=True)
class ObservationTokens:
    """保存打包特征 [B,N,D] 和逐行时间、时长、类型、视角、网格坐标及有效位。

    valid 为真表示可读，转换为注意力的 key_padding_mask 时需按接口约定取反。
    """

    values: Tensor  # [B,N,D]，无效行严格为零
    valid: Tensor  # bool [B,N]，True 表示下游查询可读
    time_s: Tensor  # float32 [B,N]，采集时刻、状态边界或命令结束时间
    duration_s: Tensor  # float32 [B,N]，只有历史命令行携带时长
    kind: Tensor  # int64 [B,N]，枚举值见 TokenKind
    view_id: Tensor  # int64 [B,N]，非视觉行填 -1
    grid_xy: Tensor  # float32 [B,N,2]，归一化格心 (x,y) 位于 [-1,1]，非视觉行填零


@dataclass(frozen=True)
class EncoderOutput:
    """将当前序列 current、按输入顺序保存的支持序列 support 与共享的参考系、接口交给隐表征模块。"""

    current: ObservationTokens
    support: tuple[ObservationTokens, ...]  # 保留采集顺序，时间轴相互独立。
    reference_frame: ReferenceFrame
    interface: RobotInterface


def _shape(name: str, x: Tensor, shape: tuple[int, ...], *, mask: bool = False) -> None:
    """按 name 标识字段，核对 x 的形状与 shape 一致，mask 为真时要求布尔型，否则要求浮点型。"""
    if x.shape != shape or (
        x.dtype != torch.bool if mask else not x.is_floating_point()
    ):
        expected = "bool" if mask else "float"
        raise ValueError(
            f"{name} expected {expected} {shape}, got {x.dtype} {tuple(x.shape)}"
        )


def _check_clock(times: Tensor, valid: Tensor, name: str) -> None:
    """沿末轴检查 times 中 valid 标记的时间严格递增、有限且不晚于零，忽略填充，用 name 定位错误。"""
    t = times.masked_fill(~valid, -torch.inf)
    earlier = t.cummax(-1).values[..., :-1]
    if (valid & (~times.isfinite() | (times > 0))).any() or (
        valid[..., 1:] & (t[..., 1:] <= earlier)
    ).any():
        raise ValueError(f"{name} must be finite, increasing and no later than zero")


def _validate_window(
    window: ObservationWindow, config: EncoderConfig
) -> tuple[Tensor, Tensor]:
    """按 config 检查 window 的参考系、图像尺寸、字段形状与时间轴，返回状态和命令行掩码。

    逐视角检查采集顺序。有效命令要求两个端点时间可用，即使相应状态缺失。
    每个样本至少需有一行可读观测，最后一个机器人边界必须为零秒。
    """
    c, r = window.cameras, window.robot
    if (
        c.reference_frame not in ("world", "robot_base")
        or c.reference_frame != r.reference_frame
    ):
        raise ValueError("Camera and robot reference_frame must agree")
    if c.rgb.ndim != 6 or c.rgb.dtype != torch.uint8 or c.rgb.shape[3] != 3:
        raise ValueError("rgb must be uint8 [B,T,V,3,H,W]")
    b, t, v, _, h, w = c.rgb.shape
    stride = 16 if config.wan_mode in ("W2", "W3") else 4
    if min(b, t, v, h, w) < 1 or v > config.max_views or h % stride or w % stride:
        raise ValueError(
            f"Invalid image dimensions or view count, H/W must be divisible by {stride}"
        )
    if t > 1 and config.history_grid > min(h, w) // 4:
        raise ValueError("history_grid cannot exceed the native local grid")
    _shape("frame_valid", c.frame_valid, (b, t, v), mask=True)
    _shape("calibration_valid", c.calibration_valid, (b, t, v), mask=True)
    _shape("camera time_s", c.time_s, (b, t, v))
    _check_clock(
        c.time_s.transpose(1, 2), c.frame_valid.transpose(1, 2), "camera time_s"
    )
    if r.interface not in ROBOT_DIMS or r.time_s.ndim != 2 or r.time_s.shape[1] < 1:
        raise ValueError("Expected a known interface and at least one state boundary")
    s = r.time_s.shape[1]
    dr, _, du = ROBOT_DIMS[r.interface]
    _shape("robot time_s", r.time_s, (b, s))
    _shape("state", r.state, (b, s, dr))
    _shape("state_valid", r.state_valid, (b, s, dr), mask=True)
    _shape("actions", r.actions, (b, s - 1, du))
    _shape("action_valid", r.action_valid, (b, s - 1, du), mask=True)
    state_rows, action_rows = r.row_masks()
    # 即使状态传感器失效，命令的起止时间仍需有效。
    timed = state_rows.clone()
    timed[:, :-1] |= action_rows
    timed[:, 1:] |= action_rows
    _check_clock(r.time_s, timed, "robot time_s")
    if (r.time_s[:, -1] != 0).any():
        raise ValueError("Rebase the final robot boundary to zero in each episode")
    if not (
        state_rows.any(1) | action_rows.any(1) | c.frame_valid.flatten(1).any(1)
    ).all():
        raise ValueError("A completely masked window cannot condition attention")
    return state_rows, action_rows


class Encoder(nn.Module):
    """把当前 ObservationWindow 和可选支持回合编码成 EncoderOutput，供同一决策的各候选复用。"""

    def __init__(
        self,
        config: EncoderConfig | None = None,
        *,
        dino_model: nn.Module | None = None,
        wan_vae: nn.Module | None = None,
    ) -> None:
        """根据可选 config 构建视觉、本体、命令、打包和时空编码模块。

        dino_model 和 wan_vae 可注入兼容模型，省略时按配置加载所需的本地权重。
        """
        super().__init__()
        self.config = config or EncoderConfig()
        self.visual = MultiViewEncoder(
            self.config, dino_model=dino_model, wan_vae=wan_vae
        )
        self.proprio = ProprioEncoder()
        self.action = ActionEncoder()
        self.pack = TokenPacker(self.config.history_grid)
        self.spacetime = SpacetimeEncoding(self.config.max_views)

    def forward(
        self,
        current: ObservationWindow,
        *,
        support: tuple[ObservationWindow, ...] = (),
    ) -> EncoderOutput:
        """接收当前窗口 current 和支持窗口元组 support，校验批大小、接口与参考系后分别编码。

        返回 EncoderOutput。各回合有独立时间零点，复用模型参数，避免把重置前后连成一段运动。
        """
        # 每个回合独立计时。直接拼接会把重置误当成运动。
        # 各回合共享权重，帧缓存保持独立。
        for ep in support:
            if (
                ep.robot.interface != current.robot.interface
                or ep.robot.reference_frame != current.robot.reference_frame
                or ep.cameras.rgb.shape[0] != current.cameras.rgb.shape[0]
            ):
                raise ValueError(
                    "Support must match the current batch, interface and reference"
                )
        return EncoderOutput(
            current=self.encode_window(current),
            support=tuple(self.encode_window(ep) for ep in support),
            reference_frame=current.robot.reference_frame,
            interface=current.robot.interface,
        )

    def encode_window(self, window: ObservationWindow) -> ObservationTokens:
        """校验单个 window，按行和字段掩码编码机器人数据，再与多视角特征合并为带时空信息的序列。"""
        state_rows, action_rows = _validate_window(window, self.config)
        c, r = window.cameras, window.robot
        # 仿射变换前先屏蔽整条无效记录，避免缺失字段中的 NaN
        # 进入前向结果或反向梯度。
        p = self.proprio(r.interface, r.state, r.state_valid & state_rows[..., None])
        a = self.action(r.interface, r.actions, r.action_valid & action_rows[..., None])
        tokens = self.pack(
            self.visual(c),
            p,
            a,
            frame_time_s=c.time_s,
            frame_valid=c.frame_valid,
            state_time_s=r.time_s,
            state_rows=state_rows,
            action_rows=action_rows,
        )
        return self.spacetime(tokens)


class MultiViewEncoder(nn.Module):
    """输入 CameraHistory，在每个时间和视角内融合各视觉分支，保留原图四分之一分辨率的网格。"""

    def __init__(
        self,
        config: EncoderConfig,
        *,
        dino_model: nn.Module | None = None,
        wan_vae: nn.Module | None = None,
    ) -> None:
        """用 config 和可选 dino_model、wan_vae 组装各分支。只有 W2、W3 接受在线 VAE。"""
        super().__init__()
        online = config.wan_mode in ("W2", "W3")
        if not online and wan_vae is not None:
            raise ValueError("Only W2/W3 accept an online VAE")
        self.projector = CameraProjector()
        self.dino = DinoV3Backbone(config, dino_model)
        self.local = LocalVisualCNN()
        self.geometry = GeometryEncoder()
        self.wan_mode = config.wan_mode
        self.wan = WanVAEEncoder(config, wan_vae) if online else None
        self.fusion = VisualFusion(self.dino.out_channels)

    def forward(self, cameras: CameraHistory) -> Tensor:
        """从 cameras 提取语义、局部纹理、标定几何和可选 Wan 特征，返回 [B,T,V,D,H/4,W/4]。

        每个锚点独立编码。W3 仅在提供深度时调用点图分支，融合时分别使用帧、射线和深度掩码。
        """
        maps = self.projector(cameras)
        semantic = self.dino(cameras.rgb)
        local = self.local(cameras.rgb)
        geometry = self.geometry(maps)
        wan_rgb = wan_xyz = None
        if self.wan is not None:
            wan_rgb = self.wan(
                cameras.rgb, modality="rgb", frame_valid=cameras.frame_valid
            )
            if self.wan_mode == "W3" and cameras.depth_m is not None:
                wan_xyz = self.wan(
                    maps.xyz_camera,
                    modality="pointmap",
                    frame_valid=cameras.frame_valid,
                    point_valid=maps.depth_valid,
                )
        return self.fusion(
            semantic=semantic,
            local=local,
            geometry=geometry,
            wan_rgb=wan_rgb,
            wan_xyz=wan_xyz,
            frame_valid=cameras.frame_valid,
            ray_valid=maps.ray_valid,
            depth_valid=maps.depth_valid,
        )


class DinoV3Backbone(nn.Module):
    """用 timm 的 DINOv3-S/16 从 RGB 读取指定层的空间特征，CLS 和四个寄存器由 timm 移除。"""

    def __init__(self, config: EncoderConfig, model: nn.Module | None = None) -> None:
        """按 config 加载本地权重或采用传入的 model，核对网络规格并将层号转为从零开始的索引。

        默认冻结全部参数，按配置仅解冻末尾若干块。记录输出通道数及图像标准化常量。
        """
        super().__init__()
        if model is None:
            import timm

            path = Path(config.dino_checkpoint)
            if not path.is_file() or path.suffix != ".safetensors":
                raise FileNotFoundError(
                    f"Expected local DINOv3-S/16 .safetensors at {path}"
                )
            model = timm.create_model(
                DINO_NAME,
                pretrained=False,
                checkpoint_path=str(path),
                num_classes=0,
                img_size=96,
            )
        if (
            len(model.blocks) != 12
            or model.num_prefix_tokens != 5
            or model.num_features != 384
        ):
            raise ValueError(
                "Expected 12 DINOv3-S/16 blocks, five prefix tokens and width 384"
            )
        self.model = model.requires_grad_(False)
        self.layers = config.dino_layers
        # 只在此处将 1 起始层号转为 0 起始索引。默认传列表 [8,11]，
        # 因为 timm 会把单个整数 k 解释为取最后 k 层。
        self.indices = [layer - 1 for layer in self.layers]
        self.fusion = config.dino_fusion
        self.out_channels = 384 * (len(self.layers) if self.fusion == "concat" else 1)
        self.first_trainable = 12 - config.trainable_dino_blocks
        for block in self.model.blocks[self.first_trainable :]:
            block.requires_grad_(True)
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )
        self.train(self.training)

    def extra_repr(self) -> str:
        """读取当前实例的层号、索引、融合方式、输出宽度和可训练范围，返回模型日志用的描述字符串。"""
        return (
            f"blocks_1based={self.layers}, timm_indices={self.indices}, "
            f"fusion={self.fusion}, out_channels={self.out_channels}, "
            f"trainable_tail={12 - self.first_trainable}, prefix_removed_by=timm"
        )

    def train(self, mode: bool = True) -> DinoV3Backbone:
        """按 mode 切换可训练尾层，冻结部分和最终归一化层始终保持评估模式，返回自身。"""
        super().train(mode)
        self.model.eval()
        for block in self.model.blocks[self.first_trainable :]:
            block.train(mode)
        return self

    def forward(self, rgb: Tensor) -> Tensor:
        """将 uint8 的 rgb [B,T,V,3,H,W] 缩放到 96×96 并标准化，提取指定层的 6×6 特征图。

        按通道拼接或逐层求均值，返回 [B,T,V,C,6,6]。默认拼接第 9、12 层，C=768。
        """
        # 只有语义分支缩放图像，局部 RGB、深度和内参 K 均保持原尺度。
        x = rgb.flatten(0, 2).float() / 255
        if x.shape[-2:] != (96, 96):
            x = F.interpolate(
                x, (96, 96), mode="bicubic", align_corners=False, antialias=True
            ).clamp(0, 1)
        x = ((x - self.mean) / self.std).to(self.mean.dtype)
        # timm 对每个选中层应用共享的预训练最终归一化层，
        # 拆分 41 个词元中的 5 个前缀和 36 个空间词元，返回 NCHW 图。
        # 此处若再次切掉前五项，会丢失空间信息。
        maps = self.model.forward_intermediates(
            x,
            indices=self.indices,
            return_prefix_tokens=False,
            norm=True,
            stop_early=True,
            output_fmt="NCHW",
            intermediates_only=True,
        )
        if len(maps) != len(self.layers) or any(
            not isinstance(f, Tensor) or f.shape != (x.shape[0], 384, 6, 6)
            for f in maps
        ):
            raise ValueError(
                "Expected one prefix-free [M,384,6,6] map per requested block"
            )
        # 默认拼接时，通道 [0:384] 来自第 9 层，[384:768] 来自第 12 层。
        # 取均值时，下游 384 → 64 投影的大小与所选层数无关。
        y = (
            torch.cat(maps, dim=1)
            if self.fusion == "concat"
            else torch.stack(maps).mean(0)
        )
        return y.unflatten(0, rgb.shape[:3])


class WanVAEEncoder(nn.Module):
    """使用冻结的 AutoencoderKLWan 分别编码 RGB 或相机系点图，帧间只共享权重。

    每个锚点作为长度为 1 的片段交给 Diffusers。取后验均值，按权重提供的逐通道
    均值和标准差归一化一次，无随机采样，也不跨调用复用因果缓存。
    """

    def __init__(self, config: EncoderConfig, vae: nn.Module | None = None) -> None:
        """采用传入的 vae 或从 config.wan_checkpoint 加载，校验通道、步幅和统计量，冻结权重并保存尺度。"""
        super().__init__()
        if vae is None:
            if (
                config.wan_checkpoint is None
                or not Path(config.wan_checkpoint).is_dir()
            ):
                raise ValueError(
                    "W2/W3 need a local Diffusers vae/ directory or wan_vae"
                )
            from diffusers import AutoencoderKLWan

            vae = AutoencoderKLWan.from_pretrained(
                str(config.wan_checkpoint), local_files_only=True, use_safetensors=True
            )
        cfg = vae.config
        if (cfg.z_dim, cfg.scale_factor_spatial, cfg.patch_size) != (48, 16, 2):
            raise ValueError(
                "Expected the Wan 2.2 TI2V VAE with 48 channels and stride 16"
            )
        self.vae = vae.requires_grad_(False).eval()
        self.xyz_scale_m = config.wan_xyz_scale_m
        mean = torch.as_tensor(cfg.latents_mean, dtype=torch.float32)
        std = torch.as_tensor(cfg.latents_std, dtype=torch.float32)
        if (
            mean.shape != (48,)
            or std.shape != (48,)
            or not mean.isfinite().all()
            or not std.isfinite().all()
            or (std <= 0).any()
        ):
            raise ValueError("Invalid per-channel Wan latent statistics")
        self.register_buffer("mean", mean.view(1, 48, 1, 1))
        self.register_buffer("std", std.view(1, 48, 1, 1))

    def train(self, mode: bool = True) -> WanVAEEncoder:
        """接收父模块传来的训练开关 mode，始终让内部 VAE 处于评估模式，返回包装器自身。"""
        super().train(mode)
        self.vae.eval()
        return self

    @torch.no_grad()
    def pointmap_clip_counts(self, maps: GeometryMaps) -> tuple[Tensor, Tensor]:
        """读取 maps 的相机系坐标与深度掩码，返回超出固定量程的点数和有效点总数。

        同一点的多个坐标越界只计一次。此诊断不更新尺度或累积跨回合统计。
        """
        outside = (maps.xyz_camera.abs() > self.xyz_scale_m).any(3, keepdim=True)
        return (outside & maps.depth_valid).sum(), maps.depth_valid.sum()

    def forward(
        self,
        frames: Tensor,
        *,
        modality: Literal["rgb", "pointmap"],
        frame_valid: Tensor,
        point_valid: Tensor | None = None,
    ) -> Tensor:
        """编码 frames [B,T,V,3,H,W]，按 frame_valid [B,T,V] 跳过空帧，恢复原批次顺序。

        modality 为 rgb 时输入 uint8。pointmap 模式输入浮点米制 XYZ，还需提供
        point_valid [B,T,V,1,H,W]。输出为 [B,T,V,48,H/16,W/16]，无支持的格子置零。
        """
        b, t, v, c, h, w = frames.shape
        if c != 3 or h % 16 or w % 16:
            raise ValueError("Wan needs three channels and H,W divisible by 16")
        _shape("Wan frame_valid", frame_valid, (b, t, v), mask=True)
        active = frame_valid.reshape(-1)
        x = frames.flatten(0, 2)
        pixels = None
        if modality == "rgb":
            if point_valid is not None or x.dtype != torch.uint8:
                raise ValueError("Wan RGB expects uint8 and only a frame mask")
            x = x.float() / 127.5 - 1
        elif modality == "pointmap":
            if point_valid is None or not x.is_floating_point():
                raise ValueError(
                    "Wan XYZ needs floating-point camera coordinates and a pixel mask"
                )
            _shape("Wan point_valid", point_valid, (b, t, v, 1, h, w), mask=True)
            pixels = point_valid.flatten(0, 2) & active[:, None, None, None]
            active = pixels.flatten(1).any(1)
            # 在第一次卷积前替换被屏蔽的 NaN。使用固定米制尺度，
            # 逐坐标截断，避免缩放比例随场景范围变化。
            x = (x.float().masked_fill(~pixels, 0) / self.xyz_scale_m).clamp(-1, 1)
        else:
            raise ValueError(f"Unknown Wan modality {modality}")

        # 仅将可用的单帧片段送入 VAE，跳过空片段。
        # 编码后按索引写回，恢复原批次、时间和视角顺序。
        out = x.new_zeros((b * t * v, 48, h // 16, w // 16))
        ids = active.nonzero(as_tuple=True)[0]
        if ids.numel():
            clips = x.index_select(0, ids).unsqueeze(2)  # [active,3,1,H,W]
            param = next(self.vae.parameters(), self.mean)
            mu = self.vae.encode(clips.to(param.dtype)).latent_dist.mean
            if mu.shape != (ids.numel(), 48, 1, h // 16, w // 16):
                raise ValueError(
                    "Wan returned unexpected time, channel or spatial dimensions"
                )
            z = (mu[:, :, 0].float() - self.mean) / self.std
            if pixels is not None:
                # 按 16×16 区域判断该格能否使用。
                # VAE 特征的实际感受野可能超出该区域。
                available = F.max_pool2d(pixels[ids].float(), 16) > 0
                z = z.masked_fill(~available, 0)
            out = out.index_copy(0, ids, z)
        return out.unflatten(0, (b, t, v))


def _expand_calibration(x: Tensor, n: int, btv: tuple[int, ...]) -> Tensor:
    """将静态或五维标定矩阵 x 按 btv=(B,T,V) 广播成浮点 [B,T,V,n,n]，n 为内参或外参的阶数。"""
    if (
        x.ndim not in (3, 5)
        or x.shape[-2:] != (n, n)
        or not x.is_floating_point()
        or x.shape[-3] != btv[2]
    ):
        raise ValueError(f"Calibration requires [V,{n},{n}] or [B,T,V,{n},{n}]")
    return x.expand(*btv, n, n).float()


class CameraProjector(nn.Module):
    """用 CameraHistory 的内外参和与 RGB 对齐的轴向深度，生成逐像素 GeometryMaps。"""

    def forward(self, cameras: CameraHistory) -> GeometryMaps:
        """接收 cameras，关闭自动混合精度后用 FP32 反投影，返回射线、三维点和掩码。"""
        # 即使外层使用自动混合精度，内参求解和刚体变换
        # 也在此处使用 float32 计算。
        with torch.autocast(device_type=cameras.rgb.device.type, enabled=False):
            return self._project(cameras)

    @staticmethod
    def _project(c: CameraHistory) -> GeometryMaps:
        """校验 c 中有效的针孔内参和刚体外参，解出 z=1 的相机向量并转换到指定参考系。

        单位化向量用于视线方向，原向量乘轴向深度得到点坐标。缺少深度时仍返回射线，
        仅对标定、帧和深度均有效且深度有限为正的像素保留三维点。
        """
        b, t, v, _, h, w = c.rgb.shape
        dims = (b, t, v)
        valid = c.frame_valid & c.calibration_valid  # [B,T,V]
        ok = valid[..., None, None]
        k = _expand_calibration(c.intrinsics, 3, dims)
        pose = _expand_calibration(c.reference_from_camera, 4, dims)
        # 填充矩阵可能奇异或包含 NaN，求解时临时换成单位矩阵。
        # 最终仍按有效位屏蔽这些位置，避免将占位矩阵当成实测位姿。
        eye = torch.eye(3, device=k.device)
        k = torch.where(ok, k, eye)
        pose = torch.where(ok, pose, torch.eye(4, device=k.device))
        r = pose[..., :3, :3]
        if (
            not k.isfinite().all()
            or not pose.isfinite().all()
            or not torch.allclose(
                k[..., 2, :], eye[2].expand_as(k[..., 2, :]), atol=1e-5
            )
            or not torch.allclose(
                pose[..., 3, :],
                pose.new_tensor([0, 0, 0, 1]).expand_as(pose[..., 3, :]),
                atol=1e-5,
            )
            or not torch.allclose(r.transpose(-1, -2) @ r, eye.expand_as(r), atol=1e-4)
            or (torch.linalg.det(r) <= 0).any()
        ):
            raise ValueError(
                "Expected finite pinhole K and a proper rigid reference_from_camera"
            )

        y, x = torch.meshgrid(
            torch.arange(h, device=k.device),
            torch.arange(w, device=k.device),
            indexing="ij",
        )
        uv1 = torch.stack((x, y, torch.ones_like(x))).float().reshape(3, h * w)
        # a 的第三分量为 1。只对视线方向归一化，计算三维点时
        # 直接乘轴向深度，否则偏离光轴的像素会得到错误距离。
        a = torch.linalg.solve(k, uv1)  # [B,T,V,3,H*W]，相机系 z=1 的方向向量
        ray = F.normalize(r @ a, dim=-2).masked_fill(~ok, 0)
        origin = pose[..., :3, 3:4].masked_fill(~ok, 0)  # [B,T,V,3,1]，单位为米
        if (c.depth_m is None) != (c.depth_valid is None):
            raise ValueError("depth_m and depth_valid must be supplied together")
        shape = (*dims, 1, h, w)
        if c.depth_m is None:
            depth = k.new_zeros(shape)
            pixels = torch.zeros(shape, dtype=torch.bool, device=k.device)
        else:
            _shape("depth_m", c.depth_m, shape)
            _shape("depth_valid", c.depth_valid, shape, mask=True)
            depth = c.depth_m.float()
            pixels = (
                c.depth_valid
                & valid[..., None, None, None]
                & depth.isfinite()
                & (depth > 0)
            )
        xyz_cam = a * depth.masked_fill(~pixels, 0).flatten(-2)
        # 平移后再次清零，防止无效点被映射到相机中心。
        xyz_ref = (r @ xyz_cam + origin).masked_fill(~pixels.flatten(-2), 0)
        return GeometryMaps(
            origin_ref=origin.unsqueeze(-1).expand(*dims, 3, h, w),
            ray_ref=ray.unflatten(-1, (h, w)),
            ray_valid=valid,
            xyz_ref=xyz_ref.unflatten(-1, (h, w)),
            xyz_camera=xyz_cam.unflatten(-1, (h, w)),
            depth_valid=pixels,
        )


class LocalVisualCNN(nn.Module):
    """从原始 RGB 的每个 4×4 像素块提取局部特征，与几何分支使用相同空间分组。"""

    def __init__(self) -> None:
        """无需外部参数。将 4×4 块重排为 48 通道，再用逐点卷积和邻域卷积提取 64 通道纹理。"""
        super().__init__()
        self.net = nn.Sequential(
            nn.PixelUnshuffle(4),  # [M,3,H,W] -> [M,48,H/4,W/4]
            nn.Conv2d(48, 64, 1),
            nn.SiLU(),
            nn.Conv2d(64, 64, 3, padding=1),
        )

    def forward(self, rgb: Tensor) -> Tensor:
        """将 rgb [B,T,V,3,H,W] 映射到 [-1,1] 并逐帧卷积，返回 [B,T,V,64,H/4,W/4]。"""
        x = rgb.flatten(0, 2).to(self.net[1].weight.dtype) / 127.5 - 1
        return self.net(x).unflatten(0, rgb.shape[:3])


class GeometryEncoder(nn.Module):
    """把 GeometryMaps 中的参考系几何编码到与局部 RGB 对齐的网格。"""

    def __init__(self) -> None:
        """无需外部参数。建立 1×1 卷积，将每格 16 个像素各 10 个几何量投影到 32 通道。"""
        super().__init__()
        self.project = nn.Conv2d(10 * 16, 32, 1)

    def forward(self, maps: GeometryMaps) -> Tensor:
        """拼接 maps 中的相机中心、单位射线、表面点和深度有效位，输出 [B,T,V,32,H/4,W/4]。

        射线无效时整格清零，只有深度缺失时仍保留相机中心与射线信息。
        """
        # 每像素共 10 维，由中心 3、射线 3、表面点 3 和深度有效位 1 组成。
        # 缺少深度时仍可使用由标定得到的中心与射线。
        x = torch.cat(
            (maps.origin_ref, maps.ray_ref, maps.xyz_ref, maps.depth_valid.float()),
            dim=3,
        )
        x = F.pixel_unshuffle(x.flatten(0, 2), 4).to(self.project.weight.dtype)
        out = self.project(x).unflatten(0, maps.ray_valid.shape)
        return out.masked_fill(
            ~maps.ray_valid[..., None, None, None], 0
        )  # [B,T,V,32,H/4,W/4]


class VisualFusion(nn.Module):
    """将同一帧同一视角的多路特征对齐到局部网格，逐格融合为 192 维向量。"""

    def __init__(self, semantic_channels: int) -> None:
        """由 semantic_channels 确定 DINO 输入宽度，创建语义、Wan、可用性投影及残差混合网络。"""
        super().__init__()
        self.semantic = nn.Conv2d(semantic_channels, 64, 1)
        self.rgb = nn.Conv2d(48, 16, 1)
        self.xyz = nn.Conv2d(48, 16, 1)
        # 单独编码各路可用性，区分缺失数据与实测零值。
        # W0 至 W3 的混合输入宽度均为 192。
        self.availability = nn.Linear(4, D, bias=False)
        self.mix = nn.Sequential(
            nn.LayerNorm(D), nn.Linear(D, 256), nn.SiLU(), nn.Linear(256, D)
        )

    def forward(
        self,
        *,
        semantic: Tensor,
        local: Tensor,
        geometry: Tensor,
        wan_rgb: Tensor | None,
        wan_xyz: Tensor | None,
        frame_valid: Tensor,
        ray_valid: Tensor,
        depth_valid: Tensor,
    ) -> Tensor:
        """融合 semantic、local、geometry 和可选的 wan_rgb、wan_xyz，返回 [B,T,V,192,H/4,W/4]。

        frame_valid、ray_valid 标记可用帧和标定射线，depth_valid 提供像素覆盖率。
        点图按覆盖率加权插值，缺少观测的分支用零特征和单独的可用性标记表示。
        """
        local = local.flatten(0, 2)
        m, _, h, w = local.shape

        def align(x: Tensor) -> Tensor:
            """将展平批次的特征或权重图 x [M,C,h₀,w₀] 双线性插值到局部网格 (h,w)。"""
            return F.interpolate(x, (h, w), mode="bilinear", align_corners=False)

        # 按像素中心对齐步幅为 16 和 4 的两种网格。
        sem = align(
            self.semantic(semantic.flatten(0, 2).to(self.semantic.weight.dtype))
        )
        frame = frame_valid.reshape(m, 1, 1, 1)
        ray = ray_valid.reshape(m, 1, 1, 1)
        coverage = F.avg_pool2d(depth_valid.flatten(0, 2).float(), 4)  # [M,1,h,w]
        rgb = xyz = local.new_zeros((m, 16, h, w))
        if wan_rgb is not None:
            rgb = align(self.rgb(wan_rgb.flatten(0, 2).to(self.rgb.weight.dtype)))
            rgb = rgb.masked_fill(~frame, 0)
        if wan_xyz is not None:
            # 投影后再屏蔽空的 16×16 区域，消除卷积偏置。
            # 用覆盖率归一化插值结果，避免无效区域的零值稀释邻近特征。
            coarse = F.avg_pool2d(coverage, 4)
            projected = self.xyz(wan_xyz.flatten(0, 2).to(self.xyz.weight.dtype))
            weighted = projected.masked_fill(coarse == 0, 0) * coarse
            xyz = (align(weighted) / align(coarse).clamp_min(1e-6)).to(local.dtype)
            xyz = xyz.masked_fill(coverage == 0, 0)  # 当前 4×4 区域没有有效点。

        flags = torch.cat(
            (
                ray.expand_as(coverage),
                coverage,
                frame.expand_as(coverage)
                if wan_rgb is not None
                else torch.zeros_like(coverage),
                coverage if wan_xyz is not None else torch.zeros_like(coverage),
            ),
            dim=1,
        )
        # 混合前的通道依次为 DINO 0:64、局部 RGB 64:128、几何 128:160、
        # Wan RGB 160:176、Wan XYZ 176:192。
        x = torch.cat((sem, local, geometry.flatten(0, 2), rgb, xyz), dim=1).movedim(
            1, -1
        )
        x = x + self.availability(
            flags.movedim(1, -1).to(self.availability.weight.dtype)
        )
        x = (x + self.mix(x)).movedim(-1, 1)
        return x.masked_fill(~frame, 0).unflatten(0, frame_valid.shape)


class FieldNormalizer(nn.Module):
    """对同一接口的一组连续字段逐维做仿射变换，默认保留原单位。

    由外部用训练折统计量调用 set_stats。中心与尺度随检查点保存，前向过程不估计批次统计量。
    """

    def __init__(self, width: int) -> None:
        """按字段数 width 注册初始全零中心和全一尺度两个缓冲区。"""
        super().__init__()
        self.register_buffer("center", torch.zeros(width))
        self.register_buffer("scale", torch.ones(width))

    @torch.no_grad()
    def set_stats(self, center: Tensor, scale: Tensor) -> None:
        """校验长度为 width 的浮点向量 center、scale 有限且尺度为正，将两者复制到已有缓冲区。"""
        _shape("center", center, self.center.shape)
        _shape("scale", scale, self.scale.shape)
        if (
            not center.isfinite().all()
            or not scale.isfinite().all()
            or (scale <= 0).any()
        ):
            raise ValueError(
                "Provide finite training centers and strictly positive scales"
            )
        self.center.copy_(center)
        self.scale.copy_(scale)

    def forward(self, x: Tensor, valid: Tensor) -> Tensor:
        """用同形掩码 valid 将 x 的缺失字段替换为中心，拒绝非有限实测值，返回同形标准化张量。"""
        # 先用中心填补缺失值，再做除法。NaN 乘零仍为 NaN。
        x = torch.where(valid, x.to(self.center.dtype), self.center)
        if not x.isfinite().all():
            raise ValueError("A measured robot field contains NaN or infinity")
        return (x - self.center) / self.scale

    def inverse(self, x: Tensor) -> Tensor:
        """将标准化连续量 x 乘以已保存的尺度并加回中心，返回控制器原单位下的数值。"""
        return x * self.scale + self.center


class ProprioEncoder(nn.Module):
    """按机器人接口把状态序列和字段有效性从 [B,S,Dr] 编码为 [B,S,D]。"""

    def __init__(self) -> None:
        """无需外部参数。根据 ROBOT_DIMS 为各接口建立归一化器、状态网络和可选的缺测力投影。"""
        super().__init__()
        self.normalizers = nn.ModuleDict()
        self.adapters = nn.ModuleDict()
        self.missing_effort = nn.ModuleDict()
        for name, (width, optional, _) in ROBOT_DIMS.items():
            self.normalizers[name] = FieldNormalizer(width)
            self.adapters[name] = nn.Sequential(
                nn.Linear(width, 128), nn.SiLU(), nn.Linear(128, D)
            )
            if optional:
                self.missing_effort[name] = nn.Linear(optional, D, bias=False)

    def forward(
        self, interface: RobotInterface, state: Tensor, valid: Tensor
    ) -> Tensor:
        """按 interface 选择适配器，用已结合行掩码的 valid 标准化 state 并映射到 D 维。

        L3 额外编码各力字段的缺失标记，使实测零值可与缺失区分。整行屏蔽由打包器执行。
        """
        # valid 已包含整行有效性。缺测的力额外使用可学习的标记，
        # 实测为零的力仍按普通数值处理。
        x = self.normalizers[interface](state, valid)
        p = self.adapters[interface](x)
        optional = ROBOT_DIMS[interface][1]
        if optional:
            missing = ~valid[..., -optional:]
            p = p + self.missing_effort[interface](missing.to(x.dtype))
        return p


class ActionEncoder(nn.Module):
    """把各接口已经执行的命令 [B,S-1,Du] 编码为历史命令行，不接收未来候选动作。"""

    def __init__(self) -> None:
        """无需外部参数。为各接口的连续量建立归一化与线性投影，另为 D293 夹爪开合建立嵌入表。"""
        super().__init__()
        self.normalizers = nn.ModuleDict()
        self.adapters = nn.ModuleDict()
        for name, (_, _, du) in ROBOT_DIMS.items():
            continuous = du - 1 if name == "D293_OSC" else du
            self.normalizers[name] = FieldNormalizer(continuous)
            self.adapters[name] = nn.Linear(continuous, D)
        self.gripper = nn.Embedding(2, D)  # 索引 0 表示打开 (-1)，1 表示闭合 (+1)

    def forward(
        self, interface: RobotInterface, actions: Tensor, valid: Tensor
    ) -> Tensor:
        """按 interface 和字段掩码 valid 编码 actions，返回 [B,S-1,D]。

        D293 的前六维为连续量，末维 -1 表示开、+1 表示合。L3 四维均为米制增量，正宽度增量表示开。
        """
        if interface == "D293_OSC":
            grip = actions[..., 6]
            if (valid[..., 6] & (grip.abs() != 1)).any():
                raise ValueError("D293 gripper must be -1 (open) or +1 (close)")
            move = self.normalizers[interface](actions[..., :6], valid[..., :6])
            return self.adapters[interface](move) + self.gripper((grip > 0).long())
        # L3 的 [dx,dy,dz,d_full_width] 均为米制增量，正的宽度增量表示打开。
        return self.adapters[interface](self.normalizers[interface](actions, valid))


class TokenPacker(nn.Module):
    """将当前视觉、历史视觉、状态和已执行命令依次打包，所有逐行元数据遵守同一顺序。"""

    def __init__(self, history_grid: int) -> None:
        """记录旧帧每个视角池化后的正方形网格边长 history_grid，当前帧保留局部分辨率。"""
        super().__init__()
        self.history_grid = history_grid

    @staticmethod
    def _visual_rows(
        features: Tensor, times: Tensor, valid: Tensor
    ) -> ObservationTokens:
        """把 features [B,L,V,D,h,w] 按时间、视角、行、列展开，将 times 和 valid 广播到每格。

        返回视觉序列，附视角编号与归一化格心 (x,y)。L 为当前段的 1 或历史段的 T-1。
        """
        b, length, v, _, h, w = features.shape
        device = features.device
        shape = (b, length, v, h, w)
        values = features.permute(0, 1, 2, 4, 5, 3).reshape(b, -1, D)
        rows = valid[..., None, None].expand(shape).reshape(b, -1)
        time = times[..., None, None].expand(shape).reshape(b, -1)
        view = (
            torch.arange(v, device=device)
            .view(1, 1, v, 1, 1)
            .expand(shape)
            .reshape(b, -1)
        )
        # 格心采用与 align_corners=False 一致的半像素约定。
        y, x = torch.meshgrid(
            2 * (torch.arange(h, device=device, dtype=torch.float32) + 0.5) / h - 1,
            2 * (torch.arange(w, device=device, dtype=torch.float32) + 0.5) / w - 1,
            indexing="ij",
        )
        xy = torch.stack((x, y), dim=-1).expand(*shape, 2).reshape(b, -1, 2)
        return ObservationTokens(
            values,
            rows,
            time,
            torch.zeros_like(time),
            torch.full_like(view, TokenKind.VISUAL),
            view,
            xy,
        )

    @staticmethod
    def _robot_rows(
        features: Tensor,
        valid: Tensor,
        times: Tensor,
        duration: Tensor,
        kind: TokenKind,
    ) -> ObservationTokens:
        """将机器人特征 features、行掩码 valid、时间 times、时长 duration 和类型 kind 包成序列。

        状态和命令均无图像位置，视角编号统一为 -1，网格坐标填零。
        """
        # 机器人行没有视角编号或图像平面位置。
        ids = torch.full(valid.shape, -1, dtype=torch.long, device=valid.device)
        xy = times.new_zeros((*times.shape, 2))
        return ObservationTokens(
            features, valid, times, duration, torch.full_like(ids, kind), ids, xy
        )

    def forward(
        self,
        visual: Tensor,
        proprio: Tensor,
        actions: Tensor,
        *,
        frame_time_s: Tensor,
        frame_valid: Tensor,
        state_time_s: Tensor,
        state_rows: Tensor,
        action_rows: Tensor,
    ) -> ObservationTokens:
        """将三个分支的特征和元数据对齐，打包为 ObservationTokens。

        visual [B,T,V,D,h,w] 的采集时间 frame_time_s、有效位 frame_valid 均为 [B,T,V]。
        proprio [B,S,D] 的边界时间 state_time_s、行掩码 state_rows 均为 [B,S]。
        actions [B,S-1,D] 的行掩码为 action_rows [B,S-1]，起止时间取自相邻状态边界。

        当前网格为 h×w，旧帧分别池化为 g×g，命令记在结束边界并附实际时长。
        返回 N = V*h*w + (T-1)*V*g*g + S + (S-1) 行，屏蔽行的特征和时间清零。
        """
        b, t, v, _, _, _ = visual.shape
        tf, ts = frame_time_s.float(), state_time_s.float()
        parts = [self._visual_rows(visual[:, -1:], tf[:, -1:], frame_valid[:, -1:])]
        if t > 1:
            # RGB 有效性按帧给出，每张池化网格整张有效或整张屏蔽。
            # 只对空间维池化，时间和视角保持独立。
            g = self.history_grid
            old = F.adaptive_avg_pool2d(visual[:, :-1].flatten(0, 2), (g, g)).reshape(
                b, t - 1, v, D, g, g
            )
            parts.append(self._visual_rows(old, tf[:, :-1], frame_valid[:, :-1]))
        parts.append(
            self._robot_rows(
                proprio, state_rows, ts, torch.zeros_like(ts), TokenKind.STATE
            )
        )
        # 命令 j 记在结束边界 j+1。S=1 时命令段长度为零。
        parts.append(
            self._robot_rows(
                actions, action_rows, ts[:, 1:], ts.diff(dim=1), TokenKind.ACTION
            )
        )

        def cat(field: str) -> Tensor:
            """从当前、历史、状态和命令各段取出名为 field 的属性，沿序列维拼接。"""
            return torch.cat([getattr(p, field) for p in parts], dim=1)

        valid = cat("valid")
        return ObservationTokens(
            values=cat("values").masked_fill(~valid[..., None], 0),
            valid=valid,
            time_s=cat("time_s").masked_fill(~valid, 0),
            duration_s=cat("duration_s").masked_fill(~valid, 0),
            kind=cat("kind"),
            view_id=cat("view_id"),
            grid_xy=cat("grid_xy"),
        )


class SpacetimeEncoding(nn.Module):
    """给 ObservationTokens 的特征添加时间、类型和视觉位置编码，保留显式时间及掩码供路由使用。"""

    def __init__(self, max_views: int) -> None:
        """根据 max_views 分配视角嵌入表，建立时间频率、行类型和二维网格位置的编码层。"""
        super().__init__()
        self.register_buffer("hz", torch.tensor([0.5, 1.0, 2.0, 4.0, 8.0]))
        self.time = nn.Linear(12, D)  # 相对秒数、5 组正弦余弦、命令时长
        self.kind = nn.Embedding(len(TokenKind), D)
        self.view = nn.Embedding(max_views, D)
        self.grid = nn.Linear(2, D, bias=False)

    def forward(self, tokens: ObservationTokens) -> ObservationTokens:
        """读取 tokens 的秒数、时长和类型，叠加多频时间编码，仅给视觉行增加视角和格心信息。

        返回仅替换 values 的新 ObservationTokens，保持不可读行全零。
        """
        t = tokens.time_s[..., None]  # [B,N,1]，相对时间，单位为秒
        phase = 2 * math.pi * t * self.hz  # [B,N,5]
        clock = torch.cat(
            (t, phase.sin(), phase.cos(), tokens.duration_s[..., None]), -1
        )
        dtype = self.time.weight.dtype
        values = tokens.values + self.time(clock.to(dtype)) + self.kind(tokens.kind)
        # 用安全索引替代非视觉行的 -1，再屏蔽整个空间编码，
        # 避免把相机 0 的嵌入加到机器人行上。
        spatial = self.view(tokens.view_id.clamp_min(0)) + self.grid(
            tokens.grid_xy.to(dtype)
        )
        values = values + spatial.masked_fill(
            (tokens.kind != TokenKind.VISUAL)[..., None], 0
        )
        return replace(tokens, values=values.masked_fill(~tokens.valid[..., None], 0))
