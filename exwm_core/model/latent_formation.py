"""EX-WM V9 的结构化隐表征生成、因果观测滤波和物理编译。入口是 LatentFormation.forward。

同一组 ObservationWindow 产生两路输入。encoder.Encoder 生成 EncoderOutput，
本文件的 window_evidence 保留窗口布局、原单位机器人记录和可选逐格几何。
当前回合与各支持回合逐一配对，各用自己的时间零点，前向计算不读标签或候选命令。

数据流
    TokenRouter 将当前网格移回时间序列末尾，分出状态与已执行命令。
    EpisodeFilter 用 HistoryPrior 推进到每个锚点，SlotCorrector 结合图像更新槽位，
    得到逐帧后验和零秒决策状态。各回合共享参数，每次重置滤波状态。
    ActionEffectEncoder 提取物体与交互响应，ContextResampler 从支持回合检索证据。
    QueryPooler 读取当前画面，ContentMixer 混合各组内容，StructuredProjector
    写入受保护的物理字段。返回值 FormationOutput.latent 是各候选共享的 StructuredLatent [B,32,96]。

下游可单独调用 PhysicsCompiler 得到初始动态状态与固定条件。运动学由
latent_physics.py 提供，latent_probes.py 可比较编译前后的可读信息。
窗口、后验快照和导出的切片按只读使用。分支需修改时先克隆，保留训练计算图。

维度与单位
    B 为独立决策样本数，M 为支持回合数，T 为图像锚点数，V 为视角数，S 为状态边界数。
    N 为编码行数，P 为单个锚点所有视角的格数，历史与当前可不同。Dr、Du 见 encoder.ROBOT_DIMS。
    K=16 个实体，J=19 个刚体（含手掌与两指），C=20 个竞争槽（含背景）。
    D=192 为隐藏宽度，输出宽度为 96，刚体自由内容占 78 维。
    布尔有效位为真表示可读。时间单位为秒，ref 对应 EncoderOutput.reference_frame，位姿作用于列向量。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Literal

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from . import latent_physics as physics
from .encoder import (
    CameraProjector,
    D,
    EncoderConfig,
    EncoderOutput,
    GeometryMaps,
    ObservationTokens,
    ObservationWindow,
    ReferenceFrame,
    RobotHistory,
    RobotInterface,
    TokenKind,
)

# 检查点布局 v1。切片边界属于存储格式，改动后需同步考虑已有权重的兼容性。
ENCODER_WIDTH = D  # 隐藏宽度沿用 encoder.py 中的 D，保持两端一致。
VISUAL = slice(0, 8)
ENTITY = slice(8, 24)
CONTROLLER = 24
PARTS = slice(25, 28)  # 依次为手掌、左指、右指
CONTEXT = slice(28, 32)
LATENT_WIDTH = 96
BODY_WIDTH = 18
CONTROL_WIDTH = 38


@dataclass(frozen=True)
class LatentFormationConfig:
    """配置几何输入、运动先验、校正次数、内容混合、支持回合和证据筛选参数。

    G0 使用编码器已融合的几何，G1 额外读取逐格米制证据。实际网格大小来自编码器及窗口布局。
    """

    geometry_mode: Literal["G0", "G1"] = "G0"  # G0 使用融合特征，G1 另加逐格米制几何。
    prior_mode: Literal["static", "constant_velocity", "damped"] = "damped"  # 静止、匀速或阻尼
    correction_steps: int = 2  # 同一锚点内共享权重，多轮校正只推进一次时间。
    binding_width: int = 64  # 视觉槽位绑定与支持检索的查询、键宽度
    effect_width: int = 128  # 每个实体的命令与响应摘要宽度
    mixer_mode: Literal["full", "restricted"] = "full"  # 各层的行间读取权限
    mixer_layers: int = 2  # 内容混合的 Transformer 层数
    mixer_heads: int = 6  # 默认每头 D / heads = 32 维
    mixer_ff_width: int = 384  # 每层前馈网络的中间宽度
    hand_queries: int = 0  # 八个视觉查询中，使用手部位姿调节前 0 至 3 个。
    refine_com: bool = True  # 支持信息只可修正环境刚体物理字段中的局部质心偏移。
    current_effects: bool = True  # M=0 时也可使用当前回合的交互摘要。
    support_mode: Literal["full", "none", "commands", "appearance"] = "full"  # 完整、关闭、仅命令、仅外观
    geometry_bias: bool = True  # 仅 G1 使用，关闭后仍保留点特征。
    fresh_threshold: float = 0.05  # 筛选关联质量，与存在概率分开处理。
    clock_tolerance_s: float = 1e-6  # 只用于同一锚点内的多相机同步检查。

    # Fixed training/calibration prior in world metres, never a per-root target.
    # None preserves the zero prior of v1 checkpoints. Save this with the run config.
    d293_workspace_world_m: tuple[float, float, float] | None = None

    def __post_init__(self) -> None:
        """校验实例的模式、正整数尺寸、注意力头数与 D 的整除关系、手部查询数、证据阈值和同步容差。"""
        xyz = self.d293_workspace_world_m
        if xyz is not None and (
            not isinstance(xyz, tuple)
            or len(xyz) != 3
            or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in xyz)
        ):
            raise ValueError("Expected three finite D293 workspace coordinates in world metres")
        if self.geometry_mode not in ("G0", "G1") or self.mixer_mode not in (
            "full",
            "restricted",
        ):
            raise ValueError("Unknown geometry or mixer mode")
        if self.prior_mode not in (
            "static",
            "constant_velocity",
            "damped",
        ) or self.support_mode not in ("full", "none", "commands", "appearance"):
            raise ValueError("Unknown prior or support mode")
        dims = (
            self.correction_steps,
            self.binding_width,
            self.effect_width,
            self.mixer_layers,
            self.mixer_heads,
            self.mixer_ff_width,
        )
        if any(type(n) is not int or n < 1 for n in dims) or D % self.mixer_heads:
            raise ValueError(
                "Positive sizes and a head count dividing 192 are required"
            )
        if (
            self.hand_queries not in (0, 1, 2, 3)
            or not 0 <= self.fresh_threshold <= 1
            or not 0 <= self.clock_tolerance_s < 0.01
        ):
            raise ValueError(
                "Invalid hand query count, evidence threshold or clock tolerance"
            )


# ---- 编码器接口。路由接收编码行和同源证据，不接收原始图像或候选命令。----


@dataclass(frozen=True)
class WindowLayout:
    """记录锚点、视角、当前与历史网格、状态边界数及采集时钟和掩码，用于反解 TokenPacker 的行序。

    布局保留所有填充行，不能根据有效行数推断网格大小。
    """

    num_anchors: int  # T，末锚点保留完整的局部网格
    num_views: int  # V，批内视角顺序固定
    current_grid_hw: tuple[int, int]  # (H // 4, W // 4)，对应局部 CNN 网格
    history_grid_hw: tuple[int, int]  # (g, g)，g = EncoderConfig.history_grid
    num_state_boundaries: int  # S，与图像锚点数 T 可以不同
    anchor_time_s: Tensor  # [B,T,V]，实际采集时间，忽略无效位置
    anchor_valid: Tensor  # bool [B,T,V]，RGB 可用性独立于深度

    @classmethod
    def from_window(
        cls, window: ObservationWindow, config: EncoderConfig
    ) -> WindowLayout:
        """读取编码时的 window 尺寸与时钟，结合 config.history_grid 还原两种网格布局，不保存 RGB 像素。"""
        camera = window.cameras
        _, t, v, _, h, w = camera.rgb.shape
        g = config.history_grid
        return cls(
            num_anchors=t,
            num_views=v,
            current_grid_hw=(h // 4, w // 4),
            history_grid_hw=(g, g),
            num_state_boundaries=window.robot.time_s.shape[1],
            anchor_time_s=camera.time_s,
            anchor_valid=camera.frame_valid,
        )


@dataclass(frozen=True)
class GeometryEvidence:
    """保存 G1 模式下一个锚点的相机中心、射线、实测表面点、掩码、覆盖率和深度离散程度。

    所有字段与视觉行按视角、行、列对齐。表面点提供定位线索，不能直接作为物体质心。
    """

    origin_ref: Tensor  # FP32 [B,P,3]，参考系中的相机中心，单位为米
    ray_ref: Tensor  # FP32 [B,P,3]，通过所选像素或中心像素的单位射线
    ray_valid: Tensor  # bool [B,P]，RGB 与标定同时有效
    surface_ref: Tensor  # FP32 [B,P,3]，实测表面点，与物体质心有别
    point_valid: Tensor  # bool [B,P]，三维点可用时射线也必须有效
    coverage: Tensor  # FP32 [B,P]，每格有效深度像素占比
    spread_m: Tensor  # FP32 [B,P]，格内轴向深度绝对偏差的中位数，单位为米


@dataclass(frozen=True)
class WindowEvidence:
    """为一段编码序列配套保存布局 layout、原始机器人历史 physical 和可选逐锚点几何 geometry。

    批次与回合顺序必须和 EncoderOutput 一致。状态 [B,S,Dr]、命令 [B,S-1,Du] 和
    边界时钟 [B,S] 保留归一化前的数值，使用时同时检查行掩码与逐字段有效位。
    """

    layout: WindowLayout
    physical: RobotHistory
    geometry: tuple[GeometryEvidence, ...] | None = None  # G0 为空，G1 按时间从旧到新排列

    @classmethod
    def from_window(
        cls,
        window: ObservationWindow,
        config: EncoderConfig,
        *,
        geometry: tuple[GeometryEvidence, ...] | None = None,
    ) -> WindowEvidence:
        """从 window 与编码器实际使用的 config 构建布局，配上机器人记录和可选的预计算 geometry。"""
        return cls(WindowLayout.from_window(window, config), window.robot, geometry)


@dataclass(frozen=True)
class VisualAnchor:
    """组合一个图像时刻所有视角的 tokens、逐样本校正时间 update_time_s 和可选 geometry。

    屏蔽视角仍占据原有格子。G0 不携带单独几何表，特征中仍包含编码器融合的几何信息。
    """

    tokens: ObservationTokens  # 特征 [B,P,D]，掩码、时间、视角 [B,P]，格心 [B,P,2]
    update_time_s: Tensor  # FP32 [B]，滤波更新时刻，忽略填充时间
    geometry: GeometryEvidence | None  # G0 的编码特征中已融合几何信息


@dataclass(frozen=True)
class RoutedEpisode:
    """汇集按时间排序的视觉锚点、状态行、命令行及原生记录，timeline 可缓存该回合的机器人前缀。"""

    anchors: tuple[VisualAnchor, ...]  # 共 T 个，按时间递增排列，完整网格在最后
    states: ObservationTokens  # 特征 [B,S,D]，有效位与边界时刻 [B,S]
    commands: ObservationTokens  # [B,S-1,D]，另含结束时刻与时长 [B,S-1]
    physical: RobotHistory  # 沿用原始实测字段、单位、时钟、接口和参考系
    timeline: RobotTimeline | None = None  # 本次调用的因果前缀缓存


@dataclass(frozen=True)
class RobotTimeline:
    """按 S 个边界保存截至各时刻的机器人记忆、控制器值与有效位、部件状态和锁定掩码。

    每行只依赖对应时刻及之前的记录，图像和机器人采样数量不同时可按时间查取。
    """

    hidden: Tensor  # [B,S,D]，处理完相应边界事件后的递归记忆
    values: Tensor  # [B,S,38]，原生坐标，含刚结束的命令
    valid: Tensor  # bool [B,S,38]，填充与估计值均不标为实测
    parts: Tensor  # [B,S,3,18]，仅在锁定位置使用实测或正向运动学结果
    locks: Tensor  # bool [B,S,3,18]，逐字段标记不可被视觉更新覆盖的值


# ---- 内部滤波与交互记录。下游通过 Z 读取压缩后的信息。----


@dataclass(frozen=True)
class BodyState:
    """保存一组刚体的隐藏内容、18 维物理量、累计观测支持度和可选的逐字段锁，实体 16 个或部件 3 个。

    旋转连续存放局部系到参考系矩阵的前两列，角速度用参考系表示。局部质心偏移是估计值，
    可在历史滤波中修正，后续推演时固定。累计支持度不代表存在概率。
    """

    hidden: Tensor  # [B,L,D]，身份、外观和交互信息
    physical: Tensor  # FP32 [B,L,18]，原点 3、旋转 6、线速度 3、角速度 3、局部质心偏移 3
    evidence: Tensor  # FP32 [B,L,1]，累计观测支持度，与存在性分开
    locked: Tensor | None = None  # bool [B,L,18]，仅保护已知机器人字段


@dataclass(frozen=True)
class ControllerState:
    """保存压缩前的控制器记忆、38 个原生坐标及逐维有效位。缺测位置的填充值不能当作实测零。"""

    hidden: Tensor  # [B,1,D]，截至当前的机器人状态和命令记忆
    values: Tensor  # FP32 [B,38]，q 9、dq 9、锁存目标 4、上次力 9、末命令 7
    valid: Tensor  # bool [B,38]，逐坐标有效位


@dataclass(frozen=True)
class EpisodeState:
    """将同一时刻的环境实体、手掌与两指、控制器及背景槽组成一次滤波快照。背景只参与视觉竞争。"""

    time_s: Tensor  # FP32 [B]，最近一次状态更新时间，单调不减
    entities: BodyState  # L=16，槽位身份只在本回合内有效
    parts: BodyState  # L=3，校正后写回手掌、左指和右指
    controller: ControllerState
    background: Tensor  # [B,1,D]，吸收背景格，不作为刚体导出


@dataclass(frozen=True)
class Correction:
    """汇集单个锚点的校正后状态、每格在 20 个槽上的分配权重、实体更新门和本次新增的关联质量。"""

    state: EpisodeState  # 完整后验，包含已更新的机器人部件
    assignment: Tensor  # FP32 [B,20,P]，每个有效格在槽轴上归一化，无效格全零
    gate: Tensor  # FP32 [B,16,1]，各实体最终的视觉更新门
    fresh: Tensor  # FP32 [B,16]，每个锚点只计一次的新关联质量


@dataclass(frozen=True)
class EpisodeTrace:
    """保存单回合的输入记录、各图像时刻的后验、零秒决策状态和用于计算交互效果的逐帧证据。

    仅保留最后一个锚点的完整分配图。即使末帧缺失，final 也会推进到决策边界。
    """

    episode: RoutedEpisode  # 包括原生实发命令、起止时间和时长
    posterior: tuple[EpisodeState, ...]  # 各锚点更新时间的 T 个快照
    final: EpisodeState  # 即使末帧缺失，也推进到零秒
    current_assignment: Tensor  # FP32 [B,20,P_last]，只保留末锚点的分配
    observation_gate: Tensor  # FP32 [B,T,16,1]，顺序与 posterior 一致
    fresh: Tensor  # [B,T,16]，各端点的新增证据，只推进未校正时为零


@dataclass(frozen=True)
class EffectSummary:
    """将 16 个对象描述 key 与各自的响应 effect、有效位和质量分数绑定。响应默认 128 维。

    质量表示观测可信程度，响应可以为零。对象键来自本回合的可观测信息。
    """

    key: Tensor  # [B,16,D]，从观测提取的对象描述，无仿真器 ID
    effect: Tensor  # [B,16,E]，压缩的历史命令与响应
    valid: Tensor  # bool [B,16]，完整模式下要求关联可靠且区间可用
    quality: Tensor  # FP32 [B,16]，证据质量，与响应幅度分开


@dataclass(frozen=True)
class ContextReadout:
    """保存加入交互信息的实体内容、四行全局上下文、逐实体检索结果、匹配权重及支持回合有效位。"""

    entity_content: (
        Tensor  # [B,16,D]，当前实体内容加上对应物体的交互证据
    )
    context: Tensor  # [B,4,D]，供所有候选共享的交互条件
    retrieved: Tensor  # [B,16,D]，仅含检索到的支持信息，空匹配时为零
    support_attention: Tensor  # FP32 [B,16,M*16+1]，末列为空匹配
    support_valid: Tensor  # bool [B,M,16]，与支持回合及槽位顺序一致


# ---- 公开输出。下游只读取 StructuredLatent。----


@dataclass(frozen=True)
class BodyRows:
    """将 [B,L,96] 的实体或机器人部件行解释为 18 维物理量和 78 维自由内容。属性均返回原张量的切片。"""

    values: Tensor  # [B,L,96]，切片定义见下方属性

    @property
    def origin_ref(self) -> Tensor:
        """从当前刚体行取出参考系中的刚体坐标原点 [B,L,3]，单位为米。"""
        return self.values[..., 0:3]  # [B,L,3]，刚体原点，单位为米

    @property
    def rotation_6d(self) -> Tensor:
        """从当前刚体行取出局部系到参考系旋转矩阵的前两列 [B,L,6]，可用 physics.rotation 还原。"""
        return self.values[..., 3:9]  # [B,L,6]，旋转矩阵的前两列

    @property
    def velocity_ref(self) -> Tensor:
        """读取刚体原点在参考系中的线速度 [B,L,3]，单位为米每秒。"""
        return self.values[..., 9:12]  # [B,L,3]，原点速度，m/s

    @property
    def omega_ref(self) -> Tensor:
        """读取参考系中的角速度 [B,L,3]，单位为弧度每秒。"""
        return self.values[..., 12:15]  # [B,L,3]，空间角速度，rad/s

    @property
    def com_offset_local(self) -> Tensor:
        """读取从刚体原点指向质心的局部坐标偏移 [B,L,3]，单位为米。"""
        return self.values[..., 15:18]  # [B,L,3]，质心相对原点的局部偏移，单位为米

    @property
    def content(self) -> Tensor:
        """跳过当前行前 18 个物理字段，返回学习得到的内容 [B,L,78]。"""
        return self.values[..., BODY_WIDTH:]  # [B,L,78]，内容投影的实际输出


@dataclass(frozen=True)
class StructuredLatent:
    """供下游共享的结构化表征。输入为 FP32 的 values [B,32,96]、参考系和机器人接口标签。

    每个样本的张量占 12 KiB。按固定行序保存视觉、实体、控制器、机器人部件和上下文。
    """

    values: Tensor  # FP32 [B,32,96]，8 行视觉、16 行实体、4 行机器人、4 行上下文
    reference_frame: ReferenceFrame
    interface: RobotInterface

    @property
    def visual(self) -> Tensor:
        """读取当前画面的八行外观摘要 [B,8,96]。"""
        return self.values[:, VISUAL]  # [B,8,96]，当前局部外观摘要

    @property
    def entities(self) -> BodyRows:
        """将第 8 至 23 号行包装为 16 个无序环境实体的 BodyRows，槽号不代表语义类别。"""
        return BodyRows(self.values[:, ENTITY])  # [B,16,96]，无序实体槽

    @property
    def controller(self) -> Tensor:
        """读取第 24 号控制器行 [B,96]，依次为 38 个原生值、38 个有效位和 20 维自由内容。"""
        # 原生值 [0:38]、对应的 0/1 有效位 [38:76]、学习到的内容 [76:96]。
        return self.values[:, CONTROLLER]  # [B,96] R0

    @property
    def parts(self) -> BodyRows:
        """将第 25 至 27 号行包装为 BodyRows，顺序为手掌、左指、右指。"""
        return BodyRows(self.values[:, PARTS])  # [B,3,96] R1..R3

    @property
    def context(self) -> Tensor:
        """读取最后四行交互上下文 [B,4,96]，同一决策根的各推演分支共享这些条件。"""
        return self.values[:, CONTEXT]  # [B,4,96]，同一决策根的推演期间固定


@dataclass(frozen=True)
class LatentTrainingAux:
    """保存投影前特征、末帧分配、实体历史、更新门、支持注意力及证据质量，仅供训练正则项和诊断使用。

    这些中间量不能作为解码器或策略的额外输入。
    """

    pre_projection: Tensor  # [B,32,D]，内容投影实际使用的输入
    current_assignment: Tensor  # FP32 [B,20,P_last]，背景槽索引为 19
    entity_history: Tensor  # [B,T,16,D]，混合内容前的逐帧实体后验特征
    observation_gate: Tensor  # FP32 [B,T,16,1]，视觉更新强度，与存在性分开
    support_attention: Tensor  # FP32 [B,16,M*16+1]，M=0 时仍保留空匹配列
    support_valid: Tensor  # bool [B,M,16]，支持回合轴长度可为零
    fresh: Tensor  # [B,T,16]，本帧新增证据，与更新门及记忆分开


@dataclass(frozen=True)
class FormationOutput:
    """打包下游使用的 latent 和可选训练诊断信息 aux，默认只生成前者。"""

    latent: StructuredLatent
    aux: LatentTrainingAux | None  # 默认不生成，训练或诊断时按需开启


class _Block(nn.Module):
    """为各处理模块保存共同的 LatentFormationConfig，每个实例独立持有自身参数。"""

    def __init__(self, config: LatentFormationConfig) -> None:
        """初始化 PyTorch 模块并保存传入的 config，供子类选择网络宽度和处理模式。"""
        super().__init__()
        self.config = config


class GeometrySampler(nn.Module):
    """将 GeometryMaps 按 WindowLayout 采样为 G1 几何证据，覆盖范围与当前 4×4 像素格及历史池化格一致。"""

    def forward(
        self, maps: GeometryMaps, layout: WindowLayout
    ) -> tuple[GeometryEvidence, ...]:
        """核对 maps 与 layout 的尺寸，按从旧到新的顺序返回 T 份 GeometryEvidence。

        每格选取最接近有效深度中位数的实测像素，避免跨物体边缘平均出虚构点。
        没有深度时改用中心像素的射线，并将三维点标记为不可用。
        """
        b, t, v, _, h, w = maps.xyz_ref.shape
        if (t, v, h, w) != (
            layout.num_anchors,
            layout.num_views,
            4 * layout.current_grid_hw[0],
            4 * layout.current_grid_hw[1],
        ):
            raise ValueError("Geometry and window grids disagree")

        def sample(
            start: int, end: int, grid: tuple[int, int]
        ) -> list[GeometryEvidence]:
            """在锚点区间 [start,end) 内按 grid=(行数,列数) 计算各格覆盖的像素和代表点。

            按视角和网格顺序汇集几何、有效覆盖率与深度绝对偏差中位数，返回逐锚点列表。
            """
            # 每种分辨率只构建一份矩形采样索引表。若输出网格边长
            # 不能整除 H/4 或 W/4，相邻自适应池化区域可能重叠。
            gh, gw = grid
            dev = maps.xyz_ref.device

            def bins(size, n):
                """将长度 size 的局部网格按自适应池化规则分为 n 格，返回原图像素索引、范围掩码和格心索引。

                局部网格步幅为 4。不能整除时相邻格子的覆盖区可能重叠。
                """
                i = torch.arange(n, device=dev)
                lo = (i * size // n) * 4
                hi = (((i + 1) * size + n - 1) // n) * 4
                width = 4 * ((size + n - 1) // n + int(size % n != 0))
                a = lo[:, None] + torch.arange(width, device=dev)
                return a.clamp_max(4 * size - 1), a < hi[:, None], (lo + hi - 1) // 2

            y, ym, yc = bins(h // 4, gh)
            x, xm, xc = bins(w // 4, gw)
            ids = (y[:, None, :, None] * w + x[None, :, None, :]).reshape(gh * gw, -1)
            footprint = (ym[:, None, :, None] & xm[None, :, None, :]).reshape(
                gh * gw, -1
            )
            center = (yc[:, None] * w + xc).reshape(-1)

            def flat(a):
                """截取几何张量 a 的当前时间段，合并批次、锚点、视角并展平像素，保留通道轴。"""
                return a[:, start:end].flatten(0, 2).flatten(-2)

            # [B*L*V,格数,采样点数]，选取最接近中位深度的实测点。
            z = flat(maps.xyz_camera)[:, 2, :][:, ids]
            good = flat(maps.depth_valid)[:, 0, :][:, ids] & footprint
            count = good.sum(-1)

            def median(a):
                """按 good 掩码对每格的样本值 a 求中位数，偶数个样本取中间两值的均值，空格返回零。"""
                ordered = a.masked_fill(~good, torch.inf).sort(-1).values

                def at(i):
                    """从排好序的每格样本中按逐格序号 i 取值，移除末尾的单元素索引轴。"""
                    return ordered.gather(-1, i[..., None]).squeeze(-1)

                mid = (at(((count - 1) // 2).clamp_min(0)) + at(count // 2)) * 0.5
                return torch.where(count > 0, mid, 0.0)

            dist = (z - median(z)[..., None]).abs()
            nearest = dist.masked_fill(~good, torch.inf).argmin(-1)
            index = (
                ids.expand(len(z), -1, -1).gather(-1, nearest[..., None]).squeeze(-1)
            )
            index = torch.where(
                count > 0, index, center
            )  # 无有效点时改用中心像素。

            def select(a):
                """按每格选定的像素索引提取三通道图 a，返回 [批次×锚点×视角,格数,3]。"""
                return (
                    flat(a)
                    .gather(-1, index[:, None, :].expand(-1, 3, -1))
                    .transpose(1, 2)
                )

            ray = maps.ray_valid[:, start:end].reshape(-1, 1).expand_as(count)
            pt = ray & (count > 0)
            fields = (
                select(maps.origin_ref),
                select(maps.ray_ref),
                ray,
                select(maps.xyz_ref).masked_fill(~pt[..., None], 0.0),
                pt,
                count.float() / footprint.sum(-1),
                median(dist),
            )
            grouped = [
                a.reshape(b, end - start, v * gh * gw, *a.shape[2:]) for a in fields
            ]
            return [
                GeometryEvidence(*(a[:, i] for a in grouped))
                for i in range(end - start)
            ]

        older = sample(0, t - 1, layout.history_grid_hw) if t > 1 else []
        return tuple(older + sample(t - 1, t, layout.current_grid_hw))


def window_evidence(
    window: ObservationWindow, config: EncoderConfig, mode: Literal["G0", "G1"] = "G0"
) -> WindowEvidence:
    """用与编码时相同的 window、config 生成 WindowEvidence。mode 为 G0 时仅保留布局与机器人历史。

    G1 额外调用 encoder.CameraProjector 和 GeometrySampler 获取逐格几何，无需重新编码图像特征。
    """
    if mode not in ("G0", "G1"):
        raise ValueError("Expected G0 or G1")
    layout = WindowLayout.from_window(window, config)
    geo = (
        GeometrySampler()(CameraProjector()(window.cameras), layout)
        if mode == "G1"
        else None
    )
    return WindowEvidence(layout, window.robot, geo)


def _rows(x: ObservationTokens, start: int, end: int) -> ObservationTokens:
    """沿序列轴同步截取 x 的特征和六个元数据字段 [start,end)，返回共享底层存储的 ObservationTokens。"""
    return ObservationTokens(
        *(
            a[:, start:end]
            for a in (
                x.values,
                x.valid,
                x.time_s,
                x.duration_s,
                x.kind,
                x.view_id,
                x.grid_xy,
            )
        )
    )


def _first_time(ep: RoutedEpisode) -> Tensor:
    """逐样本比较 ep 的首个锚点更新时间和最早有效机器人边界，返回起始时间 [B]。

    有效命令的开始与结束边界均参与计算，即使对应的状态传感器缺测。
    """
    r = ep.physical
    # 即使状态缺测，有效命令的端点仍提供可用的时间边界。
    used = (
        ep.states.valid
        | F.pad(ep.commands.valid, (1, 0))
        | F.pad(ep.commands.valid, (0, 1))
    )
    robot = r.time_s.float().masked_fill(~used, torch.inf).amin(1)
    return torch.minimum(robot, ep.anchors[0].update_time_s)


class TokenRouter(_Block):
    """按 WindowEvidence 验证编码行布局，还原从旧到新的视觉锚点，将状态和命令分流给 EpisodeFilter。"""

    def forward(
        self,
        tokens: ObservationTokens,
        evidence: WindowEvidence,
        *,
        interface: RobotInterface,
        reference_frame: ReferenceFrame,
    ) -> RoutedEpisode:
        """将 tokens 与同源 evidence 配对，检查 interface、reference_frame、行数、掩码、时钟和网格坐标。

        同一锚点以有效视角的最晚采集时间更新，超出同步容差则报错。全空锚点沿用此前时间，
        开头缺帧时使用最早可读事件时间。返回含独立视觉与机器人时间轴的 RoutedEpisode。
        """
        layout, r = evidence.layout, evidence.physical
        if interface != r.interface or reference_frame != r.reference_frame:
            raise ValueError("Encoder and robot tags disagree")
        t, v, s = layout.num_anchors, layout.num_views, layout.num_state_boundaries
        b = tokens.values.shape[0]
        h, w = layout.current_grid_hw
        g, k = layout.history_grid_hw
        pc, ph = v * h * w, v * g * k
        nv = pc + (t - 1) * ph
        n = nv + 2 * s - 1
        if (
            min(t, v, s, h, w, g, k) < 1
            or tokens.values.shape != (b, n, D)
            or r.time_s.shape != (b, s)
        ):
            raise ValueError("Invalid window layout or encoder width")
        if tokens.grid_xy.shape != (b, n, 2) or any(
            a.shape != (b, n)
            for a in (
                tokens.valid,
                tokens.kind,
                tokens.time_s,
                tokens.duration_s,
                tokens.view_id,
            )
        ):
            raise ValueError("Invalid packed metadata shape")
        if layout.anchor_valid.shape != (b, t, v) or layout.anchor_time_s.shape != (
            b,
            t,
            v,
        ):
            raise ValueError("Invalid camera clocks")
        if evidence.geometry is not None and len(evidence.geometry) != t:
            raise ValueError("One geometry table per anchor is required")
        if self.config.geometry_mode == "G1" and evidence.geometry is None:
            raise ValueError("G1 requires window_evidence(..., mode='G1')")
        # 只用有效 RGB 帧安排同步曝光的更新时间。被屏蔽的时间戳
        # 允许为 NaN，不能当成决策时刻的观测。
        ok = layout.anchor_valid
        ts = layout.anchor_time_s.float()
        last = ts.masked_fill(~ok, -torch.inf).amax(-1)
        first = ts.masked_fill(~ok, torch.inf).amin(-1)
        m = ok.any(-1)
        previous = last.cummax(-1).values
        if (
            (ok & (~ts.isfinite() | (ts > 0))).any()
            or (last - first > self.config.clock_tolerance_s).any()
            or (m[:, 1:] & (last[:, 1:] <= previous[:, :-1])).any()
        ):
            raise ValueError("Asynchronous or non-causal camera group")
        state = _rows(tokens, nv, nv + s)
        command = _rows(tokens, nv + s, n)
        sr, ar = r.row_masks()
        timed = sr | F.pad(ar, (1, 0)) | F.pad(ar, (0, 1))
        rt = r.time_s.float()
        clock = rt.masked_fill(~timed, -torch.inf)
        if (
            (rt[:, -1] != 0).any()
            or (timed & (~rt.isfinite() | (rt > 0))).any()
            or (timed[:, 1:] & (rt[:, 1:] <= clock.cummax(-1).values[:, :-1])).any()
        ):
            raise ValueError("Non-causal robot boundary")
        earliest = torch.minimum(
            rt.masked_fill(~timed, torch.inf).amin(-1),
            last.masked_fill(~m, torch.inf).amin(-1),
        )
        if not earliest.isfinite().all():
            raise ValueError("No readable events")
        update = torch.where(previous.isfinite(), previous, earliest[:, None])
        # 即使两个窗口的总行数 N 相同，也逐一检查网格。
        checks = [
            (tokens.kind[:, :nv] == TokenKind.VISUAL).all(),
            (state.kind == TokenKind.STATE).all(),
            (command.kind == TokenKind.ACTION).all(),
            (tokens.view_id[:, nv:] == -1).all(),
            (state.valid == sr).all(),
            (command.valid == ar).all(),
            (state.time_s == rt.masked_fill(~sr, 0)).all(),
            (command.time_s == rt[:, 1:].masked_fill(~ar, 0)).all(),
            (command.duration_s == rt.diff(dim=1).masked_fill(~ar, 0)).all(),
            (tokens.duration_s[:, : nv + s] == 0).all(),
        ]
        dev = tokens.values.device
        anchors = []
        for i in range(t):
            start, size = (0, pc) if i == t - 1 else (pc + i * ph, ph)
            x = _rows(tokens, start, start + size)

            def views(a):
                """把单个锚点的逐行属性 a 还原为 [B,V,每视角格数]，以便逐视角核对有效位、时间和编号。"""
                return a.reshape(b, v, -1)

            checks.extend(
                [
                    (views(x.valid) == ok[:, i, :, None]).all(),
                    (
                        views(x.time_s)
                        == ts[:, i, :, None].masked_fill(~ok[:, i, :, None], 0.0)
                    ).all(),
                    (
                        views(x.view_id) == torch.arange(v, device=dev)[None, :, None]
                    ).all(),
                ]
            )
            gh, gw = (h, w) if i == t - 1 else (g, k)
            pos = torch.arange(gh * gw, device=dev)
            xy = torch.stack(
                (
                    2 * ((pos % gw).float() + 0.5) / gw - 1,
                    2 * ((pos // gw).float() + 0.5) / gh - 1,
                ),
                -1,
            )
            checks.append(((x.grid_xy.view(b, v, -1, 2) - xy).abs() < 1e-6).all())
            geo = evidence.geometry[i] if self.config.geometry_mode == "G1" else None
            if geo is not None:
                if geo.surface_ref.shape != (b, size, 3) or geo.point_valid.shape != (
                    b,
                    size,
                ):
                    raise ValueError("G1 grid size mismatch")
                checks.extend(
                    [
                        (~geo.point_valid | geo.ray_valid).all(),
                        (~geo.ray_valid | x.valid).all(),
                    ]
                )
            anchors.append(VisualAnchor(x, update[:, i], geo))
        if not torch.stack(checks).all():
            raise ValueError("Token layout, times, validity or camera grid mismatch")
        return RoutedEpisode(tuple(anchors), state, command, r)


class QueryPooler(_Block):
    """用八个可学习查询汇聚末锚点视觉特征，可用手掌和两指位姿调节前一至三个查询。"""

    def __init__(self, config):
        """根据 config 创建八个查询向量、九维位姿投影、归一化层及指定头数的注意力池化层。"""
        super().__init__(config)
        self.queries = nn.Parameter(torch.randn(8, D) * 0.02)
        self.hand = nn.Linear(9, D)
        self.kv = nn.LayerNorm(D)
        self.pool = nn.MultiheadAttention(D, config.mixer_heads, batch_first=True)
        self.norm = nn.LayerNorm(D)

    def forward(self, anchor: VisualAnchor, root: EpisodeState | None = None) -> Tensor:
        """从 anchor 的有效格 [B,P,D] 读出 [B,8,D]。启用手部查询时必须传入决策状态 root。

        只有整帧不可读的样本可访问额外的空白格，避免注意力的所有位置同时被屏蔽。
        """
        x = anchor.tokens
        q = self.queries.expand(len(x.values), -1, -1)
        n = self.config.hand_queries
        if n:
            if root is None:
                raise ValueError("Hand-conditioned pooling requires the current root")
            q = q + F.pad(self.hand(root.parts.physical[:, :n, :9]), (0, 0, 0, 8 - n))
        tokens = F.pad(
            self.kv(x.values.float().masked_fill(~x.valid[..., None], 0)), (0, 0, 0, 1)
        )
        readable = torch.cat((x.valid, ~x.valid.any(1, keepdim=True)), 1)
        out, _ = self.pool(
            q, tokens, tokens, key_padding_mask=~readable, need_weights=False
        )
        return self.norm(q + out)


class HistoryPrior(_Block):
    """按时间读取已完成的机器人事件，用运动先验将 EpisodeState 推进到下一个观测或决策时刻。"""

    def __init__(self, config: LatentFormationConfig):
        """保存 config，创建 20 个初始槽、机器人递归单元、部件记忆投影和线速度与角速度的衰减参数。"""
        super().__init__(config)
        self.slots = nn.Parameter(torch.randn(20, D) * 0.04)
        self.robot_cell = nn.GRUCell(2 * D + 3, D)
        self.part_update = nn.Linear(D, D, bias=False)
        self.log_decay = nn.Parameter(torch.zeros(2))  # softplus 转为非负衰减率，单位为每秒

    def prepare(self, ep: RoutedEpisode) -> RoutedEpisode:
        """扫描 ep 的 S 个边界，将状态与刚结束的命令、时长和可用性一起输入 GRU，缺测时沿用旧记忆。

        返回带 RobotTimeline 的回合，其中还保存 measured_robot 给出的原生字段和锁。已有缓存则直接复用。
        """
        if ep.timeline is not None:
            return ep
        x, u = ep.states, ep.commands
        values, valid, parts, locks = physics.measured_robot(ep.physical)
        uv = F.pad(u.valid, (1, 0))
        features = torch.cat(
            [
                x.values.float().masked_fill(~x.valid[..., None], 0),
                F.pad(
                    u.values.float().masked_fill(~u.valid[..., None], 0), (0, 0, 1, 0)
                ),
                torch.stack(
                    [x.valid.float(), uv.float(), F.pad(u.duration_s, (1, 0))], -1
                ),
            ],
            -1,
        )
        memory = values.new_zeros(len(values), D)
        prefix = []
        for tick in range(features.shape[1]):
            # 区间结束后，递归单元才同时读到该命令和末端状态。
            proposal = self.robot_cell(features[:, tick], memory)
            memory = torch.where((uv | x.valid)[:, tick, None], proposal, memory)
            prefix.append(memory)
        return replace(
            ep,
            timeline=RobotTimeline(torch.stack(prefix, 1), values, valid, parts, locks),
        )

    def initialize(self, episode: RoutedEpisode) -> EpisodeState:
        """为独立的 episode 新建实体、部件、控制器与背景槽，读入最早时刻已完成的机器人记录，返回初态。"""
        b = len(episode.states.values)
        initial = self.slots.expand(b, -1, -1)

        origin = (0.0, 0.0, 0.0)
        if (episode.physical.interface == "D293_OSC"
                and episode.physical.reference_frame == "world"
                and self.config.d293_workspace_world_m is not None):
            origin = self.config.d293_workspace_world_m

        def body(h, xyz=(0.0, 0.0, 0.0)):
            """Seed [B,L,18] in the declared frame without changing the robot or velocity."""

            p = h.new_tensor([*xyz, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
            return BodyState(
                h, p.expand(*h.shape[:2], 18), h.new_zeros(*h.shape[:2], 1)
            )

        c = initial.new_zeros(b, 38)
        t = _first_time(episode)
        state = EpisodeState(
            t,
            body(initial[:, :16], origin),
            body(initial[:, 16:19]),
            ControllerState(c.new_zeros(b, 1, D), c, c.bool()),
            initial[:, 19:],
        )
        return self._read(state, self.prepare(episode), t, initial=True)

    def forward(
        self, state: EpisodeState, episode: RoutedEpisode, *, until_s: Tensor
    ) -> EpisodeState:
        """读取 episode 的因果前缀，将 state 推进至逐样本目标时间 until_s [B]，返回新的 EpisodeState。

        相同时刻不会重复积分或重复注入机器人记忆增量。
        """
        return self._read(state, self.prepare(episode), until_s.float(), initial=False)

    def _read(
        self, state: EpisodeState, ep: RoutedEpisode, until: Tensor, *, initial: bool
    ) -> EpisodeState:
        """从已准备好的 ep 查找截至 until 的最近完成边界与最近实测位姿，更新 state 并返回结果。

        initial 为真时也读取起点同刻的记录。末边界清除过期实测标记，旧位姿只能作为外推起点，
        部件锁仅在实测当刻生效。拒绝倒退或越过零秒的时间请求。
        """
        line = ep.timeline
        assert line is not None
        dt = until - state.time_s
        if (dt < 0).any() or (until > 0).any():
            raise ValueError("History cannot run backwards or beyond decision time")
        # 找出最新完成的边界。即使零秒时两路传感器均缺测，
        # 最后一个边界也要清除过时的实测标记。
        rt = ep.physical.time_s.float()
        idx = torch.arange(rt.size(1), device=rt.device)
        eligible = (
            ep.states.valid | F.pad(ep.commands.valid, (1, 0)) | (idx == rt.size(1) - 1)
        )
        done = eligible & (rt <= until[:, None])
        latest = torch.where(done, idx, -1).amax(-1)
        b = torch.arange(len(rt), device=rt.device)
        take = latest.clamp_min(0)
        fresh = (latest >= 0) & (initial | (rt[b, take] > state.time_s))
        ctl = state.controller

        def choose(a, old):
            """对有新边界的样本，从时间线张量 a 取最近完成行，其余样本沿用 old。"""
            return torch.where(fresh[:, None], a[b, take], old)

        hidden = choose(line.hidden, ctl.hidden[:, 0])
        controller = ControllerState(
            hidden[:, None],
            choose(line.values, ctl.values),
            choose(line.valid, ctl.valid),
        )

        # 若最新边界只有命令，最近一次实测位姿可能更早。
        # 旧位姿可作为先验，字段锁只在实测时刻生效。
        measured = torch.where(done & ep.states.valid, idx, -1).amax(-1)
        j = measured.clamp_min(0)
        stamp = rt[b, j]
        new_pose = (measured >= 0) & (initial | (stamp > state.time_s))
        at_time = (measured >= 0) & (stamp == until)
        rates = F.softplus(self.log_decay)

        def move(p, t):
            """以当前衰减率和配置的先验模式调用 physics.advance，将刚体字段 p 外推 t 秒。"""
            return physics.advance(p, t, rates, self.config.prior_mode)

        entity = replace(state.entities, physical=move(state.entities.physical, dt))
        hand = state.parts
        free = move(hand.physical, dt)
        real = line.parts[b, j]
        mask = line.locks[b, j]
        age = torch.where(new_pose, until - stamp, 0.0)
        measured_prior = move(real, age)
        physical = torch.where(new_pose[:, None, None] & mask, measured_prior, free)
        # 只注入递归记忆的变化量，避免在每个图像时刻或缺帧时
        # 反复加入相同的机器人嵌入。
        delta = self.part_update(hidden - ctl.hidden[:, 0])
        h = hand.hidden + delta[:, None]
        hand = replace(
            hand, physical=physical, hidden=h, locked=mask & at_time[:, None, None]
        )
        return EpisodeState(until, entity, hand, controller, state.background)


class SlotCorrector(_Block):
    """用单个 VisualAnchor 校正运动先验，让环境、机器人和背景槽竞争每个视觉格，再逐槽聚合信息。"""

    def __init__(self, config: LatentFormationConfig):
        """按 config.binding_width 创建视觉与几何投影、槽位查询、递归校正、置信度及物理残差网络。

        固定各物理量的更新尺度，供未锁定字段使用。
        """
        super().__init__(config)
        d = config.binding_width
        self.kv = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, 2 * d))
        self.q = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, d))
        self.pose_key = nn.Linear(15, d, bias=False)
        self.robot_key = nn.Linear(D, d, bias=False)
        self.point = nn.Linear(8, 2 * d, bias=False)
        self.cell = nn.GRUCell(d, D)
        self.refine = nn.Sequential(
            nn.LayerNorm(D), nn.Linear(D, D * 2), nn.GELU(), nn.Linear(D * 2, D)
        )
        self.quality = nn.Sequential(nn.Linear(d + 3, 32), nn.SiLU(), nn.Linear(32, 2))
        self.pose = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, 15))
        # 国际单位制下的残差尺度只作用于估计量，受保护的实测字段保持原值。
        self.register_buffer(
            "step_scale",
            torch.tensor([0.12] * 3 + [0.4] * 3 + [0.4] * 3 + [2.0] * 3 + [0.015] * 3),
        )

    def _correct_pose(self, p, h, gate, center, point_weight):
        """根据隐藏内容 h 和更新门 gate 修正 19 个刚体的 p [B,19,18]，返回同形物理量。

        可选表面点中心 center 按 point_weight 辅助定位。旋转增量在参考系左乘，质心偏移在局部系更新。
        门值为零时保留输入。
        """
        do, dr, dv, dw, dc = (self.pose(h).tanh() * self.step_scale).split(3, -1)
        o, r, v, w, c = p.split([3, 6, 3, 3, 3], -1)
        # 加权表面点只提供定位线索，无法直接给出质心真值。
        if center is not None:
            do = do + point_weight * (center - o)
        out = torch.cat(
            [
                o + gate * do,
                physics.columns(physics.so3_exp(gate * dr) @ physics.rotation(r)),
                v + gate * dv,
                w + gate * dw,
                c + gate * dc,
            ],
            -1,
        )
        return torch.where(gate > 0, out, p)

    def forward(self, prior: EpisodeState, anchor: VisualAnchor) -> Correction:
        """融合 prior 与当前 anchor，返回后验、[B,20,P] 分配权重、实体更新门和新增证据组成的 Correction。

        先在槽轴归一化每个有效格的归属，再在格子轴聚合各槽内容。G1 可利用表面点和距离偏置。
        每轮校正后恢复部件锁定字段，同一观测的多轮迭代只累计一次证据。
        """
        t = anchor.tokens
        m = t.valid
        b = len(m)
        h = torch.cat([prior.entities.hidden, prior.parts.hidden, prior.background], 1)
        p = torch.cat([prior.entities.physical, prior.parts.physical], 1)
        history = torch.cat([prior.entities.evidence, prior.parts.evidence], 1)
        kv = self.kv(t.values.float().masked_fill(~m[..., None], 0))
        geo = anchor.geometry
        if geo is not None:
            points = geo.surface_ref.masked_fill(~geo.point_valid[..., None], 0)
            weight = geo.coverage.masked_fill(~geo.point_valid, 0) * torch.exp(
                -geo.spread_m.masked_fill(~geo.point_valid, 0) / 0.02
            )
            kv = kv + self.point(
                torch.cat(
                    [
                        points,
                        geo.ray_ref.masked_fill(~geo.ray_valid[..., None], 0),
                        weight[..., None],
                        geo.ray_valid[..., None].float(),
                    ],
                    -1,
                )
            )
        k, v = kv.chunk(2, -1)
        valid_count = m.sum(-1, keepdim=True).clamp_min(1)
        for _ in range(self.config.correction_steps):
            q = self.q(h) + F.pad(self.pose_key(p[..., :15]), (0, 0, 0, 1))
            q = q + F.pad(
                self.robot_key(prior.controller.hidden).expand(-1, 3, -1), (0, 0, 16, 1)
            )
            logits = (q @ k.transpose(-1, -2)) * self.config.binding_width**-0.5
            if geo is not None and self.config.geometry_bias:
                dist2 = (p[:, :, None, :3] - points[:, None]).square().sum(-1)
                # 没有观测证据的槽位使用零偏置，避免初始原点吸引附近的格子。
                bias = (
                    -(dist2 / (2 * 0.08**2)).clamp_max(4.0) * weight[:, None] * history
                )
                logits = logits + F.pad(bias, (0, 0, 0, 1))
            a = logits.softmax(1).masked_fill(
                ~m[:, None], 0.0
            )  # 每个有效格在所有槽上的权重之和为 1
            mass = a.sum(-1, keepdim=True)
            pooling = a / mass.clamp_min(1e-8)
            read = pooling @ v
            share = mass / valid_count[..., None]
            peak = a.amax(-1, keepdim=True)
            specificity = (pooling * a).sum(-1, keepdim=True)
            confidence = self.quality(
                torch.cat([read, share, peak, specificity], -1)
            ).sigmoid()
            # 峰值超过均匀分配水平，才为关联提供证据。
            # 仅有正的权重总量不足以判定物体可见。
            contrast = ((peak * 20 - 1) * 2).clamp(0, 1)
            quality = confidence[..., :1] * contrast
            gate = confidence[..., 1:] * quality
            proposal = self.cell(read.flatten(0, 1), h.flatten(0, 1)).reshape(b, 20, D)
            proposal = proposal + self.refine(proposal)
            h = h + gate * (proposal - h)  # 更新门为零时不加入任何残差。
            center = point_weight = None
            if geo is not None:
                weights = pooling[:, :19] * weight[:, None]
                point_weight = weights.sum(-1, keepdim=True)
                center = (weights @ points) / point_weight.clamp_min(1e-8)
            p = self._correct_pose(p, h[:, :19], gate[:, :19], center, point_weight)
            if prior.parts.locked is not None:
                p = torch.cat(
                    (
                        p[:, :16],
                        torch.where(
                            prior.parts.locked, prior.parts.physical, p[:, 16:]
                        ),
                    ),
                    1,
                )
        # 同一帧的多轮校正共享参数，最终只累计一次该帧证据。
        fresh = quality[:, :19]
        accumulated = history + (1 - history) * fresh
        env = BodyState(h[:, :16], p[:, :16], accumulated[:, :16])
        parts = BodyState(
            h[:, 16:19], p[:, 16:], accumulated[:, 16:], prior.parts.locked
        )
        posterior = EpisodeState(prior.time_s, env, parts, prior.controller, h[:, 19:])
        return Correction(posterior, a, gate[:, :16], fresh[:, :16, 0])


class EpisodeFilter(_Block):
    """将单个 RoutedEpisode 按时间滤波为 EpisodeTrace。当前与支持回合共享参数，分别初始化状态。"""

    def __init__(self, config: LatentFormationConfig) -> None:
        """用相同 config 建立负责时间推进的 HistoryPrior 和负责单帧观测校正的 SlotCorrector。"""
        super().__init__(config)
        self.prior = HistoryPrior(config)
        self.correct = SlotCorrector(config)

    def forward(self, episode: RoutedEpisode) -> EpisodeTrace:
        """预计算 episode 的机器人时间线，逐锚点执行先验推进与视觉校正，再推进到零秒并返回完整轨迹。"""
        episode = self.prior.prepare(episode)
        state = self.prior.initialize(episode)
        steps: list[Correction] = []
        for anchor in episode.anchors:
            prior = self.prior(state, episode, until_s=anchor.update_time_s)
            step = self.correct(prior, anchor)
            state = step.state  # 含已校正的手掌与双指。
            steps.append(step)
        final = self.prior(state, episode, until_s=episode.physical.time_s[:, -1])
        return self._trace(episode, steps, final)

    def _trace(
        self, episode: RoutedEpisode, steps: list[Correction], final: EpisodeState
    ) -> EpisodeTrace:
        """将 episode、各次校正 steps 与决策状态 final 封装为 EpisodeTrace。

        按时间堆叠更新门和新增证据。不同锚点的格数可能不同，因此仅保留最后一次分配图。
        """
        return EpisodeTrace(
            episode,
            tuple(step.state for step in steps),
            final,
            steps[-1].assignment,
            torch.stack([step.gate for step in steps], 1),
            torch.stack([step.fresh for step in steps], 1),
        )


class ActionEffectEncoder(_Block):
    """在一个回合内将有序的实发命令序列与各实体的运动变化配对，得到可跨回合检索的 EffectSummary。"""

    def __init__(self, config: LatentFormationConfig):
        """按 config.effect_width 建立命令和边界投影、序列 GRU、运动响应网络及对象键和外观投影。"""
        super().__init__(config)
        e = config.effect_width
        self.action = nn.Linear(D + 1, e)
        self.boundary = nn.Linear(D * 2, e, bias=False)
        self.sequence = nn.GRUCell(e, e)
        self.effect = nn.Sequential(nn.Linear(e + 13, e), nn.SiLU(), nn.Linear(e, e))
        self.key = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, D))
        self.appearance = nn.Linear(D, e)

    def forward(self, trace: EpisodeTrace, *, mode: str = "full") -> EffectSummary:
        """按 mode 从 trace 生成对象键、响应 [B,16,E]、有效位和质量。commands 仅编码命令与时长，
        appearance 仅汇聚末帧外观，full 将完整命令区间与两个可读图像端点的变化配对。

        完整模式可跨过全空帧，要求命令覆盖整个区间且两端都有足够的新证据。按质量加权汇总
        位移、旋转、速度变化、手掌相对位置和时长等信息。零响应也能构成有效样本。
        """
        ep = trace.episode
        b, t, _ = trace.fresh.shape
        u = ep.commands
        end = ep.anchors[-1].tokens
        zero = end.values.new_zeros((b, 16), dtype=torch.float32)
        empty = zero[..., None].expand(-1, -1, self.config.effect_width)
        # 优先用末帧观测生成对象键，避免直接依赖初始查询编号。
        # 末帧没有新增证据时，回退到滤波得到的实体记忆。
        cells = end.values.float().masked_fill(~end.valid[..., None], 0)
        if mode == "appearance":
            # 纯外观对照，只汇聚末帧，不按命令分组。
            vis = cells.sum(1) / end.valid.sum(1, keepdim=True).clamp_min(1)
            key = self.key(vis)[:, None].expand(-1, 16, -1)
            ok = end.valid.any(-1, keepdim=True).expand(-1, 16)
            return EffectSummary(key, self.appearance(key), ok, ok.float())
        actions = self.action(
            torch.cat((u.values.float(), u.duration_s[..., None]), -1)
        )
        if mode == "commands":
            # 纯命令对照，跳过图像分配和端点状态。
            h = empty[:, 0]
            for j in range(actions.shape[1]):
                h = torch.where(u.valid[:, j, None], self.sequence(actions[:, j], h), h)
            ok = u.valid.any(-1, keepdim=True).expand(-1, 16)
            return EffectSummary(
                torch.zeros_like(trace.final.entities.hidden),
                h[:, None].expand(-1, 16, -1),
                ok,
                ok.float(),
            )
        if mode != "full":
            raise ValueError("Expected full, commands or appearance")
        a = trace.current_assignment[:, :16]
        obs = (a / a.sum(-1, keepdim=True).clamp_min(1e-8)) @ cells
        key = self.key(
            torch.where(
                (trace.fresh[:, -1] > 0)[..., None], obs, trace.final.entities.hidden
            )
        )
        if t == 1 or not actions.size(1):
            return EffectSummary(key, empty, zero.bool(), zero)

        # 配对相邻的可读锚点。遇到完全缺失的帧才跨帧配对，
        # 同时保留两个端点间的所有命令区间。
        device = cells.device
        times = torch.stack([s.time_s for s in trace.posterior], 1)
        readable = torch.stack([x.tokens.valid.any(1) for x in ep.anchors], 1)
        prev = (
            torch.where(readable, torch.arange(t, device=device), -1)
            .cummax(1)
            .values[:, :-1]
        )
        batch = torch.arange(b, device=device)[:, None]
        start = prev.clamp_min(0)
        left, right = times[batch, start], times[:, 1:]
        duration = right - left
        rt = ep.physical.time_s.float()
        # [B,T-1,S-1]，每个真值代表一条完整落在图像区间内的命令。
        # 再核对时长，排除命令缺失、部分重叠和填充造成的空档。
        use = (
            (rt[:, None, :-1] >= left[..., None])
            & (rt[:, None, 1:] <= right[..., None])
            & u.valid[:, None]
        )
        covered = (use * u.duration_s[:, None]).sum(-1)
        complete = (
            (prev >= 0)
            & readable[:, 1:]
            & (duration > 0)
            & use.any(-1)
            & ((duration - covered).abs() < 1e-6)
        )
        # D293 示例的三个区间分别含 10、4、2 条命令，递归编码保留执行顺序。
        states = ep.states.values.float()
        tick = actions + self.boundary(torch.cat((states[:, :-1], states[:, 1:]), -1))
        seq = tick.new_zeros(b, t - 1, tick.size(-1))
        for j in range(tick.shape[1]):
            token = tick[:, j, None].expand_as(seq)
            update = self.sequence(token.flatten(0, 1), seq.flatten(0, 1)).reshape_as(
                seq
            )
            seq = torch.where(use[..., j, None], update, seq)
        p = torch.stack([s.entities.physical for s in trace.posterior], 1)
        palm = torch.stack([s.parts.physical[:, 0, :3] for s in trace.posterior], 1)
        begin = p[batch, start]
        finish = p[:, 1:]
        rot0 = physics.rotation(begin[..., 3:9])
        dr = physics.so3_log(
            physics.rotation(finish[..., 3:9]) @ rot0.transpose(-1, -2)
        )
        rel = palm[batch, start][:, :, None] - begin[..., :3]
        rel = (rot0.transpose(-1, -2) @ rel[..., None]).squeeze(-1)
        motion = torch.cat(
            [
                finish[..., :3] - begin[..., :3],
                dr,
                finish[..., 9:12] - begin[..., 9:12],
                rel,
                duration[:, :, None, None].expand(-1, -1, 16, 1),
            ],
            -1,
        )
        paired = self.effect(
            torch.cat((seq[:, :, None].expand(-1, -1, 16, -1), motion), -1)
        )
        # 用两端本次新增的证据评定质量，不以历史累计值、更新门大小
        # 或运动幅度代替。命令执行后零响应也有信息。
        quality = torch.minimum(trace.fresh[batch, start], trace.fresh[:, 1:])
        weight = torch.where(
            complete[..., None] & (quality > self.config.fresh_threshold), quality, 0.0
        )
        total = weight.sum(1)
        value = (paired * weight[..., None]).sum(1) / total[..., None].clamp_min(1e-8)
        return EffectSummary(key, value, total > 0, weight.amax(1))


class ContextResampler(_Block):
    """用当前对象键在支持回合中检索交互响应，允许匹配为空，再将实体与机器人信息汇成四行上下文。"""

    def __init__(self, config):
        """根据 config 创建对象查询、支持键与响应投影、可学习的空匹配向量及四个全局池化查询。"""
        super().__init__(config)
        d = config.binding_width
        self.query = nn.Linear(D, d)
        self.key = nn.Linear(D, d)
        self.value = nn.Linear(config.effect_width, D, bias=False)
        self.null = nn.Parameter(torch.zeros(d))
        self.queries = nn.Parameter(torch.randn(4, D) * 0.02)
        self.pool = nn.MultiheadAttention(D, config.mixer_heads, batch_first=True)
        self.norm = nn.LayerNorm(D)

    def forward(
        self,
        root: EpisodeState,
        current: EffectSummary,
        support: tuple[EffectSummary, ...],
    ) -> ContextReadout:
        """以决策状态 root、当前摘要 current 和 M 个支持摘要 support 生成 ContextReadout。

        用质量调整匹配分数，无观测依据的实体只能选空匹配。返回 [B,16,M*16+1] 权重、
        逐实体检索与融合内容、[B,4,D] 上下文及支持掩码。无支持时仍可按配置使用当前回合响应。
        """
        q = self.query(current.key)
        b = len(q)
        if support:
            valid = torch.stack([x.valid for x in support], 1)
            reliability = torch.cat([x.quality for x in support], 1)
            keys = torch.cat([x.key for x in support], 1)
            effects = torch.cat([x.effect for x in support], 1)
            ok = valid.flatten(1) & (reliability > 0)
            keys = self.key(keys.masked_fill(~ok[..., None], 0))
            scores = q @ keys.transpose(-1, -2) / q.size(-1) ** 0.5
            scores = (scores + reliability.clamp_min(1e-8).log()[:, None]).masked_fill(
                ~ok[:, None], -torch.inf
            )
            # 当前槽没有观测依据时，只能选择空匹配。
            # 避免仅凭初始查询就从支持回合引入质心修正。
            scores = scores.masked_fill(root.entities.evidence <= 0, -torch.inf)
            null = (q * self.null).sum(-1, keepdim=True) / q.size(-1) ** 0.5
            attn = torch.cat([scores, null], -1).softmax(-1)
            retrieved = attn[..., :-1] @ self.value(
                effects.masked_fill(~ok[..., None], 0)
            )
        else:
            valid = current.valid.new_zeros(b, 0, 16)
            attn = q.new_ones(b, 16, 1)
            retrieved = torch.zeros_like(root.entities.hidden)
        local = current.effect.masked_fill(~current.valid[..., None], 0)
        local = self.value(local) * current.quality[..., None]
        hidden = root.entities.hidden + retrieved
        if self.config.current_effects:
            hidden = hidden + local
        kv = self.norm(
            torch.cat([hidden, root.controller.hidden, root.parts.hidden], 1)
        )
        queries = self.queries.expand(b, -1, -1)
        c, _ = self.pool(queries, kv, kv, need_weights=False)
        return ContextReadout(hidden, queries + c, retrieved, attn, valid)


class ContentMixer(_Block):
    """混合视觉、实体、控制器、部件和上下文的隐藏内容，不将注意力残差写回受保护的物理字段。"""

    def __init__(self, config):
        """按 config 创建角色嵌入、物理量投影和多层预归一化 Transformer，并预计算受限模式的读取掩码。

        受限模式下，视觉行不能读上下文，其他行不能读视觉行。所有实体共用一个角色嵌入。
        """
        super().__init__(config)
        self.role = nn.Parameter(torch.randn(13, D) * 0.02)  # 8 个视觉角色、1 个共享实体角色、4 个机器人角色
        self.pose = nn.Linear(18, D)
        self.layers = nn.ModuleList(
            nn.TransformerEncoderLayer(
                D,
                config.mixer_heads,
                config.mixer_ff_width,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            for _ in range(config.mixer_layers)
        )
        self.norm = nn.LayerNorm(D)
        # TransformerEncoderLayer 中 True 表示禁止读取，与 SDPA 的布尔掩码相反。
        i = torch.arange(32)
        self.register_buffer(
            "blocked",
            ((i[:, None] < 8) & (i[None] >= 28)) | ((i[:, None] >= 8) & (i[None] < 8)),
            persistent=False,
        )

    def forward(
        self, visual: Tensor, root: EpisodeState, conditions: ContextReadout
    ) -> Tensor:
        """将 visual、root 中的物理量与机器人记忆、conditions 中的实体和上下文按固定行序拼接。

        按配置混合并归一化，返回各内容投影实际使用的 [B,32,192] 隐藏特征。
        """
        entity = (
            conditions.entity_content + self.pose(root.entities.physical) + self.role[8]
        )
        parts = root.parts.hidden + self.pose(root.parts.physical)
        robot = torch.cat((root.controller.hidden, parts), 1) + self.role[9:]
        h = torch.cat([visual + self.role[:8], entity, robot, conditions.context], 1)
        for layer in self.layers:
            h = layer(
                h,
                src_mask=self.blocked
                if self.config.mixer_mode == "restricted"
                else None,
            )
        return self.norm(h)


class StructuredProjector(_Block):
    """将 32 行隐藏内容压缩至 96 维，按固定布局合入控制器和刚体字段，产生 StructuredLatent。"""

    def __init__(self, config):
        """保存 config，为视觉、实体、控制器、部件和上下文分别建立输出投影，另建环境质心偏移修正层。"""
        super().__init__(config)
        self.visual = nn.Linear(D, 96)
        self.entity = nn.Linear(D, 78)
        self.controller = nn.Linear(D, 20)
        self.part = nn.Linear(D, 78)
        self.context = nn.Linear(D, 96)
        self.com = nn.Linear(D, 3)

    def forward(
        self,
        hidden: Tensor,
        root: EpisodeState,
        *,
        reference_frame: ReferenceFrame,
        interface: RobotInterface,
        conditions: ContextReadout,
    ) -> StructuredLatent:
        """将 hidden [B,32,D] 与 root 的受保护字段组装为 FP32 [B,32,96]，保留 reference_frame 和 interface。

        启用质心细化时，conditions 的非空匹配权重调节环境实体的局部质心偏移修正。
        其他物理字段直接取自决策状态，控制器行同时保留数值与有效位。
        """
        env = root.entities.physical
        if self.config.refine_com:
            # 仅匹配到空项时修正量为零。保持原点、旋转、两种速度、
            # 控制器以及实测或正向运动学确定的夹爪几何不变。
            belief = env[..., 15:18]
            trust = 1 - conditions.support_attention[..., -1:]
            correction = (
                0.02 * trust * self.com(hidden[:, ENTITY] + conditions.retrieved).tanh()
            )
            env = torch.cat((env[..., :15], belief + correction), -1)
        c = root.controller
        robot = torch.cat(
            (c.values, c.valid.float(), self.controller(hidden[:, CONTROLLER])), -1
        )
        values = torch.cat(
            [
                self.visual(hidden[:, VISUAL]),
                torch.cat((env, self.entity(hidden[:, ENTITY])), -1),
                robot[:, None],
                torch.cat((root.parts.physical, self.part(hidden[:, PARTS])), -1),
                self.context(hidden[:, CONTEXT]),
            ],
            1,
        )
        return StructuredLatent(values.float(), reference_frame, interface)


class LatentFormation(nn.Module):
    """从编码结果和同源窗口证据生成一次决策共享的隐表征。架构与字段约定见 LATENT_FORMATION_DESIGN.md。"""

    def __init__(self, config: LatentFormationConfig | None = None) -> None:
        """采用可选 config 或默认配置，依次组装路由、滤波、视觉汇聚、效果编码、上下文检索、混合和投影模块。"""
        super().__init__()
        cfg = config or LatentFormationConfig()
        self.config = cfg
        self.route = TokenRouter(cfg)
        self.filter_episode = EpisodeFilter(cfg)
        self.visual = QueryPooler(cfg)
        self.effects = ActionEffectEncoder(cfg)
        self.context = ContextResampler(cfg)
        self.mix = ContentMixer(cfg)
        self.project = StructuredProjector(cfg)

    def encode_episode(
        self, tokens: ObservationTokens, evidence: WindowEvidence, source: EncoderOutput
    ) -> EpisodeTrace:
        """将单回合的 tokens 与 evidence 路由并滤波为 EpisodeTrace，source 仅提供接口与参考系标签。

        冻结参数进行配对实验时可缓存。观测、编码器、路由、几何、先验或槽位参数变化后须重新生成。
        """
        with torch.autocast(device_type=tokens.values.device.type, enabled=False):
            episode = self.route(
                tokens,
                evidence,
                interface=source.interface,
                reference_frame=source.reference_frame,
            )
            return self.filter_episode(episode)

    def forward(
        self,
        encoded: EncoderOutput,
        *,
        current: WindowEvidence,
        support: tuple[WindowEvidence, ...] = (),
        return_aux: bool = False,
    ) -> FormationOutput:
        """用当前证据 current 和按顺序传入的 support 与 encoded 中的各窗口一一配对，独立滤波后汇总。

        返回 FormationOutput。默认只填充 latent，return_aux 为真时额外保存训练诊断量。
        下游文本条件、重建和预测只应接收 latent。关闭支持检索时仍需提供与编码结果等长的元数据。
        """
        if len(encoded.support) != len(support):
            raise ValueError("Provide one WindowEvidence per encoded support episode")
        # 标定、原生字段和小角度旋转保持 FP32。
        # 上游视觉主干可独立使用自动混合精度。
        with torch.autocast(
            device_type=encoded.current.values.device.type, enabled=False
        ):
            trace = self.encode_episode(encoded.current, current, encoded)
            earlier = (
                ()
                if self.config.support_mode == "none"
                else tuple(
                    self.effects(
                        self.encode_episode(tokens, evidence, encoded),
                        mode=self.config.support_mode,
                    )
                    for tokens, evidence in zip(encoded.support, support, strict=True)
                )
            )
            return self.from_trace(trace, earlier, return_aux=return_aux)

    def from_trace(
        self,
        trace: EpisodeTrace,
        earlier: tuple[EffectSummary, ...] = (),
        *,
        return_aux: bool = False,
    ) -> FormationOutput:
        """从当前轨迹 trace 与支持摘要 earlier 提取交互条件和末帧视觉，混合后投影，按 return_aux 返回诊断量。

        供复用同一轨迹的对照实验调用。输入须来自相同权重、批次、接口和可用历史，使用 FP32。
        训练参数更新后不可复用旧计算图。support_mode 为 none 时忽略 earlier。
        """
        if self.config.support_mode == "none":
            earlier = ()
        robot = trace.episode.physical
        current_effect = self.effects(trace)
        root = trace.final
        conditions = self.context(root, current_effect, earlier)
        visual = self.visual(trace.episode.anchors[-1], root)
        hidden = self.mix(visual, root, conditions)
        latent = self.project(
            hidden,
            root,
            reference_frame=robot.reference_frame,
            interface=robot.interface,
            conditions=conditions,
        )
        aux = self._aux(hidden, trace, conditions) if return_aux else None
        return FormationOutput(latent=latent, aux=aux)

    def _aux(
        self, hidden: Tensor, trace: EpisodeTrace, conditions: ContextReadout
    ) -> LatentTrainingAux:
        """将实际投影输入 hidden、轨迹 trace 和检索结果 conditions 整理为 LatentTrainingAux，保留原有梯度路径。"""
        return LatentTrainingAux(
            hidden,
            trace.current_assignment,
            torch.stack([s.entities.hidden for s in trace.posterior], 1),
            trace.observation_gate,
            conditions.support_attention,
            conditions.support_valid,
            trace.fresh,
        )


# ---- 供下一阶段读取的初态和条件，物理编译由调用方显式触发。----


@dataclass(frozen=True)
class DynamicState:
    """保存推演边界的 19 个刚体位姿和速度、控制器数值与掩码，顺序为 16 个实体、手掌、左指、右指。

    控制器的可用性、当刻是否实测、接口是否支持分开记录，便于区分预测值与传感器读数。
    """

    origin_ref: Tensor  # FP32 [B,19,3]，单位为米
    rotation_ref_from_body: Tensor  # FP32 [B,19,3,3]，从局部系到参考系的 SO(3) 旋转
    velocity_ref: Tensor  # FP32 [B,19,3]，原点速度，m/s
    omega_ref: Tensor  # FP32 [B,19,3]，空间角速度，rad/s
    controller: Tensor  # FP32 [B,38]，随时间变化的原生坐标，含锁存目标
    controller_valid: Tensor  # bool [B,38]，可用的实测值或预测值
    controller_observed: Tensor  # bool [B,38]，仅标记本边界实测的字段
    controller_supported: Tensor  # bool [B,38]，接口本身支持的字段


@dataclass(frozen=True)
class RootConditions:
    """保存每个决策根只推断一次的局部锚点、质心、逐物体条件、上下文、存在与拓扑分数和接口标签。

    各时间步和候选分支共享这些张量，仍保留梯度路径。拓扑分数描述结构关联，不表示实际发生了接触。
    """

    anchors_local: Tensor  # FP32 [B,19,6,3]，随刚体固定的局部点，单位为米
    com_offset_local: Tensor  # FP32 [B,19,3]，局部质心偏移估计，单位为米
    object_condition: Tensor  # [B,19,condition_width]，逐刚体交互与形状特征，默认 32 维
    context: Tensor  # [B,4,96]，决策根的交互信息
    existence_logits: Tensor  # [B,19]，存在性分数，与可见性和接触分开
    topology_logits: Tensor  # [B,19,19]，结构连接分数，不表示未来实际接触
    reference_frame: ReferenceFrame
    interface: RobotInterface


@dataclass(frozen=True)
class CompiledWorld:
    """将可随推演变化的初态 initial 和同一决策根共享的固定条件 fixed 作为物理编译结果交给下游。"""

    initial: DynamicState
    fixed: RootConditions


class PhysicsCompiler(nn.Module):
    """从 StructuredLatent 和接口常量生成 CompiledWorld。调用方在成形后显式执行这一步。

    编译时区分可用值和实测值，目前不维护跨时刻的接触记忆。
    """

    def __init__(self, condition_width: int = 32):
        """用正整数 condition_width 指定每个刚体的条件宽度，建立内容、局部锚点、存在性与结构关系预测层。"""
        super().__init__()
        if condition_width < 1:
            raise ValueError("Expected positive condition width")
        self.body = nn.Sequential(nn.Linear(78, 96), nn.SiLU())
        self.shape = nn.Linear(
            96, 18
        )  # 每个刚体六个局部三维锚点
        self.condition = nn.Linear(96, condition_width)
        self.exists = nn.Linear(96, 1)
        self.edge = nn.Linear(96, 32)

    def forward(self, latent: StructuredLatent) -> CompiledWorld:
        """校验 latent 为 FP32 的 [B,32,96] 结构化表征，关闭自动混合精度后编译为初态和可微固定条件。"""
        if latent.values.shape[1:] != (32, 96) or latent.values.dtype != torch.float32:
            raise ValueError("PhysicsCompiler needs a FP32 structured latent")
        with torch.autocast(device_type=latent.values.device.type, enabled=False):
            return self._compile(latent)

    def _compile(self, z: StructuredLatent) -> CompiledWorld:
        """解包 z 的控制器与 19 个刚体，恢复旋转矩阵，生成每个刚体的六个局部锚点、条件和对称拓扑分数。

        对 L3 使用固定手部锚点，关节位置与速度齐全时以工具位姿为基准重算部件运动学，
        缺失时保留估计。D293 沿用自身的部件字段。返回 CompiledWorld，初始可用位与实测位相同。
        """
        c = z.controller[:, :38]
        supported = physics.controller_mask(z.interface, c.device).expand_as(c)
        measured = (z.controller[:, 38:76] > 0.5) & supported
        bodies = torch.cat((z.entities.values, z.parts.values), 1)
        p = bodies[..., :18]
        h = self.body(bodies[..., 18:])
        anchors = self.shape(h).unflatten(-1, (6, 3))
        if z.interface != "D293_OSC":
            # 使用实测工具位姿对齐参考系，重算两指坐标、线速度与角速度。
            # 缺少关节状态的样本保留原有估计。
            m = 5 if z.interface == "L3_P" else 9
            ok = measured[:, :m].all(-1) & measured[:, 9 : 9 + m].all(-1)
            fk = physics.l3_parts(
                c[:, :m], c[:, 9 : 9 + m], z.interface, tcp=p[:, 16, :9]
            )
            parts = torch.where(ok[:, None, None], fk, p[:, 16:])
            p = torch.cat((p[:, :16], parts), 1)
            anchors = torch.cat(
                (anchors[:, :16], physics.l3_anchors(c).expand(len(c), -1, -1, -1)), 1
            )
        initial = DynamicState(
            p[..., :3],
            physics.rotation(p[..., 3:9]),
            p[..., 9:12],
            p[..., 12:15],
            c,
            measured,
            measured.clone(),
            supported,
        )
        a, b = self.edge(h).chunk(2, -1)
        score = (a @ b.transpose(-1, -2)) * 0.25
        # 结构边分数对称，后续配对掩码负责排除对角线。
        # 存在性与当前可见性门值分开计算。
        links = (score + score.transpose(-1, -2)) * 0.5
        present = torch.cat(
            [self.exists(h[:, :16]).squeeze(-1), c.new_full((len(c), 3), 20.0)], 1
        )
        fixed = RootConditions(
            anchors,
            p[..., 15:18],
            self.condition(h),
            z.context,
            present,
            links,
            z.reference_frame,
            z.interface,
        )
        return CompiledWorld(initial, fixed)
