"""EX-WM V9 单时刻解码器，负责场景读出、语言指称、离线标注和训练监督。设计见 DECODER_DESIGN.md。

从 Decoder 的两个入口开始阅读，二者最终都调用 _decode。
    当前观测 → latent_formation.StructuredLatent → Decoder.forward
             → 外部共享的 PhysicsCompiler → DecoderFrame 和根快照 RootSnapshot
    未来边界 → 预测器提供的外观与内容、已推进的 DynamicState、原根的 RootConditions
             → ForecastFrame → Decoder.decode_forecast，沿用原槽位和固定条件

一次调用只处理一个时刻。_canonical 从动态状态与根条件重建显式物理字段，
DecoderStem 将 32 行投影为共享特征。随后各分支按需读取同一份状态。
    GeometryReadout → 质心、速度、材料点 → RelationDecoder 计算有向几何与可选关系
    DecoderFeatures → SemanticDecoder 读出对象语义，按需预测 DINO 特征图
    DecoderFeatures + ViewLayout → SpatialDecoder → RGB、轴向深度、实例，标定只用于反投影
    SceneOutput + 可选 InstructionTokens → GoalGrounder → 角色、指称和期望关系
    DecoderOutput 同时保留场景和可选目标，同一场景可用 ground 重复查询不同指令。

前向路径不读原始图像、教师或标注。训练端用 RootMatcher 在根时刻建立一次绑定，
各分支沿用该绑定，由 DecoderLoss 对齐目标和掩码。导出端单独调用 CodeRenderer。
调度键只核对来源，不进入学习特征。模型、标定、文本嵌入与训练阶段由调用方管理。
运动学约定见 latent_physics.py，调用示例见 tests/test_decoder.py 和 tests/bench_decoder.py。

维度与单位
    B 为批大小，V 为请求视角数，H、W 为输出像素高宽，horizon 按控制步计。
    J=19 个刚体，顺序为 16 个环境槽、手掌、左指、右指。每个刚体有 A=6 个材料点。
    D 为解码隐藏宽度（默认 192），P 为像素特征宽度，Q 为角色数，L 为文本长度。
    参考系与隐表征一致，长度用米，位姿作用于列向量。有效位与数值分开，实测零值可以有效。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields, replace
from typing import Literal

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from . import latent_physics as physics
from .encoder import ROBOT_DIMS, D, ReferenceFrame, RobotInterface
from .latent_formation import (
    DynamicState,
    PhysicsCompiler,
    RootConditions,
    StructuredLatent,
)

# ---- 静态配置。改变词表顺序会改变检查点各输出通道的含义。----


@dataclass(frozen=True)
class DecoderConfig:
    """指定共享层、空间查询、像素头、语义词表、梯度开关和可选视觉标定，不改变输入的 32×96 布局。

    用 dataclasses.replace 切换单项配置做对照。空词表关闭相应分类头，缺标注的样本不提供负例。
    词表顺序决定权重各输出通道的含义，加载检查点时须保持一致。
    """

    width: int = D  # 共享投影后的行宽，默认 192。
    heads: int = 6  # 默认每个注意力头 32 维。
    query_layers: int = 1  # 空间查询读取共享记忆的次数
    pixel_mode: Literal["patch", "resize_conv"] = "patch"  # 直接展开图块或逐级上采样卷积
    rgb_backprop: bool = False  # 默认隔离 RGB 到上游的梯度，读出层仍可训练。
    local_mixing: bool = False  # 粗网格上的 3×3 逐通道卷积残差
    min_depth_m: float = 1e-4  # 输出轴深的下限，单位为米
    query_stride: int = 8  # 每格对应 8×8 像素，Hq=H/8，Wq=W/8。
    pixel_width: int = 64  # 上采样卷积输出宽度 P
    max_views: int = 2  # 相机角色总数，单视角请求也沿用原编号。
    stem_mode: Literal["linear", "mixed"] = "linear"  # 逐行投影或额外混合各行
    spatial_mode: Literal["linear", "query"] = "query"  # 记忆均值投影或逐格注意力
    rgb_mode: Literal["direct", "wan", "off"] = "direct"  # wan 预留，当前配置会拒绝
    depth_mode: Literal["axial", "log", "off"] = "axial"  # 轴深、对数轴深或关闭
    instances: Literal["off", "point_id", "dense"] = "off"  # 关闭、稀疏点归属或稠密分割
    visibility: bool = False  # 仅用于有独立整物体可见性标签的样本。
    descriptor_width: int = 16  # 像素和刚体查询做点积时的通道数 Dm
    object_width: int = 384  # 单个刚体的语义宽度 De，独立于空间语义宽度 Ds。
    # 冻结教师的 DINO 层号从 1 起算，使用归一化后的特征图。
    # 空元组关闭空间语义头。timm 已移除五个前缀词元。
    semantic_layers: tuple[int, ...] = (9, 12)
    semantic_fusion: Literal["concat", "mean"] = "concat"
    categories: tuple[str, ...] = ()  # 经核验的 C 种对象类别
    relation_labels: tuple[str, ...] = ()  # 为空时只输出解析几何关系。
    use_topology: bool = False  # 结构先验不代表已经发生接触。
    text_width: int = 512  # 外部文本嵌入宽度 Dt，不能直接传词表编号。
    goal_backprop: bool = False  # 开启后允许目标损失更新共享的场景特征路径。
    roles: tuple[str, ...] = ("target", "reference", "destination", "tool")
    operations: tuple[str, ...] = ()  # 指令中的操作动词，与实际执行结果分开。
    goal_predicates: tuple[str, ...] = ()  # 指令期望的关系，与场景现状分开。
    # 仅用训练折标定前八行视觉特征，不随当前小批次改变。
    # None 保留原有 state_dict 布局和读出方式。
    visual_rms: float | None = None

    def __post_init__(self) -> None:
        """在创建网络前检查本配置的尺寸、步幅、模式、梯度开关、取层顺序、词表唯一性及各分支依赖。

        拒绝未实现的 Wan RGB 模式、没有实例头的可见性请求和没有关系词表的拓扑输入。
        """
        sizes = (
            self.width,
            self.heads,
            self.query_layers,
            self.query_stride,
            self.pixel_width,
            self.descriptor_width,
            self.max_views,
            self.object_width,
            self.text_width,
        )
        if any(type(v) is not int or v < 1 for v in sizes) or self.width % self.heads:
            raise ValueError(
                "Expected positive dimensions and width divisible by heads"
            )
        if (
            type(self.query_stride) is not int
            or self.query_stride != 8
            or not math.isfinite(self.min_depth_m)
            or self.min_depth_m <= 0
        ):
            raise ValueError("Use stride 8 and a finite positive depth floor")
        if any(
            type(x) is not bool
            for x in (
                self.visibility,
                self.rgb_backprop,
                self.goal_backprop,
                self.local_mixing,
                self.use_topology,
            )
        ):
            raise ValueError("Use explicit Boolean ablation flags")
        if self.visibility and self.instances == "off":
            raise ValueError("Visibility requires an active instance head")
        if self.visual_rms is not None and (
            not math.isfinite(self.visual_rms) or self.visual_rms <= 0
        ):
            raise ValueError("Expected a finite positive visual RMS target")
        if self.use_topology and not self.relation_labels:
            raise ValueError("Topology needs named learned predicates")
        if self.rgb_mode == "wan":
            raise ValueError(
                "Wan RGB is a reserved experiment, no decoder weights registered"
            )
        for mode, choices in (
            (self.pixel_mode, ("patch", "resize_conv")),
            (self.instances, ("off", "point_id", "dense")),
            (self.stem_mode, ("linear", "mixed")),
            (self.spatial_mode, ("linear", "query")),
            (self.rgb_mode, ("direct", "wan", "off")),
            (self.depth_mode, ("axial", "log", "off")),
            (self.semantic_fusion, ("concat", "mean")),
        ):
            if mode not in choices:
                raise ValueError(f"Unknown mode {mode!r}. Expected one of {choices}")
        layers = self.semantic_layers
        if tuple(sorted(set(layers))) != layers or any(
            type(i) is not int or not 1 <= i <= 12 for i in layers
        ):
            raise ValueError("DINO layers must be strictly increasing in 1..12")
        if not self.roles:
            raise ValueError("At least one task role is required")
        for names in (
            self.categories,
            self.relation_labels,
            self.roles,
            self.operations,
            self.goal_predicates,
        ):
            if len(set(names)) != len(names) or any(not name.strip() for name in names):
                raise ValueError("Vocabulary entries must be unique and nonempty")

    @property
    def semantic_width(self) -> int:
        """由本配置的 semantic_layers 和 semantic_fusion 计算空间语义通道数 Ds。

        每层 384 维，默认拼接第 9、12 层得到 768 维，取均值时为 384 维，空层列表返回零。
        """
        count = len(self.semantic_layers)
        return 384 * (count if self.semantic_fusion == "concat" else int(count > 0))


# ---- 解码请求与来源。视角、文本和样本键分别传入，预测分支需绑定根快照。----


@dataclass(frozen=True)
class ViewLayout:
    """描述输出视角 view_ids 的顺序和像素高宽 height、width，无图像、位姿或可见性数据。

    解码入口支持 48×48 和 96×96。编号表示固定的物理相机角色，
    单独请求腕部相机也要保留它在原协议中的编号。
    """

    view_ids: tuple[int, ...]
    height: int
    width: int

    def __post_init__(self) -> None:
        """检查本次请求至少含一个视角，编号为互异的非负整数，高宽为正整数。具体可用分辨率由 _decode 检查。"""
        if not self.view_ids or len(set(self.view_ids)) != len(self.view_ids):
            raise ValueError("Request at least one view with distinct camera IDs")
        if any(type(v) is not int or v < 0 for v in self.view_ids):
            raise ValueError("View IDs must be nonnegative integers")
        if any(type(n) is not int or n < 1 for n in (self.height, self.width)):
            raise ValueError("Expected a positive output resolution")


@dataclass(frozen=True)
class ViewCalibration:
    """按 layout 的相机顺序提供内参、相机到参考系的位姿、各自有效位和位姿来源，用于深度反投影。

    调用方先把静态矩阵扩展到批次 B。若上游仅有联合标定位，两种有效位均沿用它。
    运动腕部相机在未来边界只能采用预测运动学或屏蔽该位姿，不能传入未来实测位姿或深度。
    """

    layout: ViewLayout
    reference_frame: ReferenceFrame  # 与隐表征一致，取 world 或 robot_base
    intrinsics: Tensor  # FP32 [B,V,3,3]，已按输出裁剪和缩放调整的内参
    intrinsics_valid: Tensor  # bool [B,V]，内参可信且可逆
    reference_from_camera: Tensor  # FP32 [B,V,4,4]，满足 X_ref = R @ X_cam + o
    pose_valid: Tensor  # bool [B,V]，该时刻的位姿可用性，独立于内参
    pose_source: Literal["observed", "static", "predicted"] = "observed"  # 未来只允许静态或预测来源


@dataclass(frozen=True)
class InstructionTokens:
    """封装外部语言模型生成的 values [B,L,Dt] 和有效位 valid [B,L]，不含对象编号、角色标签或像素。

    省略整个输入即可跳过目标读出。混合批次中没有有效词元的样本跳过注意力并标记 present=False。
    """

    values: Tensor  # float [B,L,Dt]，如冻结的 mT5 输出的上下文嵌入
    valid: Tensor  # bool [B,L]，True 对应真实指令词元


@dataclass(frozen=True)
class SampleKey:
    """由读取记录生成的样本身份，包含母样本、世界、根、分支、步数、接口、坐标系、视角、来源版本和命令摘要。

    解码与损失用它发现样本或标签错位。根时刻用 observed 分支，未来样本须带对应命令的摘要。
    """

    parent: str  # 独立母样本，损失按此分组
    world: int  # 同一母样本下的物理世界编号
    root: str  # 观测根标识，各候选分支共享
    branch: str  # 根记录使用 observed，未来记录用对应分支名
    horizon: int  # 从观测根开始计数的控制步数
    interface: RobotInterface
    reference_frame: ReferenceFrame
    view_ids: tuple[int, ...]  # 必须与请求的相机顺序一致，无图像时为空
    source_version: str  # 数据来源版本，参与根身份核对
    command_digest: str = ""  # 未来分支的命令摘要，根记录留空

    def __post_init__(self):
        """核对自身来源字段和预测步数，拒绝带未来命令的观测根，以及缺少分支或命令摘要的未来记录。"""
        if (
            not all((self.parent, self.root, self.branch, self.source_version))
            or self.horizon < 0
        ):
            raise ValueError("Incomplete sample identity")
        if self.horizon == 0:
            if self.branch != "observed" or self.command_digest:
                raise ValueError("An observed root has no future command")
        elif not self.command_digest or self.branch == "observed":
            raise ValueError(
                "Forecast needs an executed candidate key and command digest"
            )

    @property
    def lineage(self):
        """提取同根分支共享的母样本、世界、根、接口、参考系与版本元组，用于核对预测和根快照的来源。"""
        return (
            self.parent,
            self.world,
            self.root,
            self.interface,
            self.reference_frame,
            self.source_version,
        )


def _take(record, indices):
    """按非负批次索引 indices 同步选取数据类 record 中的张量和非空元组，返回新记录。

    允许重复索引，把同一观测根扩展到多个候选分支。其他字段原样保留。
    """
    if not indices or any(type(i) is not int or i < 0 for i in indices):
        raise ValueError("Expected non-negative batch indices")
    changes = {}
    for f in fields(record):
        item = getattr(record, f.name)
        if isinstance(item, Tensor):
            changes[f.name] = item[list(indices)]
        elif isinstance(item, tuple) and item:
            changes[f.name] = tuple(item[i] for i in indices)
    return replace(record, **changes)


@dataclass(frozen=True)
class RootSnapshot:
    """将根条件 fixed 与原始观测键 keys 绑定，保留计算图，供预测分支核对来源和共享物理条件。"""

    fixed: RootConditions
    keys: tuple[SampleKey, ...]

    def select(self, indices: list[int]) -> RootSnapshot:
        """按候选批次的 indices 同步扩展固定条件和根键，返回对应的 RootSnapshot。"""
        return RootSnapshot(
            _take(self.fixed, indices), tuple(self.keys[i] for i in indices)
        )


@dataclass(frozen=True)
class DecoderFrame:
    """以根槽位顺序组合本时刻 latent、动态状态 state、固定条件 fixed 和控制步数 horizon。

    零步使用物理编译器的结果。未来步通过 ForecastFrame 提供已推进状态，清除实测标记并沿用原根条件。
    重新编译未来行会错误重设观测标记和根几何。
    """

    latent: StructuredLatent  # FP32 [B,32,96]，另带机器人接口和参考系标签
    state: DynamicState  # 刚体 [B,J,...]、控制器 [B,38] 和三组掩码
    fixed: RootConditions  # 根时刻固定的局部锚点、质心偏移和条件
    horizon: int  # 观测根取零，预测取正整数，单位为控制步


@dataclass(frozen=True)
class ForecastFrame(DecoderFrame):
    """预测器向解码器提交的单个未来边界。在 DecoderFrame 基础上携带根快照、分支键和可选旋转有效位。"""

    snapshot: RootSnapshot
    keys: tuple[SampleKey, ...]
    # 可选的预测器旋转归一化前有效位，不能用教师标签代替。
    rotation_ok: Tensor | None = None  # bool [B,19]

    def __post_init__(self) -> None:
        """检查 fixed 与快照引用同一对象，键的根来源和正步数一致，并核对表征布局、接口、参考系和实测位。

        预测值可以有效，未来控制器字段不得被标记为刚刚实测。
        """
        if (
            self.fixed is not self.snapshot.fixed
            or not self.keys
            or (
                tuple(k.lineage for k in self.keys)
                != tuple(k.lineage for k in self.snapshot.keys)
            )
        ):
            raise ValueError("Forecast root provenance mismatch")
        if any(k.horizon != self.horizon for k in self.keys) or any(
            k.horizon for k in self.snapshot.keys
        ):
            raise ValueError("Inconsistent forecast boundary")
        if type(self.horizon) is not int or self.horizon <= 0:
            raise ValueError("A forecast requires a positive control horizon")
        z = self.latent.values
        if z.ndim != 3 or z.shape[1:] != (32, 96) or z.dtype != torch.float32:
            raise ValueError("Future appearance and content require FP32 [B,32,96]")
        if self.state.origin_ref.shape != (z.shape[0], 19, 3) or (
            self.fixed.anchors_local.shape != (z.shape[0], 19, 6, 3)
        ):
            raise ValueError("Future body layout does not match the supplied batch")
        if self.state.controller_observed.any():
            raise ValueError("A forecast cannot claim controller measurements")
        if self.latent.interface != self.fixed.interface or (
            self.latent.reference_frame != self.fixed.reference_frame
        ):
            raise ValueError("Forecast and fixed root must share interface and frame")


# ---- 同一边界的共享特征与物理读出。----


@dataclass(frozen=True)
class GeometryOutput:
    """封装动态状态、根条件以及参考系中的质心、速度、材料点和各自的可计算掩码。

    控制器的 supported、valid、observed 三组 [B,38] 位分别表示接口能力、当前可用性和实测来源。
    存在分数保存在 fixed 中，不能用来判定当前相机是否看见物体。
    """

    state: DynamicState  # 刚体原点、局部到参考系的旋转、原点速度和空间角速度
    fixed: RootConditions  # 局部锚点 [B,J,A,3] 和局部质心偏移 [B,J,3]
    com_ref: Tensor  # FP32 [B,J,3]，原点 + R @ 局部质心偏移，单位为米
    com_velocity_ref: Tensor  # FP32 [B,J,3]，原点速度 + ω × (R @ 偏移)，m/s
    material_points_ref: Tensor  # FP32 [B,J,A,3]，刚体固定点，不代表发生接触
    rotation_valid: Tensor  # bool [B,J]，排除退化的六维旋转
    anchor_valid: Tensor  # bool [B,J,A]，表示数值可计算，与标签是否存在分开
    position_valid: Tensor  # bool [B,J]，可计算质心
    velocity_valid: Tensor  # bool [B,J]，当前边界可计算质心速度


@dataclass(frozen=True)
class DecoderFeatures:
    """保存同一边界的 32 行投影记忆 memory 和按编译器顺序提取的 19 行刚体特征 bodies。"""

    memory: Tensor  # [B,32,D]，按原始存储顺序投影的全部行
    bodies: Tensor  # [B,J,D]，环境行 8:24 加机器人部件行 25:28


@dataclass(frozen=True)
class SpatialFeatures:
    """保存输出布局 layout、各相机的低分辨率查询网格 grid，以及按需上采样的像素特征 pixels。"""

    layout: ViewLayout
    grid: Tensor  # [B,V,D,Hq,Wq]，上采样前的查询网格
    pixels: Tensor | None = None  # [B,V,P,H,W]，仅 resize_conv 模式按需生成


@dataclass(frozen=True)
class Pointmaps:
    """保存预测轴深反投影得到的相机系和参考系三维坐标，掩码分别表示两种坐标能否计算，与标签覆盖率独立。"""

    xyz_camera: Tensor  # FP32 [B,V,3,H,W]，轴向右、下、前，z 等于轴深
    xyz_ref: Tensor  # FP32 [B,V,3,H,W]，参考系坐标，单位为米
    camera_valid: Tensor  # bool [B,V,1,H,W]，内参有效且预测深度有限为正
    ref_valid: Tensor  # bool [B,V,1,H,W]，相机点和当前位姿都可用


@dataclass(frozen=True)
class Instances:
    """组合刚体查询、像素描述子与可选稠密掩码和可见性分数。只有稠密模式包含背景通道并支持区域读出。"""

    mask_logits: Tensor | None  # [B,V,20,H,W]，仅稠密模式输出
    visible_logits: Tensor | None  # [B,V,19]，需要独立标签监督
    queries: Tensor  # [B,19 或 20,Dm]，已按点积所需尺度缩放
    descriptors: Tensor  # [B,V,Dm,H,W]，前向无需教师点坐标


@dataclass(frozen=True)
class ViewOutput:
    """按同一 layout 组织干净 RGB、轴向深度、三维点图和实例输出，未请求或无法生成的分支为 None。"""

    layout: ViewLayout
    rgb: Tensor | None  # float [B,V,3,H,W]，范围 [0,1]，标注前的干净图像
    depth_m: Tensor | None  # FP32 [B,V,1,H,W]，正轴深，单位为米，沿光轴测量
    points: Pointmaps | None  # 同时有深度和标定时才计算
    instances: Instances | None  # 实例分支关闭时为 None


@dataclass(frozen=True)
class Semantics:
    """汇集逐刚体语义向量、可选类别分数和预测的 6×6 空间语义特征，供不同粒度的监督分别使用。"""

    body_features: Tensor  # [B,J,De]，单位化之前的语义嵌入
    category_logits: Tensor | None  # [B,J,C]，无类别词表时为 None
    patch_features: Tensor | None  # [B,V,Ds,6,6]，不带前缀，未请求视角时为 None


@dataclass(frozen=True)
class Relations:
    """保存以刚体 i 的局部坐标系描述 j 的有向关系，包括相对位姿、速度、分项有效位与可选谓词分数。"""

    relative_xyz: Tensor  # FP32 [B,J,J,3]，R_i.T @ (com_j - com_i)，单位为米
    relative_rotation: Tensor  # FP32 [B,J,J,3,3]，R_i.T @ R_j
    relative_velocity: Tensor  # FP32 [B,J,J,3]，包含旋转参考系修正，m/s
    pair_valid: Tensor  # bool [B,J,J]，只标记非对角位置的数值可用性
    predicate_logits: Tensor | None  # [B,J,J,R]，各学习型关系独立打分
    rotation_valid: Tensor  # bool [B,J,J]，相对旋转可用
    velocity_valid: Tensor  # bool [B,J,J]，旋转参考系下的速度可用


@dataclass(frozen=True)
class SceneOutput:
    """保存一个边界的几何、共享特征、语义、关系和可选图像，以及样本来源和根快照。

    所有刚体字段沿用根槽位顺序，生成场景时不读取语言。可复用场景处理多条指令。
    """

    horizon: int
    geometry: GeometryOutput
    features: DecoderFeatures  # 同一计算图内可复用，参数更新后需重新计算
    semantics: Semantics
    relations: Relations
    views: ViewOutput | None  # 只读对象时为 None
    keys: tuple[SampleKey, ...]  # 仅无标签推理可省略
    snapshot: RootSnapshot  # 未来各步沿用原根快照


@dataclass(frozen=True)
class GoalOutput:
    """记录指令是否存在、角色特征、单选或集合指称、操作类型与期望关系。这些结果描述请求，不能证明任务已完成。"""

    present: Tensor  # bool [B]，该样本至少有一个有效词元
    role_features: Tensor  # [B,Q,D]，按任务调节的角色查询，可交给后续策略
    role_logits: Tensor  # [B,Q,5]，依次为未使用、单选、集合、明确为空、有歧义
    reference_logits: Tensor  # [B,Q,17]，单选的 16 个实体和索引为 16 的空类
    member_logits: Tensor  # [B,Q,16]，集合角色逐实体判断成员资格
    operation_logits: Tensor | None  # [B,操作词数]，指令动词
    predicate_logits: Tensor | None  # [B,期望谓词数]，目标关系


@dataclass(frozen=True)
class DecoderOutput:
    """解码的统一返回值。scene 总是存在，只有提供指令时才生成 goal，批内缺指令的样本另看 goal.present。"""

    scene: SceneOutput
    goal: GoalOutput | None  # 没有指令时为 None


# ---- 数值计算。教师目标和调度元数据不进入可学习路径。----


class _DecoderBlock(nn.Module):
    """各解码子模块的共同基类，保存同一份只读 DecoderConfig。"""

    def __init__(self, config: DecoderConfig) -> None:
        """初始化 PyTorch 模块并保存传入的 config，供子类配置网络和分支。"""
        super().__init__()
        self.config = config


def _tensor(x, shape, kind=None):
    """严格比较张量 x 与 shape，指定 kind 时同时核对数据类型。尺寸或类型不符就报错，防止静默广播。"""
    if x.shape != shape or (kind is not None and x.dtype != kind):
        raise ValueError(f"Expected {shape} {kind}, got {tuple(x.shape)} {x.dtype}")


def _ordinary(x: Tensor) -> Tensor:
    """若 x 是推理模式产生的张量且当前已退出该模式，克隆为可用于反传的普通张量，否则保留原张量及计算图。"""
    return (
        x.clone() if x.is_inference() and not torch.is_inference_mode_enabled() else x
    )


def _proper(r):
    """检查 r [...,3,3] 的列正交性及右手方向，返回逐矩阵布尔掩码，排除镜像变换。"""
    eye = torch.eye(3, device=r.device)
    return ((r.transpose(-1, -2) @ r - eye).abs().amax((-2, -1)) < 1e-4) & (
        (torch.linalg.cross(r[..., 0], r[..., 1]) - r[..., 2]).abs().amax(-1) < 1e-4
    )


def _check_state(frame):
    """验证 frame 的隐表征、刚体、锚点和控制器张量布局，并按接口逐字段核对支持、可用及实测标记。

    拒绝将不支持或非有限的数值标为可用，未来边界不允许出现实测位。
    """
    s = frame.state
    z = frame.latent
    b = len(z.values)
    _tensor(z.values, (b, 32, 96), torch.float32)
    if z.interface not in ROBOT_DIMS or z.reference_frame not in (
        "world",
        "robot_base",
    ):
        raise ValueError("Unknown robot or frame")
    for x in (s.origin_ref, s.velocity_ref, s.omega_ref, frame.fixed.com_offset_local):
        _tensor(x, (b, 19, 3), torch.float32)
    _tensor(s.rotation_ref_from_body, (b, 19, 3, 3), torch.float32)
    _tensor(frame.fixed.anchors_local, (b, 19, 6, 3), torch.float32)
    _tensor(s.controller, (b, 38), torch.float32)
    for m in (s.controller_valid, s.controller_supported, s.controller_observed):
        _tensor(m, (b, 38), torch.bool)
    expected = physics.controller_mask(z.interface, s.controller.device)
    bad = (
        (s.controller_supported != expected)
        | (s.controller_observed & ~s.controller_valid)
        | (s.controller_valid & (~s.controller_supported | ~s.controller.isfinite()))
    )
    if bad.any() or (frame.horizon and s.controller_observed.any()):
        raise ValueError("Invalid controller provenance or unsupported value")


class GeometryReadout(_DecoderBlock):
    """直接从 DecoderFrame 的刚体运动和局部固定几何计算参考系质心、线速度、材料点及其有效位，无学习参数。"""

    def forward(self, frame: DecoderFrame) -> GeometryOutput:
        """检查 frame 的旋转和状态，应用旋转与平移得到质心及材料点，给原点速度加上自转项得到质心速度。

        根时刻再查原始六维旋转是否退化，未来时刻可叠加预测器的 rotation_ok。
        机器人速度还要求相应关节速度可用。返回 GeometryOutput，分别标出可用的几何量。
        """
        _check_state(frame)
        s, f = frame.state, frame.fixed
        r = s.rotation_ref_from_body
        ok = _proper(r)
        if isinstance(frame, ForecastFrame):
            if frame.rotation_ok is not None:
                _tensor(frame.rotation_ok, ok.shape, torch.bool)
                ok = ok & frame.rotation_ok
        else:
            raw = torch.cat(
                (frame.latent.entities.values, frame.latent.parts.values), 1
            )
            a, b = raw[..., 3:9].chunk(2, -1)
            u = F.normalize(a, dim=-1, eps=1e-6)
            residual = b - (u * b).sum(-1, keepdim=True) * u
            cols = (a.square().sum(-1) > 1e-12) & (residual.square().sum(-1) > 1e-12)
            if f.interface != "D293_OSC":
                m = 5 if f.interface == "L3_P" else 9
                fk = s.controller_valid[:, :m].all(-1) & s.controller_valid[
                    :, 9 : 9 + m
                ].all(-1)
                # 正向运动学从工具位姿重算两指，因此检查工具旋转的原始两列。
                cols = torch.cat(
                    (
                        cols[:, :17],
                        torch.where(fk[:, None], cols[:, 16:17], cols[:, 17:]),
                    ),
                    1,
                )
            ok = ok & cols
        offset = (r @ f.com_offset_local.unsqueeze(-1)).squeeze(-1)
        com = s.origin_ref + offset
        velocity = s.velocity_ref + torch.linalg.cross(s.omega_ref, offset)
        anchors = s.origin_ref[:, :, None] + f.anchors_local @ r.transpose(-1, -2)
        pos_ok = ok & com.isfinite().all(-1)
        vel_ok = pos_ok & velocity.isfinite().all(-1)
        # D293 的工具位姿和带符号的手指位置都不能提供关节速度 dq。
        m = {"L3_P": 5, "L3_R1": 9, "D293_OSC": 9}[f.interface]
        robot_speed = s.controller_valid[:, 9 : 9 + m].all(-1)
        vel_ok = torch.cat((vel_ok[:, :16], vel_ok[:, 16:] & robot_speed[:, None]), 1)
        anchor_ok = ok[:, :, None] & anchors.isfinite().all(-1)
        return GeometryOutput(
            s, f, com, velocity, anchors, ok, anchor_ok, pos_ok, vel_ok
        )


def _canonical(frame: DecoderFrame) -> Tensor:
    """将 frame 重新组装为 [B,32,96]。外观和自由内容取自 latent，位姿、速度及控制器取自 state，
    局部质心偏移与上下文取自 fixed。清空无效控制器字段并检查有限性，防止旧显式字段覆盖推进结果。
    """
    z, s, f = frame.latent, frame.state, frame.fixed
    content = torch.cat((z.entities.values, z.parts.values), 1)[..., 18:]
    body = torch.cat(
        (
            s.origin_ref,
            physics.columns(s.rotation_ref_from_body),
            s.velocity_ref,
            s.omega_ref,
            f.com_offset_local,
            content,
        ),
        -1,
    )
    ctrl = torch.cat(
        (
            s.controller.masked_fill(~s.controller_valid, 0),
            s.controller_valid.float(),
            z.controller[:, 76:],
        ),
        -1,
    )
    rows = torch.cat(
        (z.visual, body[:, :16], ctrl[:, None], body[:, 16:], f.context), 1
    )
    if not rows.isfinite().all():
        raise ValueError("Nonfinite canonical rows")
    return _ordinary(rows)


class DecoderStem(_DecoderBlock):
    """从单个边界构造共享行特征，融合行角色和机器人接口、参考系信息。16 个环境槽共用同一角色嵌入。"""

    def __init__(self, config):
        """按 config 创建 96 维输入投影、17 种行角色、6 种接口与参考系组合的嵌入和可选行间注意力。

        仅开启 visual_rms 时注册视觉中心和增益缓冲区，保持未标定模型的检查点布局。
        """
        super().__init__(config)
        d = config.width
        self.proj = nn.Linear(96, d)
        self.role = nn.Embedding(17, d)
        self.domain = nn.Embedding(6, d)
        self.register_buffer(
            "row_ids",
            torch.tensor([*range(8), *([8] * 16), *range(9, 17)]),
            persistent=False,
        )
        self.mix = _CrossBlock(d, config.heads) if config.stem_mode == "mixed" else None
        self.norm = nn.LayerNorm(d)
        # 只有启用标定的检查点包含这些常量，每组接口与参考系各占一项。
        # 初始增益为零，表示该域尚未完成标定。
        if config.visual_rms is not None:
            self.register_buffer("visual_center", torch.zeros(6, 8, 96))
            self.register_buffer("visual_gain", torch.zeros(6))

    @staticmethod
    def _domain(interface: RobotInterface, reference_frame: ReferenceFrame) -> int:
        """由机器人接口 interface 在 ROBOT_DIMS 中的顺序和 reference_frame 编出 0 至 5 的域索引。"""
        if interface not in ROBOT_DIMS or reference_frame not in (
            "world",
            "robot_base",
        ):
            raise ValueError("Unknown calibration domain")
        return 2 * tuple(ROBOT_DIMS).index(interface) + int(
            reference_frame == "robot_base"
        )

    @torch.no_grad()
    def fit_visual(self, z: StructuredLatent, *, parent_ids: tuple[str, ...]) -> float:
        """用训练折根表征 z 和互异的母样本编号 parent_ids，估计本域前八行的 [8,96] 均值及一个标量增益。

        在冻结上游后，每个域仅拟合一次，至少需要两个独立母样本。增益限制在 [1,100] 并作为浮点数返回。
        中心与增益写入检查点缓冲区，跨批次和分支复用，编号仅参与去重检查。
        """
        if self.config.visual_rms is None:
            raise ValueError("Enable visual_rms before fitting")
        if not self.training:
            raise ValueError("Cannot refit calibration during evaluation")
        index = self._domain(z.interface, z.reference_frame)
        if self.visual_gain[index] != 0:
            raise ValueError(
                "Domain already calibrated. Start a fresh fit for new weights"
            )
        if (
            len(parent_ids) < 2
            or len(set(parent_ids)) != len(parent_ids)
            or not all(parent_ids)
        ):
            raise ValueError("Use at least two distinct training parents")
        _tensor(z.values, (len(parent_ids), 32, 96), torch.float32)
        v = z.visual
        center = v.mean(0)
        rms = (v - center).square().mean().sqrt()
        if not torch.isfinite(rms) or rms <= 1e-8:
            raise ValueError("No reliable variation in training visual rows")
        gain = (self.config.visual_rms / rms).clamp(1, 100)
        self.visual_center[index].copy_(center)
        self.visual_gain[index].copy_(gain)
        return float(gain)

    def forward(self, frame: DecoderFrame, *, detach: bool = False) -> DecoderFeatures:
        """将 frame 重排为规范行，按需标定视觉行，再投影、叠加角色与域嵌入，返回 DecoderFeatures。

        detach 为真时在可训练投影之前截断输入梯度，读出网络自身仍可学习。
        """
        x = _canonical(frame)
        if detach:
            x = x.detach()
        idx = self._domain(frame.fixed.interface, frame.fixed.reference_frame)
        if self.config.visual_rms is not None:
            gain = self.visual_gain[idx]
            if not (1 <= gain <= 100):
                raise ValueError("Missing visual calibration for this domain")
            center = self.visual_center[idx]
            # 只放大视觉行相对均值的偏差，保持原始表征、米制坐标和控制器位不变。
            x = torch.cat((center + gain * (x[:, :8] - center), x[:, 8:]), 1)
        m = self.proj(x) + self.role(self.row_ids) + self.domain.weight[idx]
        m = self.norm(self.mix(m, m) if self.mix is not None else m)
        return DecoderFeatures(m, torch.cat((m[:, 8:24], m[:, 25:28]), 1))


class _CrossBlock(nn.Module):
    """让查询序列从共享记忆中读取信息。既可混合场景行，也用于空间、语言和实体查询。"""

    def __init__(self, d, heads):
        """按特征宽度 d 和头数 heads 创建多头注意力与中间宽度为 4*d 的前馈网络，关闭随机丢弃。"""
        super().__init__()
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.norm = nn.LayerNorm(d)
        self.ff = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d)
        )

    def forward(self, q, m, mask=None):
        """用 q [B,N,D] 查询 m [B,K,D]，可选 mask [B,K] 为真处忽略该记忆行。

        在注意力和前馈网络后分别加入残差，返回与 q 同形的张量。
        """
        # 本机 CPU 融合注意力缺少前向自动微分支持。检测到携带切向量的输入时
        # 才显式计算注意力权重，让雅可比向量积检查可以执行。
        # 普通调用保留快速路径，不改变进程级后端设置。
        dual = any(
            torch.autograd.forward_ad.unpack_dual(x).tangent is not None for x in (q, m)
        )
        q = (
            q
            + self.attn(self.norm(q), m, m, key_padding_mask=mask, need_weights=dual)[0]
        )
        return q + self.ff(q)


# ---- 空间解码。先构造各相机的查询网格，再按需生成 RGB、深度、三维点和实例。----


class SpatialDecoder(_DecoderBlock):
    """用相机角色和二维格心的傅里叶编码查询 32 行共享记忆，产生逐视角粗网格和可选像素特征。"""

    def __init__(self, config):
        """按 config 选择线性汇聚或多层交叉注意力，可加逐通道局部卷积。

        仅当 resize_conv 模式需要 RGB 或深度输出时，构建三级二倍上采样网络。
        """
        super().__init__(config)
        d = config.width
        self.view = nn.Embedding(config.max_views, d)
        self.pos = nn.Linear(18, d)
        self.blocks = (
            nn.ModuleList(
                _CrossBlock(d, config.heads) for _ in range(config.query_layers)
            )
            if config.spatial_mode == "query"
            else nn.ModuleList()
        )
        self.linear = nn.Linear(d, d) if config.spatial_mode == "linear" else None
        self.local = (
            nn.Conv2d(d, d, 3, padding=1, groups=d, bias=False)
            if config.local_mixing
            else None
        )
        self.up = None
        if config.pixel_mode == "resize_conv" and (
            config.rgb_mode != "off" or config.depth_mode != "off"
        ):
            layers = []
            for a, b in ((d, 128), (128, 96), (96, config.pixel_width)):
                layers.extend(
                    [
                        nn.Upsample(
                            scale_factor=2, mode="bilinear", align_corners=False
                        ),
                        nn.Conv2d(a, b, 3, padding=1),
                        nn.GroupNorm(math.gcd(8, b), b),
                        nn.SiLU(),
                    ]
                )
            self.up = nn.Sequential(*layers)

    def forward(self, features: DecoderFeatures, views: ViewLayout) -> SpatialFeatures:
        """根据 views 的相机编号和分辨率创建查询，从 features.memory 读取各格内容。

        返回 SpatialFeatures，grid 为 [B,V,D,H/8,W/8]。patch 模式直接由各头展开图块，
        resize_conv 模式可另生成 [B,V,P,H,W] 的共享像素特征。
        """
        m = features.memory
        b, _, d = m.shape
        h, w = views.height // 8, views.width // 8
        ids = torch.tensor(views.view_ids, device=m.device)
        y, x = torch.meshgrid(
            (torch.arange(h, device=m.device) + 0.5) * 2 / h - 1,
            (torch.arange(w, device=m.device) + 0.5) * 2 / w - 1,
            indexing="ij",
        )
        xy = torch.stack((x, y), -1).reshape(-1, 2)
        phase = (xy[..., None] * xy.new_tensor([1.0, 2.0, 4.0, 8.0]) * math.pi).flatten(
            1
        )
        # 每格 18 维位置特征来自 (x,y) 和两轴各四组正弦、余弦。
        pos = self.pos(torch.cat((xy, phase.sin(), phase.cos()), 1))
        # 视角与格子合并在查询轴上，共用一份记忆，输出时再拆回 B、V。
        q = (self.view(ids)[:, None] + pos).flatten(0, 1).expand(b, -1, -1)
        if self.linear is not None:
            q = q + self.linear(m.mean(1, keepdim=True))
        for block in self.blocks:
            q = block(q, m)
        g = q.reshape(b * len(ids), h, w, d).permute(0, 3, 1, 2)
        if self.local is not None:
            g = g + self.local(g)
        pixels = None if self.up is None else self.up(g).unflatten(0, (b, len(ids)))
        return SpatialFeatures(views, g.unflatten(0, (b, len(ids))), pixels)


def unpack_patches(logits: Tensor, channels: int) -> Tensor:
    """将 logits [B,V,channels*64,h,w] 按 (通道,块内行,块内列) 展开成 [B,V,channels,8h,8w]。

    channels 是目标图像通道数，输入通道排列与按 (行,列,通道) 展平的 MAE 图块不同。
    """
    b, v, p, _, _ = logits.shape
    if p != channels * 64:
        raise ValueError("Invalid 8x8 patch channels")
    return F.pixel_shuffle(logits.flatten(0, 1), 8).unflatten(0, (b, v))


class _ImageHead(_DecoderBlock):
    """从粗网格直接预测每格 8×8 像素，或对已上采样的特征做逐像素投影，供 RGB 和深度共用。"""

    def __init__(self, config, channels):
        """按 config.pixel_mode 和目标通道数 channels 决定 1×1 卷积的输入输出宽度，所有视角共享权重。"""
        super().__init__(config)
        self.channels = channels
        self.patch = config.pixel_mode == "patch"
        self.proj = nn.Conv2d(
            config.width if self.patch else config.pixel_width,
            channels * (64 if self.patch else 1),
            1,
        )

    def logits(self, spatial, *, fp32=False):
        """读取 spatial 的粗网格或像素特征，投影并按需展开图块，返回激活前的 [B,V,C,H,W]。

        fp32 为真时将投影输入转为单精度，深度分支用它保留数值精度。
        """
        x = spatial.grid if self.patch else spatial.pixels
        y = self.proj(x.flatten(0, 1).float() if fp32 else x.flatten(0, 1))
        y = y.unflatten(0, x.shape[:2])
        return unpack_patches(y, self.channels) if self.patch else y


class RGBDecoder(_ImageHead):
    """将空间特征解码为不含框、文字或目标高亮的三通道 RGB 图。"""

    def __init__(self, config):
        """按 config 指定的像素生成模式建立三通道图像头。"""
        super().__init__(config, 3)

    def forward(self, spatial: SpatialFeatures) -> Tensor:
        """将 spatial 的三通道读出经 sigmoid 映射到 [0,1]，返回 [B,V,3,H,W]，与 uint8 标签除以 255 后对齐。"""
        return self.logits(spatial).sigmoid()


class DepthDecoder(_ImageHead):
    """将空间特征解码为正的轴向深度，单位为米。"""

    def __init__(self, config):
        """按 config 的像素模式建立单通道读出，深度变换和下限在前向时应用。"""
        super().__init__(config, 1)

    def forward(self, spatial: SpatialFeatures) -> Tensor:
        """用 FP32 将 spatial 投影为单通道，按配置取 softplus 或截断后取指数，再加最小深度。

        两种参数化都返回米制轴深 [B,V,1,H,W]，供点图反投影和深度损失使用。
        """
        with torch.autocast(device_type=spatial.grid.device.type, enabled=False):
            l = self.logits(spatial, fp32=True)
            return self.config.min_depth_m + (
                l.clamp(-20, 15).exp()
                if self.config.depth_mode == "log"
                else F.softplus(l)
            )


class PointmapProjector(_DecoderBlock):
    """利用指定输出网格的相机标定，将预测轴深还原为相机系和参考系的逐像素三维点。"""

    def forward(self, depth_m: Tensor, calibration: ViewCalibration) -> Pointmaps:
        """输入 depth_m [B,V,1,H,W] 和同序 calibration，以整数像素中心构造针孔射线，乘轴向深度得到相机点。

        内参有效且深度有限为正时可计算相机点，位姿也有效时再变换到参考系。
        返回 Pointmaps，分别保留有效位，平移后再次清零无效点。
        """
        c = calibration
        b, v, _, h, w = depth_m.shape
        _tensor(
            depth_m,
            (b, len(c.layout.view_ids), 1, c.layout.height, c.layout.width),
            torch.float32,
        )
        _tensor(c.intrinsics, (b, v, 3, 3), torch.float32)
        _tensor(c.reference_from_camera, (b, v, 4, 4), torch.float32)
        for valid in (c.intrinsics_valid, c.pose_valid):
            _tensor(valid, (b, v), torch.bool)
        with torch.autocast(device_type=depth_m.device.type, enabled=False):
            k = c.intrinsics
            t = c.reference_from_camera
            dev = k.device
            eye = torch.eye(3, device=dev)
            # 仅支持针孔内参。显式构造伴随矩阵求逆，避免 MPS 线性代数算子回退。
            good = (
                c.intrinsics_valid
                & k.isfinite().all((-2, -1))
                & ((k[..., 2, :] - eye[2]).abs().amax(-1) < 1e-6)
            )
            k = torch.where(good[..., None, None], k, eye)
            a, r, s = k.unbind(-2)
            adj = torch.stack(
                (
                    torch.linalg.cross(r, s),
                    torch.linalg.cross(s, a),
                    torch.linalg.cross(a, r),
                ),
                -1,
            )
            det = (a * adj[..., 0]).sum(-1)
            good = good & (det.abs() > 1e-8) & det.isfinite()
            inv = adj / det.masked_fill(~good, 1)[..., None, None]
            y, x = torch.meshgrid(
                torch.arange(h, device=dev), torch.arange(w, device=dev), indexing="ij"
            )
            p = torch.stack((x, y, torch.ones_like(x))).float().flatten(1)
            valid = good[..., None, None, None] & depth_m.isfinite() & (depth_m > 0)
            cam = (inv @ p).unflatten(-1, (h, w)) * depth_m.masked_fill(~valid, 0.0)
            valid = valid & cam.isfinite().all(2, keepdim=True)
            cam = cam.masked_fill(~valid, 0.0)
            pose = (
                c.pose_valid
                & t.isfinite().all((-2, -1))
                & _proper(t[..., :3, :3])
                & ((t[..., 3, :] - t.new_tensor([0, 0, 0, 1])).abs().amax(-1) < 1e-5)
            )
            t = torch.where(pose[..., None, None], t, torch.eye(4, device=dev))
            # 只有外参有效才能放入参考系。即使位姿缺失，相机系点仍可独立使用。
            ref = (t[..., :3, :3] @ cam.flatten(-2) + t[..., :3, 3:]).unflatten(
                -1, (h, w)
            )
            placed = (
                valid
                & pose[..., None, None, None]
                & ref.isfinite().all(2, keepdim=True)
            )
            return Pointmaps(cam, ref.masked_fill(~placed, 0.0), valid, placed)


class InstanceDecoder(_DecoderBlock):
    """从刚体特征和图像网格读出实例信息。稀疏模式只提供点归属计算所需特征，稠密模式另建背景类。"""

    def __init__(self, config):
        """根据 config 创建低维刚体查询与像素描述子投影，按需启用背景查询和独立的整物体可见性头。"""
        super().__init__(config)
        d = config.descriptor_width
        self.query = nn.Linear(config.width, d)
        self.desc = nn.Conv2d(config.width, d * 64, 1)
        self.bg = (
            nn.Parameter(torch.zeros(1, 1, d)) if config.instances == "dense" else None
        )
        self.visible = (
            nn.Linear(config.width, config.width) if config.visibility else None
        )

    def forward(self, bodies: Tensor, spatial: SpatialFeatures) -> Instances:
        """把 bodies [B,19,D] 投影为缩放后的查询，把 spatial.grid 展开为逐像素描述子，返回 Instances。

        dense 模式计算 19 个刚体加背景的逐像素分数。point_id 模式把标注坐标的采样留给损失端。
        """
        g = spatial.grid
        b, v = g.shape[:2]
        desc = unpack_patches(
            self.desc(g.flatten(0, 1)).unflatten(0, (b, v)),
            self.config.descriptor_width,
        )
        q = self.query(bodies)
        if self.bg is not None:
            q = torch.cat((q, self.bg.expand(b, -1, -1)), 1)
        q = q / math.sqrt(q.shape[-1])
        logits = None if self.bg is None else torch.einsum("bkd,bvdhw->bvkhw", q, desc)
        vis = None
        if self.visible is not None:
            vis = torch.einsum(
                "bjd,bvd->bvj", self.visible(bodies), g.mean((-1, -2))
            ) / math.sqrt(bodies.shape[-1])
        return Instances(logits, vis, q, desc)


# ---- 对象语义、场景关系与语言指称。只有 GoalGrounder 接收指令。----


class SemanticDecoder(_DecoderBlock):
    """独立预测对象语义、可选类别和空间语义特征。冻结教师及目标图由调用方提供给损失端。"""

    def __init__(self, config):
        """按 config.object_width 构建刚体投影，根据类别词表和所选 DINO 层决定是否创建两个附加读出头。"""
        super().__init__(config)
        self.body = nn.Linear(config.width, config.object_width)
        self.category = (
            nn.Linear(config.object_width, len(config.categories))
            if config.categories
            else None
        )
        self.patch = (
            nn.Conv2d(config.width, config.semantic_width, 1)
            if config.semantic_width
            else None
        )

    def forward(
        self, features: DecoderFeatures, spatial: SpatialFeatures | None
    ) -> Semantics:
        """从 features.bodies 得到对象嵌入和可选类别分数。有 spatial 且启用图块头时，把网格池化至 6×6 后投影。

        返回 Semantics。目标 DINO 图已由 timm 移除前缀，这里直接对齐空间位置。
        """
        b = self.body(features.bodies)
        cls = None if self.category is None else self.category(b)
        patches = None
        if self.patch is not None and spatial is not None:
            g = spatial.grid
            x = g.flatten(0, 1)
            if x.shape[-2:] != (6, 6):
                x = F.adaptive_avg_pool2d(x, (6, 6))
            patches = self.patch(x).unflatten(0, g.shape[:2])
        return Semantics(b, cls, patches)


class RelationDecoder(_DecoderBlock):
    """按主体 i 的局部坐标系描述对象 j，输出有向相对几何和可选的多标签关系。"""

    def __init__(self, config):
        """仅当 config.relation_labels 非空时构建关系网络，输入含两端特征、相对几何、有效位和可选拓扑先验。"""
        super().__init__(config)
        d = config.width
        self.edge = (
            nn.Sequential(
                nn.Linear(2 * d + 18 + int(config.use_topology), d),
                nn.SiLU(),
                nn.Linear(d, len(config.relation_labels)),
            )
            if config.relation_labels
            else None
        )

    def forward(self, bodies: Tensor, geometry: GeometryOutput) -> Relations:
        """由 geometry 计算全部刚体对的相对位置、旋转和速度，屏蔽自身配对及缺失量。

        相对速度要扣除主体坐标轴自转项。启用关系分类时再拼入两端 bodies 特征，返回 Relations。
        """
        g = geometry
        with torch.autocast(device_type=bodies.device.type, enabled=False):
            r = g.state.rotation_ref_from_body
            rt = r.transpose(-2, -1)
            # 广播后的两个对象轴依次为主体 i、客体 j，位移方向为 j 减 i。
            delta = g.com_ref[:, None] - g.com_ref[:, :, None]
            dv = g.com_velocity_ref[:, None] - g.com_velocity_ref[:, :, None]
            # 先在参考系扣除 ω_i × 位移，再用 R_i 的转置把速度转到主体坐标系。
            dv = dv - torch.linalg.cross(g.state.omega_ref[:, :, None], delta)
            xyz = (rt[:, :, None] @ delta[..., None]).squeeze(-1)
            vel = (rt[:, :, None] @ dv[..., None]).squeeze(-1)
            rel = rt[:, :, None] @ r[:, None]
            off = ~torch.eye(19, dtype=torch.bool, device=r.device)
            pos_ok = off & g.position_valid[:, :, None] & g.position_valid[:, None]
            rot_ok = off & g.rotation_valid[:, :, None] & g.rotation_valid[:, None]
            vel_ok = pos_ok & g.velocity_valid[:, :, None] & g.velocity_valid[:, None]
            xyz = xyz.masked_fill(~pos_ok[..., None], 0.0)
            vel = vel.masked_fill(~vel_ok[..., None], 0.0)
            rel = rel.masked_fill(~rot_ok[..., None, None], 0.0)
        logits = None
        if self.edge is not None:
            a = bodies[:, :, None].expand(-1, -1, 19, -1)
            xs = [
                a,
                a.transpose(1, 2),
                xyz,
                vel,
                rel.flatten(-2),
                torch.stack((pos_ok, rot_ok, vel_ok), -1).float(),
            ]
            if self.config.use_topology:
                xs.append(g.fixed.topology_logits[..., None])
            logits = self.edge(torch.cat(xs, -1))
        return Relations(xyz, rel, vel, pos_ok, logits, rot_ok, vel_ok)


class GoalGrounder(_DecoderBlock):
    """用外部文本和场景中的 16 个环境槽解析指令角色，分别表达单选、集合、明确为空或存在歧义的请求。"""

    def __init__(self, config):
        """按 config 的角色数、文本宽度与可选词表创建角色查询、文本与对象注意力以及各类指称和意图读出头。"""
        super().__init__(config)
        d = config.width
        self.prompt = nn.Embedding(len(config.roles), d)
        self.text = nn.Linear(config.text_width, d)
        self.attend_text = _CrossBlock(d, config.heads)
        self.attend_body = _CrossBlock(d, config.heads)
        self.kind = nn.Linear(d, 5)
        self.key = nn.Linear(d, d)
        self.query = nn.Linear(d, d)
        self.none = nn.Linear(d, 1)
        self.op = nn.Linear(d, len(config.operations)) if config.operations else None
        self.goal = (
            nn.Linear(d, len(config.goal_predicates))
            if config.goal_predicates
            else None
        )

    def forward(self, scene: SceneOutput, instruction: InstructionTokens) -> GoalOutput:
        """先用角色查询读取 instruction 的有效词元，再从 scene 中选取相关环境实体，返回 GoalOutput。

        只有含文本的样本进入注意力。关闭 goal_backprop 时，实体注意力和最终打分都使用已隔离梯度的场景特征。
        """
        valid = instruction.valid
        present = valid.any(-1)
        b = len(present)
        ids = present.nonzero().flatten()
        # 角色只能指向环境实体，手掌和两指不在这 16 个候选槽内。
        memory = scene.features.bodies[:, :16]
        if not self.config.goal_backprop:
            memory = memory.detach()
        q = self.prompt.weight.new_zeros(b, len(self.config.roles), self.config.width)
        if len(ids):
            t = (
                _ordinary(instruction.values)[ids]
                .float()
                .masked_fill(~valid[ids, ..., None], 0.0)
            )
            if not t.isfinite().all():
                raise ValueError("Nonfinite instruction")
            x = self.attend_text(
                self.prompt.weight.expand(len(ids), -1, -1), self.text(t), ~valid[ids]
            )
            q = q.index_copy(0, ids, self.attend_body(x, memory[ids]).to(q.dtype))
        scores = (
            self.query(q) @ self.key(memory).transpose(-1, -2) / math.sqrt(q.shape[-1])
        )
        single = torch.cat((scores, self.none(q)), -1)
        pooled = q.mean(1)

        def available(value):
            """将批内没有有效指令的样本在 value 各输出维上填零，保留原形状，是否有指令另见 present。"""
            return value.masked_fill(~present.view(-1, *([1] * (value.ndim - 1))), 0)

        return GoalOutput(
            present,
            q,
            available(self.kind(q)),
            available(single),
            available(scores),
            None if self.op is None else available(self.op(pooled)),
            None if self.goal is None else available(self.goal(pooled)),
        )


# ---- 对外入口。观测根和预测边界在 _decode 中汇合，共用同一组读出参数。----


class Decoder(nn.Module):
    """解码单个观测根或预测边界。通过 forward 读取当前状态，通过 decode_forecast 读取已推进状态。

    调用方持有唯一的 PhysicsCompiler。省略视角时只走对象级路径，指令只在场景生成后参与目标读出。
    同一场景可反复调用 ground。教师、根匹配、损失和导出均在前向路径之外。
    """

    def __init__(self, config: DecoderConfig | None = None) -> None:
        """由可选 config 或默认配置创建共享读出、几何、空间、语义、关系和语言模块，按需注册各像素头。"""
        super().__init__()
        cfg = config if config is not None else DecoderConfig()
        self.config = cfg
        self.geometry = GeometryReadout(cfg)
        self.stem = DecoderStem(cfg)
        self.spatial = SpatialDecoder(cfg)
        self.rgb = RGBDecoder(cfg) if cfg.rgb_mode != "off" else None
        self.depth = DepthDecoder(cfg) if cfg.depth_mode != "off" else None
        self.projector = PointmapProjector(cfg) if self.depth is not None else None
        self.instances = InstanceDecoder(cfg) if cfg.instances != "off" else None
        self.semantics = SemanticDecoder(cfg)
        self.relations = RelationDecoder(cfg)
        self.grounder = GoalGrounder(cfg)

    def forward(
        self,
        z: StructuredLatent,
        *,
        compiler: PhysicsCompiler,
        keys: tuple[SampleKey, ...] = (),
        views: ViewLayout | None = None,
        calibration: ViewCalibration | None = None,
        instruction: InstructionTokens | None = None,
    ) -> DecoderOutput:
        """输入观测根 z [B,32,96] 和外部共享 compiler，编译一次并封装为零步 DecoderFrame。

        keys 指定批内来源，带监督或需要生成未来分支时应提供。views 请求图像输出，
        calibration 只用于深度反投影，instruction 可选。返回 DecoderOutput，
        其中 scene.snapshot 可由同根预测分支复用。未来状态请走 decode_forecast。
        """
        z = replace(z, values=_ordinary(z.values))
        root = compiler(z)
        frame = DecoderFrame(z, root.initial, root.fixed, horizon=0)
        return self._decode(
            frame, views, calibration, instruction, RootSnapshot(root.fixed, keys), keys
        )

    def decode_forecast(
        self,
        forecast: ForecastFrame,
        *,
        views: ViewLayout | None = None,
        calibration: ViewCalibration | None = None,
        instruction: InstructionTokens | None = None,
    ) -> DecoderOutput:
        """从预测器的 forecast 读取已推进状态、未来内容和同根快照，直接解码并返回 DecoderOutput。

        views 指定输出相机，calibration 仅接受静态或预测位姿来源，运动相机缺少预测时要屏蔽位姿。
        instruction 只影响目标读出。该入口不再调用物理编译器。
        """
        if not isinstance(forecast, ForecastFrame):
            raise TypeError("Pass an advanced ForecastFrame with its root conditions")
        return self._decode(
            forecast, views, calibration, instruction, forecast.snapshot, forecast.keys
        )

    def ground(self, scene: SceneOutput, instruction: InstructionTokens) -> GoalOutput:
        """用新 instruction 查询已有 scene，验证文本嵌入 [B,L,Dt] 和布尔掩码 [B,L] 后返回 GoalOutput。

        词元数 L 与角色数 Q 独立。混合批次通过 present 标记有指令的样本，复用场景时无需再生成图像。
        """
        text = instruction.values
        if (
            not text.is_floating_point()
            or text.ndim != 3
            or text.shape[0] != scene.features.memory.shape[0]
            or text.shape[2] != self.config.text_width
            or instruction.valid.shape != text.shape[:2]
            or instruction.valid.dtype != torch.bool
        ):
            raise ValueError("Expected [B,L,Dt] embeddings and a boolean [B,L] mask")
        return self.grounder(scene, instruction)

    def _decode(
        self,
        frame: DecoderFrame,
        views: ViewLayout | None,
        calibration: ViewCalibration | None,
        instruction: InstructionTokens | None,
        snapshot: RootSnapshot,
        keys: tuple[SampleKey, ...],
    ) -> DecoderOutput:
        """核对 frame、keys、views 和 calibration 的批次、视角、步数及参考系，再计算几何、行特征和可选图像。

        先把当前状态、各读出和 snapshot 组成 SceneOutput。最后才读取 instruction，
        返回含独立场景与可选目标的 DecoderOutput，保证换指令不会改变场景读出。
        """
        if views is not None and max(views.view_ids) >= self.config.max_views:
            raise ValueError("Requested an unknown camera role")
        expected_views = views.view_ids if views else ()
        if keys and (
            len(keys) != len(frame.latent.values)
            or any(
                (k.interface, k.reference_frame, k.horizon, k.view_ids)
                != (
                    frame.latent.interface,
                    frame.latent.reference_frame,
                    frame.horizon,
                    expected_views,
                )
                for k in keys
            )
        ):
            raise ValueError(
                "Batch provenance, frame, horizon or camera order mismatch"
            )
        if calibration is not None:
            if frame.horizon and calibration.pose_source not in ("static", "predicted"):
                raise ValueError("Future measured calibration is forbidden")
            if calibration.layout != views:
                raise ValueError("Calibration requires the same ordered views and grid")
            if calibration.reference_frame != frame.latent.reference_frame:
                raise ValueError(
                    "Calibration and latent must use the same reference frame"
                )
        if views is not None and (
            views.height % self.config.query_stride
            or views.width % self.config.query_stride
        ):
            raise ValueError("Output grid must be divisible by query_stride")

        if views and (views.height, views.width) not in ((48, 48), (96, 96)):
            raise ValueError("Expected native 48 or 96 square views")
        with torch.autocast(device_type=frame.latent.values.device.type, enabled=False):
            geometry = self.geometry(frame)
        features = self.stem(frame)
        spatial = None
        images = None
        if views:
            # 无视角请求时跳过空间计算。需要其他图像头时先建立共享网格，
            # 仅当 RGB 要隔离上游梯度时才用同一组参数单独计算它的网格。
            rgb = depth = points = instances = None
            need_other = (
                self.depth is not None
                or self.instances is not None
                or self.semantics.patch is not None
            )
            if need_other:
                spatial = self.spatial(features, views)
            if self.rgb is not None:
                isolate = (
                    not self.config.rgb_backprop
                    and torch.is_grad_enabled()
                    and any(
                        x.requires_grad
                        for x in (
                            frame.latent.values,
                            frame.fixed.context,
                            frame.fixed.com_offset_local,
                            frame.state.origin_ref,
                            frame.state.rotation_ref_from_body,
                            frame.state.velocity_ref,
                            frame.state.omega_ref,
                            frame.state.controller,
                        )
                    )
                )
                rgb_grid = spatial
                # 在投影之前切断输入，保证 RGB 损失仍能更新解码器的共享投影和空间层。
                if isolate or rgb_grid is None:
                    rgb_grid = self.spatial(
                        self.stem(frame, detach=True) if isolate else features, views
                    )
                rgb = self.rgb(rgb_grid)
            if self.depth is not None:
                depth = self.depth(spatial)
                if calibration is not None:
                    points = self.projector(depth, calibration)
            if self.instances is not None:
                instances = self.instances(features.bodies, spatial)
            images = ViewOutput(views, rgb, depth, points, instances)
        scene = SceneOutput(
            frame.horizon,
            geometry,
            features,
            self.semantics(features, spatial),
            self.relations(features.bodies, geometry),
            images,
            keys,
            snapshot,
        )
        return DecoderOutput(
            scene, None if instruction is None else self.ground(scene, instruction)
        )


# ---- 离线导出。根据受信任的输出生成结构化记录，绘制时只修改图像副本。----


@dataclass(frozen=True)
class RenderedBatch:
    """保存每个样本的结构化记录和可选实例图、边界框、角色热图与标注图。

    对象 ID 在同一根内有效。记录保留坐标系、单位和未知字段，指令可指向图像中没有可见框的对象。
    """

    records: tuple[dict[str, object], ...]  # 长度 B，导出的 JSON 记录中不含张量
    instance_ids: Tensor | None  # int64 [B,V,H,W]，0..18 为刚体，19 为背景，-1 为未知
    boxes_xyxy: Tensor | None  # int64 [B,V,J,4]，先 x 后 y，右下边界不含在框内
    boxes_valid: Tensor | None  # bool [B,V,J]，只为可见且非空区域生成框
    role_maps: Tensor | None  # float [B,V,Q,H,W]，角色与可见区域的关联权重，范围 [0,1]
    overlay: Tensor | None  # uint8 [B,V,3,H,W]，可选标注绘制在副本上


class CodeRenderer(_DecoderBlock):
    """离线导出 DecoderOutput。仅使用显式信任的分类或分割结果生成标注，在副本上绘制，保留原始 RGB。"""

    def __init__(
        self,
        config,
        *,
        trusted: tuple[str, ...] = (),
        threshold: float = 0.5,
        deadband_m: float = 0.005,
    ):
        """沿用 config 的词表。trusted 选择可导出的学习型分支，默认不信任任何一项。

        threshold 控制分类和区域置信度，deadband_m 是高度比较的米制容差，二者应在开发折标定。
        """
        super().__init__(config)
        self.trusted = frozenset(trusted)
        if (
            self.trusted - {"presence", "category", "relations", "goal", "dense"}
            or not 0 < threshold < 1
            or not math.isfinite(deadband_m)
            or deadband_m < 0
        ):
            raise ValueError("Invalid export policy")
        self.threshold = threshold
        self.deadband = deadband_m

    def _choice(self, logits, names):
        """对单个分类向量 logits 取 softmax 最大值，达到阈值时返回 names 中对应名称，缺失或低置信返回 UNKNOWN。"""
        if logits is None:
            return "UNKNOWN"
        p, i = logits.float().softmax(-1).max(-1)
        return names[int(i)] if p >= self.threshold else "UNKNOWN"

    def _goal(self, g, n):
        """从目标输出 g 读取第 n 个样本的操作、期望关系、角色类型及根内对象编号。

        无指令或目标头未受信任时返回 None。集合按成员阈值筛选，单选不确定时保留未知状态。
        """
        if "goal" not in self.trusted or g is None or not g.present[n]:
            return None
        result = {"roles": {}}
        for name, logits, vocab in (
            ("operation", g.operation_logits, self.config.operations),
            ("desired", g.predicate_logits, self.config.goal_predicates),
        ):
            result[name] = self._choice(None if logits is None else logits[n], vocab)
        for q, name in enumerate(self.config.roles):
            kind = self._choice(
                g.role_logits[n, q], ("unused", "single", "set", "none", "ambiguous")
            )
            ids = []
            if kind == "single":
                p, i = g.reference_logits[n, q].softmax(-1).max(-1)
                if p >= self.threshold and i < 16:
                    ids = [int(i)]
                else:
                    kind = "UNKNOWN"
            elif kind == "set":
                ids = (
                    (g.member_logits[n, q].sigmoid() > self.threshold)
                    .nonzero()
                    .flatten()
                    .tolist()
                )
            result["roles"][name] = {"kind": kind, "ids": ids}
        return result

    @torch.no_grad()
    def forward(self, output: DecoderOutput) -> RenderedBatch:
        """将 output 转为 RenderedBatch。逐样本导出参考系、对象、关系、机器人和可选指令，缺测字段保留为空。

        有受信任的稠密分割时再生成实例 ID、半开边界框和可选角色热图。有 RGB 时另生成标注副本。
        该函数关闭梯度，结果不参与监督或下一步状态更新。
        """
        s, g = output.scene, output.goal
        geo = s.geometry
        st = geo.state
        f = geo.fixed
        records = []
        b = len(st.controller)
        for n in range(b):
            objects = []
            present = (
                (f.existence_logits[n].sigmoid() > self.threshold)
                if "presence" in self.trusted
                else torch.zeros(19, dtype=torch.bool, device=st.controller.device)
            )
            # 三个机器人部件槽固定存在，环境实体才需要存在性筛选。
            present[16:] = True
            for i in present.nonzero().flatten().tolist():
                kind = ("HAND", "LEFT", "RIGHT")[i - 16] if i >= 16 else "UNKNOWN"
                if (
                    i < 16
                    and "category" in self.trusted
                    and s.semantics.category_logits is not None
                ):
                    kind = self._choice(
                        s.semantics.category_logits[n, i], self.config.categories
                    )
                objects.append(
                    {
                        "id": i,
                        "type": kind,
                        "geometry_source": "predicted"
                        if s.horizon
                        else "compiled_estimate",
                        "origin_m": st.origin_ref[n, i].tolist(),
                        "rotation_ref_from_body": st.rotation_ref_from_body[
                            n, i
                        ].tolist()
                        if geo.rotation_valid[n, i]
                        else None,
                        "com_m": geo.com_ref[n, i].tolist()
                        if geo.position_valid[n, i]
                        else None,
                        "com_m_s": geo.com_velocity_ref[n, i].tolist()
                        if geo.velocity_valid[n, i]
                        else None,
                    }
                )
            codes = []
            for i, j in (
                (s.relations.pair_valid[n] & present[:, None] & present[None, :])
                .nonzero()
                .tolist()
            ):
                edge = {
                    "subject": i,
                    "object": j,
                    "in_subject_m": s.relations.relative_xyz[n, i, j].tolist(),
                    "velocity_in_subject_m_s": s.relations.relative_velocity[
                        n, i, j
                    ].tolist()
                    if s.relations.velocity_valid[n, i, j]
                    else None,
                    "predicates": [],
                }
                dz = geo.com_ref[n, i, 2] - geo.com_ref[n, j, 2]
                if dz > self.deadband:
                    edge["predicates"].append("COM_HIGHER_REF_Z")
                if (
                    "relations" in self.trusted
                    and s.relations.predicate_logits is not None
                ):
                    probs = s.relations.predicate_logits[n, i, j].sigmoid()
                    edge["predicates"].extend(
                        self.config.relation_labels[k]
                        for k in (probs > self.threshold).nonzero().flatten().tolist()
                    )
                codes.append(edge)
            fields_out = [
                float(x) if use else None
                for x, use in zip(st.controller[n], st.controller_valid[n], strict=True)
            ]
            record = {
                "frame": {
                    "ref": f.reference_frame,
                    "horizon": s.horizon,
                    "source": "predicted" if s.horizon else "observed_root",
                },
                "objects": objects,
                "relations": codes,
                "robot": {
                    "interface": f.interface,
                    "controller": fields_out,
                    "observed": st.controller_observed[n].tolist(),
                    "supported": st.controller_supported[n].tolist(),
                    "actual_contact": "UNKNOWN",
                },
            }
            requested = self._goal(g, n)
            if requested is not None:
                record["goal"] = requested
            records.append(record)
        ids = boxes = valid = maps = overlay = None
        v = s.views
        if (
            v is not None
            and v.instances is not None
            and v.instances.mask_logits is not None
            and "dense" in self.trusted
        ):
            probs = v.instances.mask_logits.float().softmax(2)
            confidence, ids = probs.max(2)
            ids = ids.masked_fill(confidence < self.threshold, -1)
            boxes = ids.new_zeros((*ids.shape[:2], 19, 4))
            valid = torch.zeros(boxes.shape[:-1], device=ids.device, dtype=torch.bool)
            if g is not None and "goal" in self.trusted:
                maps = probs.new_zeros(
                    (*ids.shape[:2], len(self.config.roles), *ids.shape[2:])
                )
            if v.rgb is not None:
                overlay = (v.rgb * 255).round().byte()
            for n, record in enumerate(records):
                marked = set()
                if maps is not None and "goal" in record:
                    for q, name in enumerate(self.config.roles):
                        role = record["goal"]["roles"][name]
                        marked.update(role["ids"])
                        if role["ids"]:
                            weights = (
                                g.member_logits[n, q].sigmoid()
                                if role["kind"] == "set"
                                else g.reference_logits[n, q].softmax(-1)[:16]
                            )
                            maps[n, :, q] = torch.einsum(
                                "j,vjhw->vhw", weights.float(), probs[n, :, :16]
                            )
                for j, view in enumerate(v.layout.view_ids):
                    for i in range(19):
                        mask = ids[n, j] == i
                        y, x = mask.nonzero(as_tuple=True)
                        if not len(x):
                            continue
                        boxes[n, j, i] = torch.stack(
                            (x.min(), y.min(), x.max() + 1, y.max() + 1)
                        )
                        valid[n, j, i] = True
                        record.setdefault("regions", []).append(
                            {
                                "id": i,
                                "view": view,
                                "box_xyxy": boxes[n, j, i].tolist(),
                                "requested": i in marked,
                            }
                        )
                        if overlay is not None:
                            color = (
                                (255, 224, 0)
                                if i in marked
                                else (
                                    (67 * i + 50) % 256,
                                    (31 * i + 100) % 256,
                                    (17 * i + 170) % 256,
                                )
                            )
                            region = overlay[n, j, :, mask].float()
                            overlay[n, j, :, mask] = (
                                0.45 * region + 0.55 * region.new_tensor(color)[:, None]
                            ).byte()
                    if overlay is not None:
                        self._draw(
                            overlay[n, j], boxes[n, j], valid[n, j], marked, view
                        )
        return RenderedBatch(tuple(records), ids, boxes, valid, maps, overlay)

    @staticmethod
    def _draw(image, boxes, valid, marked, view):
        """在导出副本 image 上标出相机 view 和 valid 指定的有效 boxes，突出 marked 中的根内对象。

        将右下角不包含在内的像素边界转为绘图用闭区间，原地写回这张副本。
        """
        import numpy as np
        from PIL import Image, ImageDraw

        canvas = Image.fromarray(image.permute(1, 2, 0).cpu().numpy())
        draw = ImageDraw.Draw(canvas)
        draw.text((0, 0), f"V{view}", fill="white")
        for i in valid.nonzero().flatten().tolist():
            x, y, r, b = boxes[i].tolist()
            color = "yellow" if i in marked else "white"
            draw.rectangle((x, y, r - 1, b - 1), outline=color)
            draw.text((x, y), f"#{i}", fill=color, stroke_width=1, stroke_fill="black")
        image.copy_(torch.from_numpy(np.array(canvas)).permute(2, 0, 1))


# ---- 训练端的目标、根匹配和损失。以下对象均不传入 Decoder 前向。----


@dataclass(frozen=True)
class Label:
    """将一项监督值 values 和可用掩码 valid 绑定。形状与单位见 DecoderTargets，掩码可按坐标、点或对象提供。

    无效位置允许包含 NaN，做变换或统计前须先清理。实测为零与未知由有效位区分。
    """

    values: Tensor  # 各字段的单位、形状和索引顺序见 DecoderTargets
    valid: Tensor  # bool，同时满足允许使用、实际可用和数值有效


@dataclass(frozen=True)
class DecoderTargets:
    """按教师顺序提供单个时刻的监督数据和来源。前 16 行为补齐后的环境对象，16 至 18 行固定为手掌和两指。

    适配 L3 时将原始刚体 0 至 2 移到末三行。根时刻使用实际输入末帧，未来第 h 步的图像索引是 h-1，
    状态和材料点可见性索引是 h。不能用区间或未来接触记录补充根时刻未观测的信息。

    每个可选 Label 将数值与掩码分开，None 表示整批缺少这一项。调用方负责时间、来源权限和词表转换。
    模型槽位只在训练端用 RootBinding 关联，教师编号不进入解码前向。
    """

    horizon: int  # 相对匹配根的控制步数，根时刻为零
    reference_frame: ReferenceFrame  # 所有非局部空间标签采用同一参考系
    root_ids: tuple[str, ...]  # B 个稳定根键，同一根的各分支共享
    parent_ids: tuple[str, ...]  # B 个母样本键，用于按独立采样单位汇总
    inventory_complete: Tensor  # bool [B]，表示对象清单完整，与像素覆盖率无关
    layout: ViewLayout | None = None  # 有相机维度的标签必须提供有序布局

    keys: tuple[SampleKey, ...] = ()  # 由标签读取端独立构造的样本键
    # 匹配允许边由数据协议给出，不能根据模型置信度修改。
    allowed: Tensor | None = None  # bool [B,16,16]，教师行 × 预测槽
    identifiable: Tensor | None = None  # bool [B,16]，排除身份有歧义的对象
    # 每个对称候选都给出预测材料点对应的教师点索引，S 为候选数。
    anchor_permutations: Label | None = None  # int64 [B,J,S,6]，同形布尔掩码
    point_aliases: Tensor | None = (
        None  # bool [B,19,19]，每个点所属对象允许的等价教师集合
    )
    # 当前请求边界的观测目标。RGB 不带标注叠层或指令文字。
    rgb: Label | None = None  # uint8 [B,V,3,H,W]，掩码 [B,V,1,H,W]
    depth_m: Label | None = None  # 米制轴深 [B,V,1,H,W]，掩码同形
    patch_features: Label | None = None  # DINO 特征 [B,V,Ds,6,6]，掩码 [B,V,1,6,6]
    instance_ids: Label | None = None  # int64 [B,V,H,W]，掩码同形，背景为 19
    sparse_xy: Label | None = None  # 像素 (u,v) [B,V,J,A,2]，可见位 [B,V,J,A]
    visible: Label | None = None  # 整个刚体是否可见，bool [B,V,J]，掩码同形

    # 除局部几何外，刚体量均在指定参考系中。正向运动学复制字段只做核验。
    existence: Label | None = None  # bool [B,J]，掩码同形，未知不能视为不存在
    category: Label | None = None  # int64 [B,J]，掩码同形，类别编号须对应已核验词表
    body_features: Label | None = None  # 冻结区域特征 [B,J,De]，掩码 [B,J]
    origin_ref: Label | None = None  # 原点 [B,J,3]，单位为米，掩码逐坐标给出
    rotation_ref_from_body: Label | None = None  # SO(3) [B,J,3,3]，掩码 [B,J]
    symmetry_candidates: Label | None = None  # 局部对称旋转 [B,J,S,3,3]，掩码 [B,J,S]
    velocity_ref: Label | None = None  # 刚体原点速度 [B,J,3]，m/s，掩码同形
    omega_ref: Label | None = None  # 空间角速度 [B,J,3]，rad/s，掩码同形
    com_ref: Label | None = None  # 独立质心观测 [B,J,3]，单位为米，掩码同形
    com_velocity_ref: Label | None = None  # 质心速度 [B,J,3]，m/s，掩码同形
    material_points_ref: Label | None = None  # 材料点 [B,J,A,3]，单位为米，掩码 [B,J,A]
    controller: Label | None = (
        None  # 原生单位 [B,38]，掩码同形，复制字段只核验
    )
    predicates: Label | None = None  # 有向关系 bool [B,J,J,R]，掩码同形

    # 指令语义。最后一个引用位代表明确空指称，不参与集合成员判断。
    role_kind: Label | None = None  # int64 [B,Q]，掩码同形，编号见 GoalOutput
    references: Label | None = None  # bool [B,Q,17]，掩码可按角色 [B,Q] 或逐候选 [B,Q,17] 给出
    operation: Label | None = None  # int64 [B]，掩码同形，请求的操作类型
    goal_predicate: Label | None = None  # int64 [B]，掩码同形，指令期望的结果


# ---- 根匹配。只在观测根建立教师与槽位的对应，后续步骤按索引复用。----


@dataclass(frozen=True)
class RootBinding:
    """根时刻固定的教师到模型槽位的映射，附匹配状态、局部对称变换、材料点对应、来源和拒配原因。

    跨视角、语言、时间与分支共享，不参与反传。收集预测前先把 -1 换成安全索引，再用 matched 排除。
    关系两端和指称的所有等价候选都要用同一映射。
    """

    root_ids: tuple[str, ...]  # 与目标记录顺序一致的 B 个根键
    teacher_to_slot: Tensor  # int64 [B,J]，缺失或拒配项为 -1
    matched: Tensor  # bool [B,J]，只保留已接受的配对，机器人角色固定
    symmetry: Tensor | None = None  # [B,J,3,3]，在根时刻选定 R @ Q 中的局部旋转 Q

    lineage: tuple[tuple, ...] = ()  # 按批保存同根分支共享的来源字段
    anchor_indices: Tensor | None = (
        None  # [B,J,6]，未解出的点对应为 -1
    )
    reasons: tuple[
        tuple[str, ...], ...
    ] = ()  # 每个教师的匹配状态或拒配原因

    def select(self, indices: list[int]) -> RootBinding:
        """沿用 RootSnapshot.select 的批次索引 indices 展开已有绑定，返回新记录，各分支不重新匹配。"""
        return _take(self, indices)


def _check_targets(scene, t, binding=None):
    """核对预测 scene 与独立读取的目标 t 的样本键、步数、母样本、根、参考系、相机顺序和标签批次。

    提供 binding 时再检查根来源、槽号范围、机器人固定位置和匹配的唯一性。任一错位都会中止监督。
    """
    if not scene.keys or scene.keys != t.keys or scene.horizon != t.horizon:
        raise ValueError("Missing or misaligned sample keys, branch or horizon")
    b = len(scene.keys)
    if (
        t.root_ids != tuple(k.root for k in scene.keys)
        or t.parent_ids != tuple(k.parent for k in scene.keys)
        or scene.geometry.fixed.reference_frame != t.reference_frame
    ):
        raise ValueError("Root, parent or frame mismatch")
    _tensor(t.inventory_complete, (b,), torch.bool)
    if (
        any(
            getattr(t, name) is not None
            for name in (
                "rgb",
                "depth_m",
                "patch_features",
                "instance_ids",
                "sparse_xy",
                "visible",
            )
        )
        and t.layout is None
    ):
        raise ValueError("Camera targets require an ordered layout")
    if t.layout is not None and (scene.views is None or scene.views.layout != t.layout):
        raise ValueError("Camera layout mismatch")
    for f in fields(t):
        item = getattr(t, f.name)
        if isinstance(item, Label) and (
            item.valid.dtype != torch.bool
            or len(item.values) != b
            or len(item.valid) != b
        ):
            raise ValueError(f"Invalid batch or mask for {f.name}")
    if binding is not None:
        if binding.root_ids != t.root_ids or binding.lineage != tuple(
            k.lineage for k in t.keys
        ):
            raise ValueError("Wrong root assignment")
        _tensor(binding.teacher_to_slot, (b, 19), torch.long)
        _tensor(binding.matched, (b, 19), torch.bool)
        ids = binding.teacher_to_slot
        if (
            ((ids >= 0) != binding.matched).any()
            or (ids[:, :16] >= 16).any()
            or (ids[:, :16] < -1).any()
            or (ids[:, 16:] != torch.arange(16, 19, device=ids.device)).any()
        ):
            raise ValueError("Invalid assignment")
        if (
            (F.one_hot(ids.clamp_min(0), 19) * binding.matched[..., None])
            .sum(1)
            .gt(1)
            .any()
        ):
            raise ValueError("Duplicate slot assignment")


class RootMatcher(_DecoderBlock):
    """用根时刻的物理定位证据给环境教师分配槽位，固定机器人部件。匹配过程不反传，也不让图像头自行配对。"""

    def __init__(self, config, *, reject_m: float | None = None):
        """保存解码配置 config 和可选距离门限 reject_m（米）。省略时保留所有合法距离，评估时可传入拟合折标定值。"""
        super().__init__(config)
        if reject_m is not None and (not math.isfinite(reject_m) or reject_m <= 0):
            raise ValueError("Expected a positive distance threshold")
        self.reject_m = reject_m

    @staticmethod
    def _locations(t, geo):
        """将目标 t 的环境原点与 geo 中的预测原点配对，缺少可用原点时再用质心，单位为米。

        返回距离矩阵与可用边 [B,16,16]，以及存在性筛选前每个教师是否有定位证据 [B,16]。
        """
        b = len(t.keys)
        cost = geo.com_ref.new_zeros(b, 16, 16)
        usable = torch.zeros_like(cost, dtype=torch.bool)
        # 优先使用可用原点，仅在缺少原点距离时改用质心，避免重复计入定位证据。
        for label, pred in (
            (t.origin_ref, geo.state.origin_ref),
            (t.com_ref, geo.com_ref),
        ):
            if label is None:
                continue
            _tensor(label.values, (b, 19, 3))
            _tensor(label.valid, (b, 19, 3), torch.bool)
            coords = label.values[:, :16].masked_fill(~label.valid[:, :16], 0)
            valid = label.valid[:, :16].all(-1) & coords.isfinite().all(-1)
            dist = (coords[:, :, None] - pred[:, None, :16]).norm(dim=-1)
            edge = valid[:, :, None] & dist.isfinite() & ~usable
            cost = torch.where(edge, dist, cost)
            usable = usable | edge
        evidence = usable.any(-1)
        if t.existence is not None:
            _tensor(t.existence.values, (b, 19))
            _tensor(t.existence.valid, (b, 19), torch.bool)
            usable &= (~t.existence.valid[:, :16] | t.existence.values[:, :16].bool())[
                :, :, None
            ]
        return cost, usable, evidence

    @staticmethod
    @torch.no_grad()
    def audit(
        scene: SceneOutput,
        t: DecoderTargets,
        binding: RootBinding,
        *,
        tolerance_m: float,
    ) -> dict[str, Tensor]:
        """在根时刻按 t 和 binding 核验 scene 的定位与存在性，返回可分开累加的计数和误差总和。

        tolerance_m 是命中半径和截断距离上限。拒配记为未命中并计入截断误差，原始距离仅统计已匹配项。
        完整清单且已知对象均为已匹配正例时才统计存在性的 Brier 分数，分母为零时由调用方报告缺失。
        """
        _check_targets(scene, t, binding)
        if scene.horizon or not math.isfinite(tolerance_m) or tolerance_m <= 0:
            raise ValueError(
                "Expected an observed root and positive tolerance in meters"
            )
        cost, usable, _ = RootMatcher._locations(t, scene.geometry)
        local = usable.any(-1)
        known = local.clone()
        if t.existence is not None:
            known |= t.existence.valid[:, :16] & t.existence.values[:, :16].bool()
        ids = binding.teacher_to_slot[:, :16]
        accepted = binding.matched[:, :16] & local
        distance = cost.gather(-1, ids.clamp_min(0)[..., None]).squeeze(-1)
        hit = accepted & (distance <= tolerance_m)
        capped = torch.where(accepted, distance.clamp_max(tolerance_m), tolerance_m)
        out = {
            "known": known.sum(),
            "locatable": local.sum(),
            "matched": accepted.sum(),
            "rejected": (local & ~accepted).sum(),
            "unlocated": (known & ~local).sum(),
            "hits": hit.sum(),
            "distance_sum_m": distance[accepted].sum(),
            "capped_distance_sum_m": capped[local].sum(),
        }
        if t.existence is not None:
            positives = t.existence.valid[:, :16] & t.existence.values[:, :16].bool()
            complete = t.inventory_complete & ~(known & (~accepted | ~positives)).any(1)
            expected = (
                F.one_hot(ids.clamp_min(0), 16).bool() & positives[..., None]
            ).any(1)
            prob = scene.geometry.fixed.existence_logits[:, :16].sigmoid()
            out.update(
                brier_sum=((prob - expected.float()).square()[complete]).sum(),
                brier_count=complete.sum() * 16,
            )
        return out

    @torch.no_grad()
    def forward(self, scene: SceneOutput, targets: DecoderTargets) -> RootBinding:
        """将观测根 scene 与 targets 对齐，按身份可辨性、允许边和可选距离门限筛选，再求线性分配。

        先最大化可接受的匹配数量，再最小化总距离。返回 RootBinding，环境拒配项标 -1，
        机器人固定到 16..18，同时记录各教师的匹配原因及对称性选择。未来步禁止重配。
        """
        from scipy.optimize import linear_sum_assignment

        _check_targets(scene, targets)
        if scene.horizon:
            raise ValueError("Do not rematch a forecast")
        t = targets
        geo = scene.geometry
        b = len(t.keys)
        dev = geo.com_ref.device
        slots = torch.arange(19, device=dev).repeat(b, 1)
        slots[:, :16] = -1
        cost, usable, evidence = self._locations(t, geo)
        if t.identifiable is not None:
            _tensor(t.identifiable, (b, 16), torch.bool)
            usable &= t.identifiable[:, :, None]
        if t.allowed is not None:
            _tensor(t.allowed, (b, 16, 16), torch.bool)
            usable &= t.allowed
        feasible = usable.any(-1)
        if self.reject_m is not None:
            usable = usable & (cost <= self.reject_m)
        reasons = []
        for n in range(b):
            # 每个教师有独立拒配列。16 条实边总成本至多为 16，拒配成本 17 使匹配数量优先。
            real = cost[n].masked_fill(~usable[n], torch.inf)
            bounded = real / cost[n].masked_fill(~usable[n], 0).max().clamp_min(1e-8)
            dummies = torch.full_like(real, torch.inf).fill_diagonal_(17.0)
            _, cols = linear_sum_assignment(
                torch.cat((bounded, dummies), 1).cpu().numpy()
            )
            row = []
            for j, i in enumerate(cols):
                if i < 16:
                    slots[n, j] = int(i)
                    row.append("matched")
                elif not evidence[n, j]:
                    row.append("no_location")
                elif not feasible[n, j]:
                    row.append("ambiguous_or_excluded")
                elif not usable[n, j].any():
                    row.append("threshold")
                else:
                    row.append("competition")
            reasons.append((*row, "fixed", "fixed", "fixed"))
        q, perm = self._symmetries(t, geo, slots)
        return RootBinding(
            t.root_ids,
            slots,
            slots >= 0,
            q,
            tuple(k.lineage for k in t.keys),
            perm,
            tuple(reasons),
        )

    @staticmethod
    def _symmetries(t, geo, slots):
        """根据教师目标 t、预测几何 geo 和匹配 slots，选择与预测旋转最接近的等价表示 R_truth @ Q。

        返回局部旋转 Q [B,J,3,3] 及对应的材料点索引 [B,J,6]。未提供对称表时沿用原顺序，
        存在候选但点对应未确定时保留 -1。
        """
        b, j = slots.shape
        q = torch.eye(3, device=slots.device).expand(b, j, 3, 3).clone()
        perm = torch.arange(6, device=slots.device).expand(b, j, 6).clone()
        cand = t.symmetry_candidates
        if cand is None:
            if t.anchor_permutations is not None:
                raise ValueError("Anchor permutations need a symmetry table")
            return q, perm
        s = cand.values.shape[2]
        _tensor(cand.values, (b, j, s, 3, 3))
        _tensor(cand.valid, (b, j, s), torch.bool)
        if (
            t.rotation_ref_from_body is None
            or not _proper(cand.values[cand.valid]).all()
        ):
            raise ValueError("A valid symmetry needs an SO(3) rotation target")
        r = t.rotation_ref_from_body
        pp = t.anchor_permutations
        if pp is not None:
            _tensor(pp.values, (b, j, s, 6), torch.long)
            _tensor(pp.valid, (b, j, s, 6), torch.bool)
        for n, i in cand.valid.any(-1).nonzero().tolist():
            if slots[n, i] < 0 or not r.valid[n, i]:
                perm[n, i] = -1
                continue
            target = r.values[n, i] @ cand.values[n, i]
            dist = (
                (geo.state.rotation_ref_from_body[n, slots[n, i]] - target)
                .square()
                .sum((-2, -1))
            )
            pick = dist.masked_fill(~cand.valid[n, i], torch.inf).argmin()
            q[n, i] = cand.values[n, i, pick]
            if pp is None:
                perm[n, i] = -1
            else:
                vals = pp.values[n, i, pick][pp.valid[n, i, pick]]
                if (
                    (vals < 0).any()
                    or (vals > 5).any()
                    or vals.unique().numel() != len(vals)
                ):
                    raise ValueError("Invalid material permutation")
                perm[n, i] = pp.values[n, i, pick].masked_fill(
                    ~pp.valid[n, i, pick], -1
                )
        return q, perm


# ---- 损失与统计。DecoderLoss 按任务计算误差，_Reductions 按有效位和样本来源汇总。----


@dataclass(frozen=True)
class DecoderLossConfig:
    """配置损失汇总、RGB 误差类型、物理尺度、分组和单项权重及必需的监督项，独立于解码网络结构。

    物理尺度来自训练折，单位和版本随检查点保存。权重为零时该项不参与优化。
    """

    reduction: Literal["fixed", "active_mean"] = "fixed"
    rgb_loss: Literal["charbonnier", "l1", "mse", "delta_mse"] = "charbonnier"
    charbonnier_eps: float = 1e-3  # RGB 归一化到 [0,1] 后的平滑常数
    huber_delta: float = 1.0  # 先除以各字段物理尺度，再应用该转折值
    foreground_weight: float = 0.0  # 额外的已标注前景 RGB 损失
    dice_weight: float = 0.0  # 需要稠密区域标注
    observation_weight: float = 1.0  # 图像与空间特征组权重
    entity_weight: float = 1.0  # 对象、关系及实例监督组权重
    goal_weight: float = 1.0  # 指令与角色监督组权重
    # 每项为（名称，数值）。未指定的单项权重默认为 1。
    # 物理量必须先指定尺度，才能将相应 Huber 损失加入优化。
    term_weights: tuple[tuple[str, float], ...] = ()
    physical_scales: tuple[tuple[str, float], ...] = (("depth_m", 1.0),)
    common_weight: float = 0.1  # delta_mse 中公共残差平方的权重
    point_rgb_weight: float = 0.0  # 材料点邻域的 RGB 权重，独立于稠密实例编号
    point_radius_px: int = 2  # 原生像素坐标的圆盘半径，48×48 图像默认取 2
    required_terms: tuple[str, ...] = ()  # 训练时必须实际参与优化的项，可用于预检

    def __post_init__(self):
        """检查损失模式、点区域半径、名称唯一性、权重非负性和尺度正值，显式要求的度量损失须给出物理尺度。"""
        if self.reduction not in ("fixed", "active_mean") or self.rgb_loss not in (
            "l1",
            "mse",
            "charbonnier",
            "delta_mse",
        ):
            raise ValueError("Unknown loss mode")
        if (
            not 0 < self.common_weight <= 1
            or type(self.point_radius_px) is not int
            or self.point_radius_px < 1
        ):
            raise ValueError(
                "Expected common weight in (0,1] and positive pixel radius"
            )
        if len(set(self.required_terms)) != len(self.required_terms):
            raise ValueError("Duplicate required supervision term")
        metric_names = {
            "depth_m",
            "origin_ref",
            "velocity_ref",
            "omega_ref",
            "com_ref",
            "com_velocity_ref",
            "material_points_ref",
        }
        if set(dict(self.physical_scales)) - metric_names:
            raise ValueError("Unknown physical scale name")
        explicit = {name for name, w in self.term_weights if w > 0} | set(
            self.required_terms
        )
        if (explicit & metric_names) - set(dict(self.physical_scales)):
            raise ValueError("Supply a physical scale for each requested metric loss")
        for entries in (self.term_weights, self.physical_scales):
            if len(dict(entries)) != len(entries):
                raise ValueError("Duplicate term or scale")
        for value in (
            self.huber_delta,
            self.charbonnier_eps,
            *dict(self.physical_scales).values(),
        ):
            if not math.isfinite(value) or value <= 0:
                raise ValueError("Positive finite scales required")
        for value in (
            self.observation_weight,
            self.entity_weight,
            self.goal_weight,
            self.dice_weight,
            self.foreground_weight,
            self.point_rgb_weight,
            *dict(self.term_weights).values(),
        ):
            if not math.isfinite(value) or value < 0:
                raise ValueError("Nonnegative finite weights required")


@dataclass(frozen=True)
class LossReport:
    """保存可反传总损失、各优化项、逐样本数值与资格、有效计数和脱离计算图的诊断值。

    没有可优化的监督时 total 为 None。unscaled 列出有有效标签但未给物理尺度的字段。
    """

    total: Tensor | None  # 可微标量，没有激活的监督项时为 None
    terms: dict[str, Tensor]  # 参与优化的分项均值，尚未乘外层权重
    # 每个批次行保留一份逐项数值和有效位，供外层训练器
    # 按时距、分支、观测根与母样本重新汇总。
    # 缺少监督的位置不应以零误差参与平均。
    per_sample: dict[str, Tensor]  # 每项 [B]，已完成视角内或对象内汇总
    eligible: dict[str, Tensor]  # 每项 bool [B]，与 per_sample 顺序对应
    counts: dict[str, Tensor]  # 按项记录有效元素、对象和母样本等计数
    diagnostics: dict[str, Tensor]  # 不带梯度的核验值，无数据的项不填假值
    unscaled: tuple[
        str, ...
    ] = ()  # 有效但未设尺度的物理项，仅报告 MAE


class _Reductions:
    """在一次损失调用内累计逐项误差、掩码和统计量，按根和母样本分层平均，避免样本重复或缺标注改变权重。"""

    def __init__(self, targets, options):
        """从 targets.keys 建立母样本、同源根与批次行的索引，按 options 初始化权重和观测、实体、目标三个组。"""
        self.t = targets
        self.cfg = options
        self.terms = {}
        self.counts = {}
        self.metrics = {}
        self.unscaled = []
        self.per = {}
        self.eligible = {}
        self.groups = {"observation": [], "entity": [], "goal": []}
        self.weights = dict(options.term_weights)
        self.rows = {}
        for i, k in enumerate(targets.keys):
            self.rows.setdefault(k.parent, {}).setdefault(k.lineage, []).append(i)

    def add(self, name, values, mask, group="entity", weight=1.0, audit=False):
        """为名为 name 的误差 values [B,...] 按同形布尔 mask 统计，先聚合有效元素，再依次平均同根行、根和母样本。

        group 选择损失组，weight 乘以配置中的单项权重。audit 为真、无梯度或零权重时只保留诊断信息。
        无有效值时只记录计数。该方法更新本次汇总器，最终结果由 report 返回。
        """
        _tensor(mask, values.shape, torch.bool)
        count = mask.sum()
        self.counts[name] = count
        if not count:
            return
        if not values[mask].isfinite().all():
            raise ValueError(f"Nonfinite eligible loss {name}")
        values = values.masked_fill(~mask, 0)
        # 图像先展平整个平面再平均。若逐行等权，深度图或前景区域中
        # 只含少数有效像素的行会得到过大的权重。
        if name in {
            "rgb",
            "depth_m",
            "depth_m_mae",
            "foreground",
            "point_rgb",
            "patch_features",
            "instance",
        }:
            values = values.flatten(-2)
            mask = mask.flatten(-2)
        while values.ndim > 1:
            n = mask.sum(-1)
            values = values.sum(-1) / n.clamp_min(1)
            mask = n > 0
        # 先让同一根的多条记录共享权重，再对根和母样本分别取均值。
        parents = []
        for roots in self.rows.values():
            losses = []
            for rows in roots.values():
                v = values[rows][mask[rows]]
                if len(v):
                    losses.append(v.mean())
            if losses:
                parents.append(torch.stack(losses).mean())
        result = torch.stack(parents).mean()
        self.metrics[name] = result.detach()
        self.per[name] = values
        self.eligible[name] = mask
        self.counts[name + "_parents"] = count.new_tensor(len(parents))
        w = self.weights.get(name, 1.0) * weight
        if (
            w
            and not audit
            and result.requires_grad
            and getattr(self.cfg, group + "_weight") > 0
        ):
            self.terms[name] = result
            self.groups[group].append((w, result))

    def report(self):
        """汇总当前已激活的监督项并返回 LossReport。fixed 保留固定系数，active_mean 按组内实际权重和归一化。

        开启梯度时核验必需项。若没有优化项且未触发必需项错误，total 为 None。
        """
        missing = set(self.cfg.required_terms) - self.terms.keys()
        if torch.is_grad_enabled() and missing:
            raise ValueError(
                f"Missing active supervision: {sorted(missing)}. Check labels, matching, scales, weights and gradient paths"
            )
        total = None
        for group, items in self.groups.items():
            if not items:
                continue
            subtotal = sum(w * v for w, v in items)
            if self.cfg.reduction == "active_mean":
                subtotal = subtotal / sum(w for w, _ in items)
            part = getattr(self.cfg, group + "_weight") * subtotal
            total = part if total is None else total + part
        return LossReport(
            total,
            self.terms,
            self.per,
            self.eligible,
            self.counts,
            self.metrics,
            tuple(self.unscaled),
        )


def _clean(label, shape, mask_shape=None):
    """按 shape 和可选 mask_shape 验证 label，显式扩展掩码，拒绝有效位置的非有限值。

    返回已切断目标梯度并把无效位置清零的数值，以及保留原始形状的布尔掩码。
    """
    _tensor(label.values, shape)
    _tensor(label.valid, shape if mask_shape is None else mask_shape, torch.bool)
    value = _ordinary(label.values.detach())
    mask = _ordinary(label.valid)
    expanded = mask.reshape(*mask.shape, *([1] * (value.ndim - mask.ndim))).expand(
        shape
    )
    if not value[expanded].isfinite().all():
        raise ValueError("Nonfinite authorized target")
    return value.masked_fill(~expanded, 0), mask


def _body(x, ids):
    """按每个样本的槽位索引 ids 从 x 的刚体轴取值，返回教师顺序的张量。调用方另行屏蔽未匹配行。"""
    return x[torch.arange(len(ids), device=x.device)[:, None], ids]


def _sparse_points(inst, t, binding, stats):
    """读取实例特征 inst、目标 t 的可见点和 binding，向 stats 写入 19 类前景归属损失和命中计数。

    先在每个邻近像素内归一化类别概率，再按双线性权重插值。等价对象的概率相加。
    越界点被排除，拒配点只影响绑定前计数，不将未标注像素当作背景。
    """
    d = inst.descriptors
    b, v, _, h, w = d.shape
    xy, valid = _clean(t.sparse_xy, (b, v, 19, 6, 2), (b, v, 19, 6))
    valid = (
        valid
        & (xy[..., 0] >= 0)
        & (xy[..., 0] <= w - 1)
        & (xy[..., 1] >= 0)
        & (xy[..., 1] <= h - 1)
    )
    ids = (
        F.one_hot(binding.teacher_to_slot.clamp_min(0), 19).bool()
        & binding.matched[..., None]
    )
    if t.point_aliases is not None:
        _tensor(t.point_aliases, (b, 19, 19), torch.bool)
        ids = (t.point_aliases[:, :, :, None] & ids[:, None]).any(2)
    eligible = valid & ids.any(-1)[:, None, :, None]
    stats.counts["points_before_binding"] = valid.sum()
    n, c, j, a = eligible.nonzero(as_tuple=True)
    if not len(n):
        stats.counts["point_id"] = eligible.sum()
        return
    uv = xy[n, c, j, a].float()
    base = uv.floor().long()
    delta = uv - base
    # 右侧和下侧边界处，越界邻点的插值权重为零。只约束邻点索引，
    # 原始坐标越界的标签已被排除，不能裁剪回图像内参与监督。
    offsets = base.new_tensor([[0, 0], [0, 1], [1, 0], [1, 1]])
    neighbors = base[:, None] + offsets
    weights = torch.where(offsets.bool(), delta[:, None], 1 - delta[:, None]).prod(-1)
    x, y = neighbors.unbind(-1)
    desc = d[n[:, None], c[:, None], :, y.clamp_max(h - 1), x.clamp_max(w - 1)]
    logp = (desc.float() @ inst.queries[n].float().transpose(-1, -2)).log_softmax(-1)
    # 无条件命中率以绑定前点数为分母，拒配计为未命中。
    # 先对各邻点的类别概率插值，再选最佳槽位，避免在归一化前混合分数。
    winner = (logp.detach().exp() * weights[..., None]).sum(1).argmax(-1)
    stats.counts["point_hits"] = ids[n, j, winner].sum()
    logp = logp.masked_fill(~ids[n, j, None, :], -torch.inf).logsumexp(-1)
    nll = -(logp + weights.log()).logsumexp(-1)
    err = xy.new_zeros(eligible.shape, dtype=nll.dtype)
    err[n, c, j, a] = nll
    stats.add("point_id", err, eligible)


def rgb_error_map(
    residual: Tensor, valid: Tensor, options: DecoderLossConfig
) -> Tensor:
    """以归一化 RGB 残差 residual [B,V,3,H,W]、有效位 valid [B,V,1,H,W] 和 options 计算同形逐通道误差。

    支持 L1、Charbonnier、MSE 和 delta_mse。最后一种要求各行来自独立母样本并对齐相机，
    按有效像素数与视角数加权计算公共残差。某像素不足两个观测时保留普通平方误差。
    该批次统计仅用于训练损失。
    """
    b, v, c, h, w = residual.shape
    _tensor(valid, (b, v, 1, h, w), torch.bool)
    if c != 3:
        raise ValueError("Expected three RGB channels")
    e = residual.float().masked_fill(~valid, 0)
    if options.rgb_loss == "l1":
        return e.abs()
    if options.rgb_loss == "charbonnier":
        eps = options.charbonnier_eps
        return (e.square() + eps**2).sqrt() - eps
    squared = e.square()
    if options.rgb_loss == "mse" or b < 2 or options.common_weight == 1:
        return squared
    # 加权方差分解。每行的有效像素与视角数相同时，公共项退化为普通均值。
    pixels = valid.sum((-2, -1), keepdim=True)
    views = (pixels > 0).sum(1, keepdim=True)
    weight = valid.float() / (pixels * views).clamp_min(1)
    mean = (weight * e).sum(0) / weight.sum(0).clamp_min(1e-12)
    alpha = options.common_weight
    delta = alpha * squared + (1 - alpha) * (e - mean).square()
    return torch.where(valid & (valid.sum(0) > 1), delta, squared)


def material_roi(label: Label, layout: ViewLayout, radius: int) -> Tensor:
    """在 layout 指定的图像上，以 label 中有效且在画面内的材料点为圆心，生成半径 radius 像素的圆盘并集。

    返回布尔掩码 [B,V,1,H,W]，重叠像素只计一次。遮挡和越界的中心不参与生成，坐标不传给解码器。
    """
    b, v, h, w = len(label.values), len(layout.view_ids), layout.height, layout.width
    xy, valid = _clean(label, (b, v, 19, 6, 2), (b, v, 19, 6))
    if type(radius) is not int or not 1 <= radius <= max(h, w):
        raise ValueError("Invalid radius in native pixels")
    x, y = xy.unbind(-1)
    valid = valid & (x >= 0) & (x <= w - 1) & (y >= 0) & (y <= h - 1)
    i, j, k, m = valid.nonzero(as_tuple=True)
    disk = torch.zeros((b, v, 1, h, w), device=xy.device, dtype=torch.bool)
    centers = xy[i, j, k, m].float()
    axis = torch.arange(-radius, radius + 1, device=xy.device)
    offsets = torch.cartesian_prod(axis, axis)
    points = centers.round().long()[:, None] + offsets
    col, row = points.unbind(-1)
    keep = (points - centers[:, None]).square().sum(-1) <= radius**2
    a, u = (keep & (col >= 0) & (col < w) & (row >= 0) & (row < h)).nonzero(
        as_tuple=True
    )
    disk[i[a], j[a], 0, row[a, u], col[a, u]] = True
    return disk


class DecoderLoss(_DecoderBlock):
    """训练侧入口。将解码输出和独立目标按根绑定对齐，分别计算物理、图像及指令损失，返回 LossReport。"""

    def __init__(
        self, config: DecoderConfig, loss_config: DecoderLossConfig | None = None
    ):
        """保存网络配置 config，读取可选 loss_config 或默认损失设置，并建立字段名到物理尺度的映射。"""
        super().__init__(config)
        self.options = loss_config or DecoderLossConfig()
        self.scales = dict(self.options.physical_scales)

    def _metric(self, stats, name, pred, truth, valid):
        """对字段 name 的预测 pred 与目标 truth 按 valid 计算原单位绝对误差，写入 stats。

        有尺度时另加无量纲 Huber 损失。缺尺度的有效字段只记录 MAE，并列入 unscaled。
        """
        diff = pred.float().masked_fill(~valid, 0) - truth.float().masked_fill(
            ~valid, 0
        )
        stats.add(name + "_mae", diff.abs(), valid, audit=True)
        scale = self.scales.get(name)
        if scale is None:
            if name + "_mae" in stats.metrics:
                stats.unscaled.append(name)
            return
        loss = F.huber_loss(
            diff / scale,
            torch.zeros_like(diff),
            delta=self.options.huber_delta,
            reduction="none",
        )
        stats.add(name, loss, valid, "observation" if name == "depth_m" else "entity")

    def _physical(self, stats, scene, t, binding):
        """按 binding 将 scene 的刚体和关系两端映射到 t 的教师顺序，把几何、存在性、语义和关系误差写入 stats。

        旋转和材料点沿用根时刻的对称代表。机器人运动学与控制器复制值单独记录误差，不重复优化。
        """
        geo = scene.geometry
        s = geo.state
        k = binding.teacher_to_slot.clamp_min(0)
        ok = binding.matched
        b = len(k)
        env = ok & (k < 16)
        for name, x in (
            ("origin_ref", s.origin_ref),
            ("velocity_ref", s.velocity_ref),
            ("omega_ref", s.omega_ref),
            ("com_ref", geo.com_ref),
            ("com_velocity_ref", geo.com_velocity_ref),
        ):
            label = getattr(t, name)
            if label is None:
                continue
            y, valid = _clean(label, (b, 19, 3))
            mask = valid & ok[..., None]
            if name in ("velocity_ref", "omega_ref", "com_velocity_ref"):
                mask = mask & _body(geo.velocity_valid, k)[..., None]
            pred = _body(x, k)
            stats.add(
                name + "_robot_mae",
                (pred - y).abs(),
                mask & ~env[..., None],
                audit=True,
            )
            self._metric(stats, name, pred, y, mask & env[..., None])
        if t.controller is not None:
            y, valid = _clean(t.controller, (b, 38))
            stats.add(
                "controller_abs",
                (s.controller - y).abs(),
                valid & s.controller_valid,
                audit=True,
            )
        if t.rotation_ref_from_body is not None:
            y, valid = _clean(t.rotation_ref_from_body, (b, 19, 3, 3), (b, 19))
            r = _body(s.rotation_ref_from_body, k)
            err = (r - y @ binding.symmetry).square().sum((-2, -1)) / 8
            stats.add("rotation", err, valid & env)
            stats.add("robot_rotation", err, valid & ok & ~env, audit=True)
            stats.counts["rotation_degenerate"] = (
                valid & ok & ~_body(geo.rotation_valid, k)
            ).sum()
        if t.material_points_ref is not None:
            y, valid = _clean(t.material_points_ref, (b, 19, 6, 3), (b, 19, 6))
            # 沿用匹配时选定的对称代表，按同一置换同步重排教师材料点及掩码。
            perm = binding.anchor_indices
            ix = perm.clamp_min(0)
            y = y.gather(2, ix[..., None].expand_as(y))
            mask = valid.gather(2, ix) & (perm >= 0) & ok[..., None]
            points = _body(geo.material_points_ref, k)
            stats.add(
                "robot_anchor_m",
                (points - y).norm(dim=-1),
                mask & ~env[..., None],
                audit=True,
            )
            self._metric(
                stats,
                "material_points_ref",
                points,
                y,
                (mask & env[..., None])[..., None].expand_as(y),
            )
        if t.existence is not None:
            y, valid = _clean(t.existence, (b, 19))
            # 对象清单完整且没有真实正例被拒配时，才能将剩余槽视作负例。
            # 清单不完整时仅监督已分配的正例。
            positive = valid & y.bool()
            complete = t.inventory_complete & ~(positive & ~ok).any(1)
            assigned = (F.one_hot(k, 19).bool() & (positive & ok)[..., None]).any(1)[
                :, :16
            ]
            present = geo.fixed.existence_logits[:, :16]
            stats.add(
                "existence",
                F.binary_cross_entropy_with_logits(
                    present, assigned.float(), reduction="none"
                ),
                assigned | complete[:, None],
            )
            stats.counts["known_objects"] = positive[:, :16].sum()
            stats.counts["matched_objects"] = (positive & env).sum()
        if t.predicates is not None and scene.relations.predicate_logits is not None:
            logits = scene.relations.predicate_logits
            y, valid = _clean(t.predicates, logits.shape)
            # 同时重排主语轴和宾语轴，保留有向关系 i → j 的顺序。
            pred = logits[
                torch.arange(b, device=k.device)[:, None, None],
                k[:, :, None],
                k[:, None, :],
            ]
            mask = (
                ok[:, :, None]
                & ok[:, None, :]
                & ~torch.eye(19, device=k.device, dtype=torch.bool)
            )
            stats.add(
                "relations",
                F.binary_cross_entropy_with_logits(pred, y.float(), reduction="none"),
                valid & mask[..., None],
            )
        sem = scene.semantics
        if sem.category_logits is not None and t.category is not None:
            y, valid = _clean(t.category, (b, 19))
            pred = _body(sem.category_logits, k)
            stats.add(
                "category",
                F.cross_entropy(pred.transpose(1, 2), y, reduction="none"),
                valid & ok,
            )
        if t.body_features is not None:
            y, valid = _clean(t.body_features, sem.body_features.shape, (b, 19))
            stats.add(
                "body_features",
                1
                - F.cosine_similarity(
                    _body(sem.body_features, k).float(), y.float(), dim=-1
                ),
                valid & ok,
            )

    def _images(self, stats, scene, t, binding):
        """将 scene 的图像预测与 t 中可用的 RGB、轴深、语义图和实例标注对齐，按分支向 stats 写入有效损失。

        binding 用于对象可见性和像素归属。材料点附近的 RGB 监督只依赖可见坐标，不需要稠密 ID 或匹配成功。
        """
        v = scene.views
        if v is None:
            return
        k = binding.teacher_to_slot.clamp_min(0)
        b = len(k)
        shape = (b, len(v.layout.view_ids), v.layout.height, v.layout.width)
        if v.depth_m is not None and t.depth_m is not None:
            y, valid = _clean(t.depth_m, v.depth_m.shape)
            if (y[valid] <= 0).any():
                raise ValueError("Valid axial depth must be positive")
            self._metric(stats, "depth_m", v.depth_m, y, valid)
        if v.rgb is not None and t.rgb is not None:
            y, valid = _clean(t.rgb, v.rgb.shape, v.rgb[:, :, :1].shape)
            if y.dtype != torch.uint8:
                raise ValueError("Use original uint8 RGB targets")
            e = v.rgb.float().masked_fill(~valid, 0) - y.float() / 255
            if self.options.rgb_loss == "delta_mse" and len(set(t.parent_ids)) != b:
                raise ValueError("delta_mse requires one root per independent parent")
            rgb = rgb_error_map(e, valid, self.options)
            stats.add("rgb", rgb, valid.expand_as(rgb), "observation")
            if self.options.point_rgb_weight and t.sparse_xy is not None:
                roi = valid & material_roi(
                    t.sparse_xy, v.layout, self.options.point_radius_px
                )
                # 局部颜色监督保留共同偏移的误差。全图使用 delta_mse 时，
                # 局部仍直接计算平方误差，避免共同偏色被减掉。
                local = e.square() if self.options.rgb_loss == "delta_mse" else rgb
                stats.add(
                    "point_rgb",
                    local,
                    roi.expand_as(rgb),
                    "observation",
                    self.options.point_rgb_weight,
                )
            if self.options.foreground_weight and t.instance_ids is not None:
                ids, labeled = _clean(t.instance_ids, shape)
                fg = valid & (labeled & (ids >= 0) & (ids < 19))[:, :, None]
                stats.add(
                    "foreground",
                    e.square() if self.options.rgb_loss == "delta_mse" else rgb,
                    fg.expand_as(rgb),
                    "observation",
                    self.options.foreground_weight,
                )
        p = scene.semantics.patch_features
        if p is not None and t.patch_features is not None:
            y, valid = _clean(t.patch_features, p.shape, p[:, :, :1].shape)
            # 按每层 384 维通道分别计算余弦距离，最后两轴仍为 6×6 空间网格。
            val = 1 - F.cosine_similarity(
                p.float().unflatten(2, (-1, 384)),
                y.float().unflatten(2, (-1, 384)),
                dim=3,
            )
            stats.add("patch_features", val, valid.expand_as(val), "observation")
        inst = v.instances
        if inst is None:
            return
        if inst.visible_logits is not None and t.visible is not None:
            y, valid = _clean(t.visible, inst.visible_logits.shape)
            vis = inst.visible_logits.gather(2, k[:, None].expand_as(y))
            stats.add(
                "visible",
                F.binary_cross_entropy_with_logits(vis, y.float(), reduction="none"),
                valid & binding.matched[:, None],
            )
        if inst.mask_logits is None:
            if t.sparse_xy is not None:
                _sparse_points(inst, t, binding, stats)
            return
        if t.instance_ids is None:
            return
        ids, labeled = _clean(t.instance_ids, shape)
        if ids.dtype != torch.long or (ids < 0).any() or (ids > 19).any():
            raise ValueError("Expected teacher IDs 0..19 plus explicit unknown mask")
        # 背景 19 映射到自身。被拒配的前景映射到 -1，随后从监督掩码排除。
        mapping = F.pad(binding.teacher_to_slot, (0, 1), value=19)
        index = mapping[torch.arange(b, device=k.device)[:, None, None, None], ids]
        labeled = labeled & (index >= 0)
        scores = inst.mask_logits.float().transpose(1, 2)
        stats.add(
            "instance",
            F.cross_entropy(scores, index.clamp_min(0), reduction="none"),
            labeled,
        )
        if self.options.dice_weight:
            p = scores.softmax(1)[:, :19] * labeled[:, None]
            truth = (
                F.one_hot(index.clamp_min(0), 20).movedim(-1, 1)[:, :19]
                * labeled[:, None]
            )
            mass = truth.sum((-1, -2))
            dice = 1 - (2 * (p * truth).sum((-1, -2)) + 1e-6) / (
                mass + p.sum((-1, -2)) + 1e-6
            )
            stats.add("dice", dice, mass > 0, weight=self.options.dice_weight)

    @staticmethod
    def _language(stats, g, t, binding):
        """按 t 的角色和意图标签监督目标输出 g，通过 binding 将教师引用转换为根槽位，写入 stats。

        仅有文本且标注有效的样本参与。等价单选合并概率，多选逐成员评分，只有明确空指称才选择空类。
        """
        if g is None:
            return
        b = len(g.present)
        for name, logits in (
            ("operation", g.operation_logits),
            ("goal_predicate", g.predicate_logits),
        ):
            label = getattr(t, name)
            if logits is not None and label is not None:
                y, valid = _clean(label, (b,))
                stats.add(
                    name,
                    F.cross_entropy(logits, y, reduction="none"),
                    valid & g.present,
                    "goal",
                )
        if t.role_kind is None:
            return
        kind, valid = _clean(t.role_kind, g.role_logits.shape[:2])
        valid = valid & g.present[:, None]
        stats.add(
            "role_kind",
            F.cross_entropy(g.role_logits.transpose(1, 2), kind, reduction="none"),
            valid,
            "goal",
        )
        if t.references is None:
            return
        r = t.references
        if r.values.dtype != torch.bool or r.valid.ndim not in (2, 3):
            raise ValueError(
                "Expected Boolean references with role or per-slot support"
            )
        ref, support = _clean(
            r,
            g.reference_logits.shape,
            kind.shape if r.valid.ndim == 2 else g.reference_logits.shape,
        )
        support = support[..., None].expand_as(ref) if support.ndim == 2 else support
        # 引用候选使用教师编号。只在明确标注为空时设置索引 16，
        # 避免把拒配或未解出的别名误解为指令没有目标。
        ids = binding.teacher_to_slot[:, :16]
        mapped = F.one_hot(ids.clamp_min(0), 16).bool() & binding.matched[:, :16, None]
        choices = (ref[:, :, :16, None] & mapped[:, None]).any(2)
        choices = F.pad(choices, (0, 1))
        choices[..., 16] = (kind == 3) & ref[..., 16]
        if (valid & (kind == 1) & ref[..., 16]).any() or (
            valid & (kind == 3) & ref[..., :16].any(-1)
        ).any():
            raise ValueError("Inconsistent explicit null reference")
        mask = valid & ((kind == 1) | (kind == 3)) & choices.any(-1)
        # 被排除的角色也要避免对整行负无穷求 logsumexp，以免产生无效梯度。
        lp = (
            g.reference_logits.float()
            .log_softmax(-1)
            .masked_fill(~(choices | ~mask[..., None]), -torch.inf)
        )
        stats.add("reference", -lp.logsumexp(-1), mask, "goal")
        score = g.member_logits.gather(
            2, ids[:, None].expand_as(ref[..., :16]).clamp_min(0)
        )
        mask = (
            (valid & (kind == 2))[..., None]
            & support[..., :16]
            & binding.matched[:, None, :16]
        )
        stats.add(
            "members",
            F.binary_cross_entropy_with_logits(
                score, ref[..., :16].float(), reduction="none"
            ),
            mask,
            "goal",
        )

    def forward(
        self, output: DecoderOutput, targets: DecoderTargets, binding: RootBinding
    ) -> LossReport:
        """检查 output、targets 和 binding 的身份与时间一致性，在关闭自动混合精度的环境下分组计算 LossReport。

        若 total 为 None，调用方应跳过参数更新。若明确要求的监督项未激活，启用梯度时会报错。
        """
        _check_targets(output.scene, targets, binding)
        stats = _Reductions(targets, self.options)
        with torch.autocast(
            device_type=output.scene.features.memory.device.type, enabled=False
        ):
            self._physical(stats, output.scene, targets, binding)
            self._images(stats, output.scene, targets, binding)
            self._language(stats, output.goal, targets, binding)
        return stats.report()
