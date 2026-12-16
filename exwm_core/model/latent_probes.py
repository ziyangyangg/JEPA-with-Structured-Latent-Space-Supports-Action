"""EX-WM 表征对照实验工具，包含投影采样、支持回合去重、观测基线和可选条件读出探针。

三条读出路径共享 ProbeInput 和 ReadoutProbe
    encoder.EncoderOutput + WindowEvidence → full_observation → 192 维全量观测行
    全量观测 → PerceiverBaseline → 32 行、每行 96 维的通用压缩结果
    latent_formation 的 StructuredLatent 或 CompiledWorld → probe_input → 96 维读出行

对照实验应使用同一份冻结的编码结果和同源证据。原生机器人字段和旋转约定复用
latent_physics.py。sadl_rows 只在损失侧读取投影前后特征和外部母样本编号，
这些编号及教师信息不进入隐表征。此文件未实现任务训练循环。
"""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .encoder import D, EncoderOutput, ObservationTokens
from .latent_formation import (
    CompiledWorld,
    FormationOutput,
    LatentFormationConfig,
    StructuredLatent,
    TokenRouter,
    WindowEvidence,
)
from .latent_physics import columns, measured_robot


@dataclass(frozen=True)
class ProjectionBatch:
    """保存同一槽位在不同母样本上的投影输入 hidden、输出 endpoint、原批次行号、槽号和可用标记。

    特征保留计算图。usable 为假时应同时跳过 D、S 两项损失并记录行数。
    """

    hidden: Tensor  # [n,192]，保留编码和成形计算图
    endpoint: Tensor  # 实体 [n,78] 或视觉 [n,96]，保留梯度路径
    rows: Tensor  # int64 [n]，仅供诊断的原批次行号
    slot: int  # 组内槽位索引，不代表语义类别
    usable: bool  # 为假时跳过 D 和 S 两项，记录 len(rows)


def sadl_rows(
    output: FormationOutput,
    mothers: Tensor,
    eligible: Tensor,
    *,
    step: int,
    visual: bool = False,
    minimum: int = 2,
) -> ProjectionBatch:
    """从带 aux 的 output 中取同一槽位的投影前后特征，按 mothers [B] 去重，返回 ProjectionBatch。

    eligible [B,K] 给出外部资格掩码。visual 选择 8 个视觉查询或默认的 16 个实体，
    step % K 指定槽位。每个母样本只取第一条合格记录，顺序由外部采样器打乱。
    少于 minimum 条时标记不可用，保留实际行数，不混入其他槽位。
    """
    if output.aux is None:
        raise ValueError("SADL requires return_aux=True")
    b = len(output.latent.values)
    k = 8 if visual else 16
    if (
        eligible.shape != (b, k)
        or eligible.dtype != torch.bool
        or mothers.shape != (b,)
        or mothers.dtype != torch.long
        or minimum < 2
        or step < 0
    ):
        raise ValueError(
            "Expected int64 mother keys and a bool [B,K] qualification mask"
        )
    slot = step % k
    selected = eligible[:, slot]
    index = torch.arange(b, device=mothers.device)
    prior = (mothers[:, None] == mothers[None, :]) & (index[:, None] > index[None, :])
    rows = (selected & ~(prior & selected[None, :]).any(1)).nonzero(as_tuple=True)[0]
    h = output.aux.pre_projection[rows, slot if visual else 8 + slot]
    z = output.latent.visual if visual else output.latent.entities.content
    return ProjectionBatch(h, z[rows, slot], rows, slot, rows.numel() >= minimum)


def check_support_keys(keys: Sequence[Hashable]) -> None:
    """检查同一决策根下的来源键 keys（回合、区间起止）是否重复，重复时抛出 ValueError。

    键由数据加载端提供，独立重置后的相似图像可以共存。显式重复支持的对照实验可跳过此检查。
    """
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate support episode/interval within a root")


@dataclass(frozen=True)
class ProbeInput:
    """用 values [B,N,W] 与可读掩码 valid [B,N] 统一表示探针输入。全量观测 W=192，压缩后 W=96。"""

    values: Tensor  # FP32 [B,N,W]，全量输入 W=192，压缩后 W=96
    valid: Tensor  # bool [B,N]，True 表示可读


def probe_input(source: StructuredLatent | CompiledWorld) -> ProbeInput:
    """将 source 转成宽度为 96 的 ProbeInput，方便比较物理编译前后的信息保留程度。

    StructuredLatent 直接使用全部 32 行。CompiledWorld 从初值与固定条件重组 19 个刚体、
    1 个控制器和 4 个上下文行，保留每个刚体的整行拓扑分数。根时刻控制器有效位即观测位。
    刚体行超宽会报错，以免截断字段。两种输出的所有行均标为可读。
    """
    if isinstance(source, StructuredLatent):
        x = source.values
    else:
        d, c = source.initial, source.fixed
        bodies = torch.cat(
            [
                d.origin_ref,
                columns(d.rotation_ref_from_body),
                d.velocity_ref,
                d.omega_ref,
                c.com_offset_local,
                c.anchors_local.flatten(-2),
                c.object_condition,
                c.existence_logits[..., None],
                c.topology_logits,
            ],
            -1,
        )
        if bodies.size(-1) > 96:
            raise ValueError("A wider compiler requires a wider matched probe")
        robot = F.pad(
            torch.cat([d.controller, d.controller_valid.float()], -1), (0, 20)
        )
        x = torch.cat(
            (F.pad(bodies, (0, 96 - bodies.size(-1))), robot[:, None], c.context), 1
        )
    return ProbeInput(x, torch.ones(x.shape[:2], dtype=torch.bool, device=x.device))


class ReadoutProbe(nn.Module):
    """用单个查询对 ProbeInput 做掩码注意力池化，再用小网络读出结果，可用候选命令或任务向量调节查询。"""

    def __init__(self, output_width: int, *, width: int = 96, condition_width: int = 0):
        """按输入行宽 width 和预测维数 output_width 创建查询、四头注意力与读出网络。

        condition_width 大于零时，为每个样本的条件向量建立到查询空间的线性映射。
        """
        super().__init__()
        self.query = nn.Parameter(torch.randn(1, 1, width) * 0.02)
        self.condition = nn.Linear(condition_width, width) if condition_width else None
        self.pool = nn.MultiheadAttention(width, 4, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(width, 128), nn.GELU(), nn.Linear(128, output_width)
        )

    def forward(self, x: ProbeInput, condition: Tensor | None = None) -> Tensor:
        """从 x 的 [B,N,W] 特征中仅读取有效行，按配置将 condition [B,C] 加入查询。

        返回未经任务后处理的预测 [B,output_width]。条件的提供情况须与构造时的配置一致。
        """
        q = self.query.expand(len(x.values), -1, -1)
        if (condition is None) != (self.condition is None):
            raise ValueError("Supply the configured probe condition")
        if self.condition is not None:
            q = q + self.condition(condition)[:, None]
        kv = x.values.masked_fill(~x.valid[..., None], 0)
        out, _ = self.pool(q, kv, kv, key_padding_mask=~x.valid, need_weights=False)
        return self.head(out[:, 0])


@dataclass(frozen=True)
class FullObservation:
    """保存未压缩的观测 rows 和当前末边界的 controller [B,76]，后者由 38 个数值及其有效位组成。"""

    rows: ProbeInput  # [B,N_total,192]，编码行和原生数值记录
    controller: Tensor  # [B,76]，当前末边界的 R0 数值及有效位


def full_observation(
    encoded: EncoderOutput,
    *,
    current: WindowEvidence,
    support: tuple[WindowEvidence, ...] = (),
    geometry_mode: str = "G0",
) -> FullObservation:
    """按顺序配对 encoded 与 current、support 证据，返回用于全量读出和通用压缩的 FullObservation。

    每回合拼入编码行、原单位本体字段、掩码和时钟。geometry_mode 为 G1 时追加逐格几何。
    回合序号 0 表示当前窗口，1 到 M 表示支持采集顺序，不携带仿真身份。
    """
    if len(support) != len(encoded.support):
        raise ValueError("Mismatched support metadata")
    route = TokenRouter(LatentFormationConfig(geometry_mode=geometry_mode))
    values, masks = [], []

    def add(x: Tensor, valid: Tensor):
        """将 x 末维补零到 192，按 valid 清空不可读行，把特征与掩码分别加入外层列表。"""
        values.append(
            F.pad(x.float(), (0, D - x.size(-1))).masked_fill(~valid[..., None], 0)
        )
        masks.append(valid)

    def append(tokens: ObservationTokens, ev: WindowEvidence, i: int):
        """用 ev 对齐单回合 tokens，追加带序号 i 的编码、原生记录和可选几何，返回末边界控制器值及掩码。"""
        ep = route(
            tokens,
            ev,
            interface=encoded.interface,
            reference_frame=encoded.reference_frame,
        )
        x, ok, _, _ = measured_robot(ep.physical)
        # 在编码行的末通道加上固定回合标记，在原生记录中也显式写入。
        # 0 表示当前回合，1 至 M 按采集顺序标记更早的独立回合。
        tag = tokens.values.new_zeros(D, dtype=torch.float32)
        tag[-1] = float(i)
        add(tokens.values.float() + tag, tokens.valid)
        r = ep.physical
        measured = ep.states.valid | F.pad(ep.commands.valid, (1, 0))
        native = torch.cat(
            [
                x,
                ok.float(),
                r.time_s.float()[..., None],
                r.time_s.new_full((*x.shape[:2], 1), float(i)).float(),
                torch.where(
                    r.state_valid & ep.states.valid[..., None], r.state.float(), 0.0
                ),
            ],
            -1,
        )
        add(native, measured)
        for anchor in ep.anchors:
            g = anchor.geometry
            if g is not None:
                meta = anchor.tokens
                add(
                    torch.cat(
                        [
                            g.surface_ref,
                            g.origin_ref,
                            g.ray_ref,
                            g.coverage[..., None],
                            g.spread_m[..., None],
                            g.point_valid.float()[..., None],
                            meta.grid_xy,
                            meta.view_id.float()[..., None],
                            meta.time_s[..., None],
                            g.coverage.new_full((*g.coverage.shape, 1), float(i)),
                        ],
                        -1,
                    ),
                    g.ray_valid,
                )
        return torch.cat((x[:, -1], ok[:, -1].float()), -1)

    controller = append(encoded.current, current, 0)
    for i, (tokens, ev) in enumerate(zip(encoded.support, support, strict=True), 1):
        append(tokens, ev, i)
    return FullObservation(
        ProbeInput(torch.cat(values, 1), torch.cat(masks, 1)), controller
    )


class PerceiverBaseline(nn.Module):
    """将 FullObservation 压缩为 [B,32,96]，供同容量对照。自由行没有刚体字段约束，不能传给物理编译器。

    默认保留控制器的 38 个原生数值和 38 个有效位，可关闭这一选项。相同输出大小不保证相同计算量。
    """

    def __init__(self, *, copy_controller: bool = True, layers: int = 2):
        """创建 32 个查询、交叉注意力、layers 层自注意力与输出投影。copy_controller 控制是否复制控制器字段。"""
        super().__init__()
        self.copy_controller = copy_controller
        self.queries = nn.Parameter(torch.randn(1, 32, D) * 0.02)
        self.read = nn.MultiheadAttention(D, 6, batch_first=True)
        self.mix = nn.ModuleList(
            nn.TransformerEncoderLayer(
                D,
                6,
                384,
                activation="gelu",
                norm_first=True,
                dropout=0.0,
                batch_first=True,
            )
            for _ in range(layers)
        )
        self.out = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, 96))

    def forward(self, obs: FullObservation) -> ProbeInput:
        """查询 obs 中的可读行并混合、投影至 96 维。按 copy_controller 决定是否替换第 24 号行的前 76 维。

        返回 32 行均可读的 ProbeInput，供与结构化表征使用同等条件和读出预算的探针评估。
        """
        x = obs.rows
        q = self.queries.expand(len(x.values), -1, -1)
        read, _ = self.read(
            q, x.values, x.values, key_padding_mask=~x.valid, need_weights=False
        )
        h = q + read
        for layer in self.mix:
            h = layer(h)
        z = self.out(h).float()
        if self.copy_controller:
            c = torch.cat([obs.controller, z[:, 24, 76:]], -1)
            z = torch.cat([z[:, :24], c[:, None], z[:, 25:]], 1)
        return ProbeInput(z, x.valid.new_ones(z.shape[:2]))
