"""EX-WM 隐表征使用的可微运动学和机器人字段转换函数。所有函数都直接处理张量。

数据流
    encoder.RobotHistory → measured_robot → 每个边界的控制器值、有效位、部件状态和锁定掩码
    L3 关节位置与速度 → l3_parts → 手掌、左指、右指的位姿、速度和局部质心偏移
    刚体状态与时间差 → advance → 下一次观测校正之前的运动先验

latent_formation.py 用这些函数构造历史状态、更新姿态和编译物理初值。
latent_probes.py 复用相同的字段布局和旋转表示。这里不读标签、回合编号、
仿真器内部状态或标定文件。请用 FP32 或 FP64，角度单位为弧度，位姿左乘列向量。
除标有 local 的量外，向量使用观测参考系。L3 默认安装位姿使用其世界坐标系。

L3 定义见 Code/L3_v2/{world.py,drivers/}。Panda 固定连杆变换来自
drivers/panda_params.json（Menagerie Panda，Apache-2.0，许可见
Code/L3_v2/drivers/LICENSE-Panda），不适用于 D293。
"""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F

from .encoder import RobotHistory, RobotInterface


def columns(r: Tensor) -> Tensor:
    """从局部系到参考系的旋转矩阵 r [...,3,3] 中依次取前两列，展平为 [...,6]。"""
    return r[..., :2].transpose(-1, -2).flatten(-2)


def rotation(x: Tensor) -> Tensor:
    """将 x [...,6] 中的两个列向量正交化，用叉乘补齐第三列，返回 [...,3,3]。

    首向量或正交化后的第二向量过短时，以单位矩阵作为退化输入的回退值。
    """
    a, b = x.split(3, -1)
    u = F.normalize(a, dim=-1, eps=1e-6)
    v = b - (b * u).sum(-1, keepdim=True) * u
    ok = (a.square().sum(-1) > 1e-12) & (v.square().sum(-1) > 1e-12)
    v = F.normalize(v, dim=-1, eps=1e-6)
    r = torch.stack((u, v, torch.linalg.cross(u, v)), dim=-1)
    return torch.where(
        ok[..., None, None], r, torch.eye(3, device=x.device, dtype=x.dtype)
    )


def so3_exp(w: Tensor) -> Tensor:
    """把空间旋转向量 w [...,3] 映射为左乘的旋转增量 [...,3,3]，小角度下用级数避免除零。"""
    x, y, z = w.unbind(-1)
    o = torch.zeros_like(x)
    k = torch.stack((o, -z, y, z, o, -x, -y, x, o), -1).unflatten(-1, (3, 3))
    t2 = w.square().sum(-1)[..., None, None]
    # where 的两个分支都会计算，需要同时避免反向传播遇到 0/0。
    t = t2.clamp_min(1e-8).sqrt()
    a = torch.where(t2 < 1e-6, 1 - t2 / 6 + t2.square() / 120, t.sin() / t)
    b = 0.5 * (torch.sin(t / 2) / (t / 2)).square()
    b = torch.where(t2 < 1e-6, 0.5 - t2 / 24 + t2.square() / 720, b)
    return torch.eye(3, device=w.device, dtype=w.dtype) + a * k + b * (k @ k)


def so3_log(r: Tensor) -> Tensor:
    """求旋转矩阵 r [...,3,3] 的主值对数，返回空间旋转向量 [...,3]。

    接近 π 时通过对称部分估计旋转轴，尽可能用反对称部分确定符号。恰为 π 时轴的符号有歧义。
    """
    u = (r - r.transpose(-1, -2)) * 0.5
    v = torch.stack([u[..., 2, 1], u[..., 0, 2], u[..., 1, 0]], -1)
    s = torch.linalg.vector_norm(v, dim=-1, keepdim=True)
    c = (r.diagonal(dim1=-2, dim2=-1).sum(-1, keepdim=True) - 1) * 0.5
    angle = torch.atan2(s, c)
    # 角度为 π 时反对称部分消失。从对称的旋转轴投影矩阵中取最强的一列，
    # 若反对称部分仍有足够信息，再用它确定方向符号。
    eye = torch.eye(3, device=r.device, dtype=r.dtype)
    p = (r + r.transpose(-1, -2)) * 0.5 - c[..., None] * eye
    ix = p.diagonal(dim1=-2, dim2=-1).argmax(-1, keepdim=True)
    axis = p.gather(-1, ix[..., None].expand(*ix.shape[:-1], 3, 1)).squeeze(-1)
    axis = F.normalize(axis, dim=-1, eps=1e-6)
    axis = torch.where((axis * v).sum(-1, keepdim=True) < 0, -axis, axis)
    factor = torch.where(s < 1e-5, 1 + s.square() / 6, angle / s.clamp_min(1e-6))
    return torch.where(c < -0.9999, angle * axis, factor * v)


def advance(p: Tensor, dt: Tensor, rates: Tensor, mode: str) -> Tensor:
    """将刚体状态 p [B,L,18] 按每个样本的 dt [B] 秒向前推进，返回相同布局的状态。

    mode 为 static 时保持原值，constant_velocity 保持速度，damped 使用 rates 末维
    的线速度和角速度衰减率（每秒）积分位移与旋转。非正时间差保持原值，局部质心偏移不变。
    """
    if mode == "static":
        return p
    # 线速度和角速度分别衰减，衰减率单位为每秒。
    t = dt[:, None, None].to(p)
    rates = rates.to(p) if mode == "damped" else torch.zeros_like(rates).to(p)
    scale = torch.exp(-t * rates)
    length = torch.where(
        rates > 1e-6, -torch.expm1(-t * rates) / rates.clamp_min(1e-6), t
    )
    o, r, v, w, d = p.split((3, 6, 3, 3, 3), -1)
    step = so3_exp(w * length[..., 1:2]) @ rotation(r)
    q = torch.cat(
        [
            o + length[..., :1] * v,
            columns(step),
            scale[..., :1] * v,
            scale[..., 1:2] * w,
            d,
        ],
        -1,
    )
    return torch.where(t > 0, q, p)


def _panda(q: Tensor, dq: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """输入 L3_R1 七个臂关节的角度 q 和角速度 dq [...,7]，按连杆顺序累积变换和关节转轴。

    返回世界系工具中心位置、旋转矩阵、线速度和角速度。线速度由各关节对工具中心的贡献相加。
    """
    # 连杆 i 先做固定平移和绕 x 轴的固定旋转，再绕局部 z 轴旋转 q_i。
    offsets = q.new_tensor(
        [
            [0, 0, 0.333],
            [0, 0, 0],
            [0, -0.316, 0],
            [0.0825, 0, 0],
            [-0.0825, 0.384, 0],
            [0, 0, 0],
            [0.088, 0, 0],
            [0, 0, 0.210],
        ]
    )
    signs = q.new_tensor([0, -1, 1, 1, -1, 1, 1])
    fixed = torch.stack(
        [
            torch.ones_like(signs),
            signs * 0,
            signs * 0,
            signs * 0,
            1 - signs.abs(),
            -signs,
            signs * 0,
            signs,
            1 - signs.abs(),
        ],
        -1,
    ).reshape(7, 3, 3)
    c, s = q.cos(), q.sin()
    zero = torch.zeros_like(c)
    hinge = torch.stack(
        (c, -s, zero, s, c, zero, zero, zero, torch.ones_like(c)), -1
    ).unflatten(-1, (3, 3))
    local = fixed @ hinge
    pos = q.new_tensor([-0.42, 0, 0.01])
    r = torch.eye(3, device=q.device, dtype=q.dtype)
    origins, axes = [], []
    for i in range(7):
        pos = pos + r @ offsets[i]
        r = r @ local[..., i, :, :]
        origins.append(pos.expand_as(r[..., 0]))
        axes.append(r[..., 2])
    pos = pos + r @ offsets[-1]
    r = r * q.new_tensor([1, -1, -1])  # 工具中心绕自身 X 轴固定旋转半圈。
    spin = torch.stack(axes, -2) * dq[..., None]  # [...,7,3]，各关节的角速度贡献
    arm = pos[..., None, :] - torch.stack(origins, -2)
    return pos, r, torch.linalg.cross(spin, arm).sum(-2), spin.sum(-2)


def l3_parts(
    q: Tensor, dq: Tensor, interface: RobotInterface, *, tcp: Tensor | None = None
) -> Tensor:
    """由 interface、关节坐标 q 和速度 dq [...,m] 计算手掌及左右手指的状态 [...,3,18]。

    L3_P 的 m=5，L3_R1 的 m=9。可选 tcp [...,9] 给出实测位置和旋转前两列，
    用于对齐位姿和旋转速度向量。缺省采用 L3 标称世界系安装位姿。
    两指分别使用末两个关节的位移与速度，线速度还包括手掌旋转产生的分量。
    """
    if interface == "L3_P":
        pos = q[..., :3]
        r = torch.eye(3, device=q.device, dtype=q.dtype).expand(*pos.shape, 3)
        v = dq[..., :3]
        omega = torch.zeros_like(v)
        hand_com = 0.042
    elif interface == "L3_R1":
        pos, r, v, omega = _panda(q[..., :7], dq[..., :7])
        hand_com = 0.047
    else:
        raise ValueError("Only the two L3 interfaces share this gripper")
    if tcp is not None:
        measured = rotation(tcp[..., 3:9])
        ref_from_world = measured @ r.transpose(-1, -2)
        v = (ref_from_world @ v[..., None]).squeeze(-1)
        omega = (ref_from_world @ omega[..., None]).squeeze(-1)
        pos, r = tcp[..., :3], measured
    signs = q.new_tensor([1.0, -1.0])
    y = r[..., None, :, 1]
    lever = y * ((q[..., -2:] + 0.006) * signs)[..., None]
    speed = y * (dq[..., -2:] * signs)[..., None] + torch.linalg.cross(
        omega[..., None, :], lever
    )
    origins = torch.cat((pos[..., None, :], pos[..., None, :] + lever), -2)
    velocity = torch.cat((v[..., None, :], v[..., None, :] + speed), -2)
    com = q.new_tensor([[0, 0, hand_com], [0, 0, 0.004], [0, 0, 0.004]]).expand_as(
        origins
    )
    return torch.cat(
        [
            origins,
            columns(r)[..., None, :].expand(*origins.shape[:-1], 6),
            velocity,
            omega[..., None, :].expand_as(origins),
            com,
        ],
        -1,
    )


def l3_anchors(like: Tensor) -> Tensor:
    """沿用 like 的设备和类型，返回手掌与两指在各自局部系内的碰撞几何极点 [3,6,3]，先正轴后负轴。"""
    radii = like.new_tensor(
        [[0.023, 0.055, 0.014], [0.009, 0.006, 0.022], [0.009, 0.006, 0.022]]
    )
    origin = like.new_tensor([[0, 0, 0.042], [0, 0, 0], [0, 0, 0]])
    axes = torch.diag_embed(radii)
    return origin[:, None] + torch.cat((axes, -axes), 1)


def controller_mask(interface: RobotInterface, device: torch.device) -> Tensor:
    """按 interface 在 device 上构造 [38] 布尔掩码，标记接口支持的坐标，实际观测情况另由有效位表示。"""
    layout = {
        "D293_OSC": (9, 0, 0, 0, 7),
        "L3_P": (5, 5, 4, 5, 4),
        "L3_R1": (9, 9, 4, 9, 4),
    }
    widths = (9, 9, 4, 9, 7)
    return torch.tensor(
        [
            i < n
            for n, w in zip(layout[interface], widths, strict=True)
            for i in range(w)
        ],
        device=device,
        dtype=torch.bool,
    )


def measured_robot(robot: RobotHistory) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """将 robot 的原生状态和已结束的命令对齐到 S 个边界，按行及字段掩码清理缺失值。

    依次返回控制器值及有效位 [B,S,38]、部件状态及锁定掩码 [B,S,3,18]。
    D293 只锁定实测工具位姿，L3 用关节运动学求出三个部件。此处不跨时间填补缺测，
    未锁定的部件字段不能当作实测值。边界 j 使用刚在该处结束的命令。
    """
    state_ok, command_ok = robot.row_masks()
    valid = robot.state_valid & state_ok[..., None]
    x = torch.where(valid, robot.state.float(), 0.0)
    # 边界 j 对应刚结束的命令，下一条命令尚未执行。
    u = F.pad(
        torch.where(command_ok[..., None], robot.actions.float(), 0.0), (0, 0, 1, 0)
    )
    um = F.pad(robot.action_valid & command_ok[..., None], (0, 0, 1, 0))
    if not (x.isfinite().all() & u.isfinite().all()):
        raise ValueError("Non-finite measured robot field")
    row = state_ok[..., None, None]
    if robot.interface == "D293_OSC":
        q = torch.cat((x[..., :7], x[..., 16:18]), -1)
        values = torch.cat((F.pad(q, (0, 22)), u), -1)
        mask = torch.cat((F.pad(state_ok[..., None].expand_as(q), (0, 22)), um), -1)
        # D293 仅直接观测工具位姿，两指坐标系需要独立的工具标定。
        # 带符号的手指位移不能直接套用 L3 的几何偏移。
        tcp = x[..., 7:16]
        parts = F.pad(tcp[..., None, :], (0, 9, 0, 2))
        locked = F.pad(row.expand_as(tcp[..., None, :]), (0, 9, 0, 2))
    else:
        m = 5 if robot.interface == "L3_P" else 9
        q, dq, tcp, _latch, _effort = x.split([m, m, 9, 4, m], -1)

        def pack(a, b):
            """将 L3 状态 a 和对齐后的命令 b 按 q、dq、锁存目标、上次力、命令补齐到 38 维，数值与掩码共用。"""
            return torch.cat(
                [
                    F.pad(a[..., :m], (0, 9 - m)),
                    F.pad(a[..., m : 2 * m], (0, 9 - m)),
                    a[..., 2 * m + 9 : 2 * m + 13],
                    F.pad(a[..., -m:], (0, 9 - m)),
                    F.pad(b, (0, 3)),
                ],
                -1,
            )

        values, mask = pack(x, u), pack(valid, um)
        parts = l3_parts(q, dq, robot.interface, tcp=tcp)
        locked = row.expand_as(parts)
    return values, mask, parts, locked
