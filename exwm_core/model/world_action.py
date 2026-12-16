"""V9 joint generation for the D293 OSC port. One Transformer, four masks.

Inputs: a causal StepRoot, optional frozen InstructionTokens, and noisy streams.
A = H native arm increments normalized per channel. Jaw is a Bernoulli readout.
W = the eight visual rows of the future latent at K selected boundaries. A
draft has no controller state, object IDs, executed branch or physical receipt.
For a complete action-conditioned Z, run Predictor on the returned commands.

Rows in Stored Z are [8 visual,16 entities,controller,3 hand,4 context].
TokenProjection returns [8 visual,16 entities,3 hand,controller,4 context].
Do not apply Z row numbers to the projected robot or an unordered slot.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .decoder import InstructionTokens
from .predictor import StepRoot
from .predictor_v9 import CommandBatch, PredictorConfig, TokenProjection, WorldState


@dataclass(frozen=True)
class WorldActionConfig:
    """The first mask bit lets A read W. The second lets W read A."""

    mode: Literal["M00", "M01", "M10", "M11"] = "M00"
    horizon: int = 8  # H native commands, one every 50 ms
    future_steps: tuple[int, ...] = (2, 8)  # K boundaries after H0
    width: int = 192
    heads: int = 6
    layers: int = 3
    text_width: int = 1024
    environment_geometry: bool = True  # paired readout ablation, same weights

    def __post_init__(self):
        dims = (self.horizon, self.width, self.heads, self.layers, self.text_width)
        if (
            any(type(d) is not int or d < 1 for d in dims)
            or self.horizon > 8
            or self.width % self.heads
            or self.mode not in ("M00", "M01", "M10", "M11")
        ):
            raise ValueError("Invalid dimensions, D293 horizon or mask")
        f = self.future_steps
        if (
            not f
            or tuple(sorted(set(f))) != f
            or any(type(h) is not int or not 1 <= h <= self.horizon for h in f)
        ):
            raise ValueError("Use distinct increasing future boundaries within H1..H")


@dataclass(frozen=True)
class Streams:
    """Continuous noisy data or velocities in normalized coordinates."""

    arm: Tensor | None  # [B,H,6], native OSC xyz and rotation channels
    visual: Tensor | None  # [B,K,8,96], future visual latent rows, never pixels


@dataclass(frozen=True)
class FlowPrediction:
    """Velocity from noise at s=0 to data at s=1. Jaw has no Gaussian state."""

    velocity: Streams
    close_logit: Tensor | None  # [B,H] signed classifier logit for jaw +1


@dataclass(frozen=True)
class ActionChunk:
    """Unexecuted proposal. Never use it as an executed branch or BC receipt."""

    commands: Tensor  # FP32 [B,H,7], bounded native OSC6 plus -1 open / +1 close
    close_probability: Tensor  # [B,H], read from the final velocity evaluation
    visual: Tensor | None  # [B,K,8,96] task draft in teacher coordinates

    def query(self, length: int | None = None) -> CommandBatch:
        """Pack the chosen prefix as ONE numerical candidate per root, preserving AD."""
        n = self.commands.shape[1] if length is None else length
        if type(n) is not int or not 1 <= n <= self.commands.shape[1]:
            raise ValueError("Requested prefix outside generated commands")
        u = self.commands[:, None, :n]
        return CommandBatch(
            u, u.new_full(u.shape[:-1], 0.05), torch.ones_like(u[..., 0], dtype=torch.bool)
        )


class _Layer(nn.Module):
    """Pre-norm SDPA block. Context and both streams reuse the same weights."""

    def __init__(self, d: int, heads: int):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 3 * d))
        self.out = nn.Linear(d, d)
        self.ff = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d)
        )

    def split(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """[B,L,D] -> three [B,heads,L,D/heads] tensors."""
        qkv = self.qkv(x).unflatten(-1, (3, self.heads, -1))
        return qkv.permute(2, 0, 3, 1, 4).unbind(0)

    def update(self, x: Tensor, q: Tensor, k: Tensor, v: Tensor, keep: Tensor) -> Tensor:
        """True means readable. Every query always has the 32 H0 rows available."""
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=keep)
        x = x + self.out(y.transpose(1, 2).flatten(2))
        return x + self.ff(x)


@dataclass(frozen=True)
class _Context:
    """One decision only. K/V retain their graphs during joint training."""

    layers: tuple[tuple[Tensor, Tensor], ...]
    valid: Tensor  # bool [B,32+L] for H0 and optional words


class WorldAction(nn.Module):
    """Shared context + joint Flow. No physical rollout in the fast action path.

    Pass projection=predictor.tokens to share only the pre-action projection
    with physical F. Register shared parameters once in the optimizer. Without
    that argument the model is independent of the four archived predictors.
    """

    def __init__(
        self, cfg: WorldActionConfig | None = None, *, projection: TokenProjection | None = None
    ):
        super().__init__()
        cfg = cfg or WorldActionConfig()
        self.cfg = cfg
        d = cfg.width
        self.projection = (
            projection
            if projection is not None
            else TokenProjection(PredictorConfig(width=d, heads=cfg.heads))
        )
        if self.projection.role.embedding_dim != d:
            raise ValueError("Shared projection and policy widths differ")
        self.text = nn.Sequential(nn.LayerNorm(cfg.text_width), nn.Linear(cfg.text_width, d))
        self.arm = nn.Linear(6, d)
        self.visual = nn.Linear(96, d)
        self.step = nn.Embedding(cfg.horizon + 1, d)
        self.slot = nn.Embedding(8, d)  # visual queries have fixed roles, entities do not
        self.clock = nn.Sequential(nn.Linear(1, d), nn.SiLU(), nn.Linear(d, d))
        self.blocks = nn.ModuleList(_Layer(d, cfg.heads) for _ in range(cfg.layers))
        self.norm = nn.LayerNorm(d)
        self.read_arm = nn.Linear(d, 7)  # 6 velocities and 1 Bernoulli logit
        self.read_visual = nn.Linear(d, 96)
        # Fit-only statistics, persisted in state_dict. Identity is a test default.
        for name, dim in (("arm", 6), ("visual", 96)):
            self.register_buffer(name + "_center", torch.zeros(dim))
            self.register_buffer(name + "_scale", torch.ones(dim))
        self.register_buffer("ticks", torch.tensor(cfg.future_steps), persistent=False)
        h = cfg.horizon
        n = h + 8 * len(cfg.future_steps)
        keep = torch.ones(n, n, dtype=torch.bool)
        keep[:h, h:] = cfg.mode[1] == "1"
        keep[h:, :h] = cfg.mode[2] == "1"
        self.register_buffer("joint_keep", keep, persistent=False)

    @torch.no_grad()
    def calibrate(self, name: Literal["arm", "visual"], center: Tensor, scale: Tensor):
        """Install per-coordinate train-fold scales, never estimate from a query batch."""
        if name not in ("arm", "visual"):
            raise ValueError("Unknown stream")
        c, s = getattr(self, name + "_center"), getattr(self, name + "_scale")
        if (
            center.shape != c.shape
            or scale.shape != s.shape
            or not center.isfinite().all()
            or not scale.isfinite().all()
            or (scale <= 0).any()
        ):
            raise ValueError("Expected finite centers and positive channel scales")
        c.copy_(center)
        s.copy_(scale)

    def _context(self, root: StepRoot, language: InstructionTokens | None) -> _Context:
        """Project the causal H0 once. Neither clean nor noisy futures can write K/V."""
        if root.latent.interface != "D293_OSC":
            raise ValueError("Only D293_OSC has a policy adapter and a binary jaw")
        x, c = WorldState.lift(root), root.snapshot.fixed
        b = len(x.visual)
        if not self.cfg.environment_geometry:
            # Hide the explicit environment pose, motion, COM offsets and local
            # anchors. Keep all free channels, hand geometry and proprioception.
            # This is a readout ablation, not a geometry-free upstream encoder.
            def hide(a, fill=0.0):
                return torch.cat((torch.zeros_like(a[:, :16]) + fill, a[:, 16:]), dim=1)

            p = x.physical
            x = replace(
                x,
                physical=replace(
                    p,
                    origin_ref=hide(p.origin_ref, self.projection.center_m[0]),
                    rotation_ref_from_body=hide(p.rotation_ref_from_body),
                    velocity_ref=hide(p.velocity_ref),
                    omega_ref=hide(p.omega_ref),
                ),
            )
            c = replace(
                c, com_offset_local=hide(c.com_offset_local), anchors_local=hide(c.anchors_local)
            )
        dynamic, fixed = self.projection(x, c)
        ctx = torch.cat((dynamic, fixed), 1)  # [B,32,D] all roots are H0
        valid = torch.ones((b, 32), device=ctx.device, dtype=torch.bool)
        if language is not None:
            words, mask = language.values, language.valid
            if (
                words.ndim != 3
                or words.shape[0] != b
                or words.shape[-1] != self.cfg.text_width
                or mask.shape != words.shape[:2]
                or mask.dtype != torch.bool
                or words.device != ctx.device
                or mask.device != ctx.device
                or not words.is_floating_point()
            ):
                raise ValueError("Expected InstructionTokens [B,L,Dt] and bool [B,L]")
            words = words.masked_fill(~mask[..., None], 0).float()
            if not words.isfinite().all():
                raise ValueError("Nonfinite valid word")
            ctx = torch.cat((ctx, self.text(words)), 1)
            valid = torch.cat((valid, mask), 1)

        cache = []
        for i, layer in enumerate(self.blocks):
            q, k, v = layer.split(ctx)
            cache.append((k, v))
            if i + 1 < len(self.blocks):
                ctx = layer.update(ctx, q, k, v, valid[:, None, None, :])
        return _Context(tuple(cache), valid)

    def _velocity(self, ctx: _Context, noisy: Streams, times: Tensor) -> FlowPrediction:
        """One denoising evaluation. times [B,2] holds (s_arm, s_world), not seconds.

        A timestep can enter only its own stream. K/V of the other stream are
        visible exactly where joint_keep permits. Updates use the old layer
        states simultaneously. No condition row can relay a blocked connection.
        """
        b = len(ctx.valid)
        h, k = self.cfg.horizon, len(self.cfg.future_steps)
        if times.shape != (b, 2):
            raise ValueError("Expected two flow clocks per root")
        clock = self.clock(times.float()[..., None])  # [B,2,D]
        rows = []
        a, w = noisy.arm, noisy.visual
        if a is not None:
            if a.shape != (b, h, 6):
                raise ValueError("Expected noisy arm [B,H,6]")
            rows.append(self.arm(a) + self.step.weight[1:] + clock[:, :1])
        if w is not None:
            if w.shape != (b, k, 8, 96):
                raise ValueError("Expected noisy visual draft [B,K,8,96]")
            pos = self.step(self.ticks)[:, None] + self.slot.weight[None]  # [K,8,D]
            rows.append((self.visual(w) + pos + clock[:, 1:, None]).flatten(1, 2))
        if not rows:
            raise ValueError("At least one noisy stream required")
        z = torch.cat(rows, 1)
        n = z.shape[1]
        keep = self.joint_keep if len(rows) == 2 else self.joint_keep.new_ones(n, n)
        mask = torch.cat((ctx.valid[:, None].expand(-1, n, -1), keep.expand(b, -1, -1)), -1)[
            :, None
        ]
        for layer, (ck, cv) in zip(self.blocks, ctx.layers, strict=True):
            q, key, value = layer.split(z)
            z = layer.update(z, q, torch.cat((ck, key), 2), torch.cat((cv, value), 2), mask)
        z = self.norm(z)
        arm = jaw = visual = None
        if a is not None:
            raw = self.read_arm(z[:, :h]).float()
            arm, jaw = raw[..., :6], raw[..., 6]
        if w is not None:
            visual = self.read_visual(z[:, -8 * k :]).float().unflatten(1, (k, 8))
        return FlowPrediction(Streams(arm, visual), jaw)

    def forward(
        self, root: StepRoot, language: InstructionTokens | None, noisy: Streams, times: Tensor
    ) -> FlowPrediction:
        """Training call. No clean action, future, event or eligibility is an argument."""
        if (
            not times.is_floating_point()
            or not times.isfinite().all()
            or (times < 0).any()
            or (times > 1).any()
        ):
            raise ValueError("Expected finite continuous flow clocks in [0,1]")
        return self._velocity(self._context(root, language), noisy, times)

    def sample(
        self,
        root: StepRoot,
        language: InstructionTokens | None = None,
        *,
        steps: int = 3,
        joint: bool | None = None,
        initial: Streams | None = None,
        generator: torch.Generator | None = None,
    ) -> ActionChunk:
        """Euler on [0,1]. Call under no_grad for inference or retain AD for arm BPTT.

        Default drops W only when A cannot read it. Supply identical Gaussian
        draws to compare masks. Joint sampling generates a task-conditioned
        draft, not an intervention on the actual arm commands.
        """
        if type(steps) is not int or steps < 1:
            raise ValueError("Euler needs a positive number of evaluations")
        needs_world = self.cfg.mode[1] == "1"
        joint = needs_world if joint is None else joint
        if needs_world and not joint:
            raise ValueError("This mask requires a world stream at inference")
        b, h = len(root.latent.values), self.cfg.horizon
        device = root.latent.values.device
        if initial is None:
            a = torch.randn(b, h, 6, device=device, generator=generator)
            w = (
                torch.randn(b, len(self.ticks), 8, 96, device=device, generator=generator)
                if joint
                else None
            )
        else:
            a, w = initial.arm, initial.visual
            if a is None or (w is not None) != joint:
                raise ValueError("Initial noise must match the sampling request")
        ctx = self._context(root, language)
        for i in range(steps):
            times = a.new_full((b, 2), i / steps)
            pred = self._velocity(ctx, Streams(a, w), times)
            a = a + pred.velocity.arm / steps
            if w is not None:
                w = w + pred.velocity.visual / steps
        raw = a * self.arm_scale + self.arm_center
        arm = raw.clamp(-1, 1)
        prob = pred.close_logit.sigmoid()
        jaw = torch.where(prob >= 0.5, 1.0, -1.0)
        commands = torch.cat((arm, jaw[..., None]), -1).float()
        draft = None if w is None else w * self.visual_scale + self.visual_center
        if (
            not raw.isfinite().all()
            or not pred.close_logit.isfinite().all()
            or (draft is not None and not draft.isfinite().all())
        ):
            raise FloatingPointError("Nonfinite sampled chunk or draft")
        return ActionChunk(commands, prob, draft)
