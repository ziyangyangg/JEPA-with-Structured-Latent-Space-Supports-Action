"""Supervised Flow Matching for one H0 root per row, outside the policy.

Only the data reader can authorize BC and future observations. Supply the
intersection of their rights, never an action plan guessed from a replay.
Validate receipts on CPU before training. Build noisy inputs only after
checking the masks. Masks, parent IDs, branch names and clean labels stay here.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F

from .decoder import SampleKey
from .predictor import StepRoot
from .world_action import FlowPrediction, Streams, WorldAction, WorldActionConfig


@dataclass(frozen=True)
class FutureVisual:
    """A frozen teacher's eight visual rows at ONE boundary in world time.

    keys include the realized action prefix digest. No teacher controller,
    next action, Code, or position from the simulator can enter this target.
    """

    keys: tuple[SampleKey, ...]
    values: Tensor  # [B,8,96] from a fixed, versioned teacher


@dataclass(frozen=True)
class FlowTargets:
    """Use a homogeneous bucket: BC, future or matched joint supervision.

    expert is the signed, nonempty contiguous BC prefix for each root. Unknown
    suffix entries are ignored even if they contain NaNs. Future teachers must
    all be eligible on this bucket. Split missing futures into BC-only buckets.
    """

    keys: tuple[SampleKey, ...]  # ordered H0 identities
    commands: Tensor | None = None  # FP32 [B,H,7] in native D293 units
    expert: Tensor | None = None  # bool [B,H], includes valid takeovers only
    future: tuple[FutureVisual, ...] = ()  # ordered by cfg.future_steps

    def check(self, root: StepRoot, cfg: WorldActionConfig) -> None:
        """Reject row/view/branch/clock mismatches before any cross-modal noising."""
        b, h = len(self.keys), cfg.horizon
        if (
            self.keys != root.snapshot.keys
            or root.latent.interface != "D293_OSC"
            or not b
            or (self.commands is None) != (self.expert is None)
        ):
            raise ValueError("Observed keys, port or expert mask mismatch")
        u, ok = self.commands, self.expert
        if u is not None:
            if (
                u.shape != (b, h, 7)
                or u.dtype != torch.float32
                or ok.shape != (b, h)
                or ok.dtype != torch.bool
                or u.device != ok.device
                or not ok[:, 0].all()
                or (ok[:, 1:] & ~ok[:, :-1]).any()
            ):
                raise ValueError("One nonempty expert prefix per root required")
            issued = u[ok]
            if (
                not issued.isfinite().all()
                or (issued[:, :6].abs() > 1).any()
                or not (issued[:, 6].abs() == 1).all()
            ):
                raise ValueError("Expected native normalized OSC6 and -1/+1 jaw")
        if not self.future:
            if u is None:
                raise ValueError("No supervised stream")
            return
        if len(self.future) != len(cfg.future_steps):
            raise ValueError("Missing teacher boundary")
        if u is not None:
            if not ok[:, : cfg.future_steps[-1]].all():
                raise ValueError("Joint future extends beyond signed expert prefix")
            raw = u.detach().cpu().numpy().astype("<f4", copy=False)
        for t, teacher in zip(cfg.future_steps, self.future, strict=True):
            if (
                len(teacher.keys) != b
                or teacher.values.shape != (b, 8, 96)
                or not teacher.values.is_floating_point()
                or not teacher.values.isfinite().all()
            ):
                raise ValueError("Invalid teacher shape or content")
            for i, (current, later) in enumerate(zip(self.keys, teacher.keys, strict=True)):
                if (
                    later.lineage != current.lineage
                    or later.view_ids != current.view_ids
                    or later.horizon != t
                    or later.branch != self.future[0].keys[i].branch
                ):
                    raise ValueError("Wrong future source, views, time or branch")
                if u is not None:
                    # D293 BC is only paired with its original executed branch.
                    # A reset replay may share every command and still differ physically.
                    if later.branch != "issued":
                        raise ValueError("Expected an original issued D293 branch")
                    digest = hashlib.sha256(raw[i, :t].tobytes()).hexdigest()
                    if digest != later.command_digest:
                        raise ValueError("BC and future come from different command prefixes")


@dataclass(frozen=True)
class LossSums:
    """Differentiable sums and detached weights in [arm, jaw, future] order."""

    numerator: Tensor  # [3]
    mass: Tensor  # [3] weighted roots, not raw pixel or arm coordinate counts

    def objective(
        self,
        *,
        global_mass: Tensor | None = None,
        replicas: int = 1,
        weights: tuple[float, float, float] = (1.0, 1.0, 1.0),
    ) -> Tensor:
        """Normalize once across the full optimizer update, including microbatches.

        For DDP, sum detached masses over ranks and accumulation steps before
        backward. Every microbatch uses that same denominator and replica count.
        DDP averages gradients, hence the local multiplier. No extra /accum.
        """
        if type(replicas) is not int or replicas < 1 or (replicas > 1 and global_mass is None):
            raise ValueError("Supply the all-reduced mass for distributed optimization")
        count = self.mass if global_mass is None else global_mass.detach().to(self.mass)
        coeff = self.mass.new_tensor(weights)
        if (
            count.shape != (3,)
            or coeff.shape != (3,)
            or not count.isfinite().all()
            or (count < self.mass).any()
            or not coeff.isfinite().all()
            or (coeff < 0).any()
            or not ((count > 0) & (coeff > 0)).any()
        ):
            raise ValueError("Invalid normalization or no active objective")
        denom = torch.where(count > 0, count, 1.0)
        return replicas * (coeff * self.numerator / denom).sum()


@dataclass(frozen=True)
class FlowExample:
    """Only noisy and times are policy inputs. The remainder is detached supervision."""

    noisy: Streams
    times: Tensor  # [B,2] independent flow clocks (arm, visual)
    target: Streams  # data minus Gaussian noise
    close: Tensor | None  # [B,H] binary labels
    valid: Tensor | None  # [B,H] expert eligibility
    weight: Tensor  # [B] optional fixed sampler weights for unequal parent exposure

    @property
    def mass(self) -> Tensor:
        """Weighted root counts for both branches, available before forward."""
        active = [self.valid is not None] * 2 + [self.target.visual is not None]
        return self.weight.sum() * self.weight.new_tensor(active)

    def loss(self, pred: FlowPrediction) -> LossSums:
        """Per-root masked MSE and binary cross entropy, reduced independently."""
        a, w = pred.velocity.arm, pred.velocity.visual
        if (
            (a is None) != (self.target.arm is None)
            or (w is None) != (self.target.visual is None)
            or (pred.close_logit is None) != (a is None)
        ):
            raise ValueError("Stream mismatch")
        zero = self.weight.new_zeros(())
        arm = jaw = world = zero
        if a is not None:
            if a.shape != self.target.arm.shape or pred.close_logit.shape != self.valid.shape:
                raise ValueError("Wrong action or jaw readout")
            mask = self.valid
            norm = self.weight / mask.sum(-1)
            per_step = (a.float() - self.target.arm).square().mean(-1)
            ce = F.binary_cross_entropy_with_logits(
                pred.close_logit.float(), self.close, reduction="none"
            )
            arm = norm @ per_step.masked_fill(~mask, 0).sum(1)
            jaw = norm @ ce.masked_fill(~mask, 0).sum(1)
        if w is not None:
            if w.shape != self.target.visual.shape:
                raise ValueError("Wrong future boundary or token shape")
            world = self.weight @ (w.float() - self.target.visual).square().flatten(1).mean(-1)
        return LossSums(torch.stack((arm, jaw, world)), self.mass)


@torch.no_grad()
def prepare_flow(
    net: WorldAction,
    root: StepRoot,
    y: FlowTargets,
    *,
    weight: Tensor | None = None,
    generator: torch.Generator | None = None,
) -> FlowExample:
    """Interpolate independent draws x_s=(1-s)*noise+s*data, v*=data-noise.

    Clean labels and eligibility are never passed to the Transformer. Draws
    are reproducible with a caller-owned generator on the model device.
    """
    y.check(root, net.cfg)
    b = len(y.keys)
    device = root.latent.values.device
    if weight is None:
        weight = torch.ones(b, device=device)
    weight = weight.detach().to(device=device, dtype=torch.float32)
    if weight.shape != (b,) or not weight.isfinite().all() or (weight <= 0).any():
        raise ValueError("One finite positive sampling weight per root")
    times = torch.rand(b, 2, device=device, generator=generator)

    def noisy(clean, s):
        eps = torch.randn(clean.shape, device=device, generator=generator)
        return eps + s * (clean - eps), clean - eps, eps

    arm = va = close = mask = world = vw = None
    if y.commands is not None:
        mask = y.expert.to(device)
        u = y.commands.to(device).masked_fill(~mask[..., None], 0)
        target = (u[..., :6] - net.arm_center) / net.arm_scale
        arm, va, eps = noisy(target, times[:, 0, None, None])
        arm = torch.where(mask[..., None], arm, eps)  # never show a real non-expert suffix
        close = (u[..., 6] > 0).float()
    if y.future:
        z = torch.stack([f.values.to(device=device, dtype=torch.float32) for f in y.future], 1)
        world, vw, _ = noisy(
            (z - net.visual_center) / net.visual_scale, times[:, 1, None, None, None]
        )
    return FlowExample(Streams(arm, world), times, Streams(va, vw), close, mask, weight)
