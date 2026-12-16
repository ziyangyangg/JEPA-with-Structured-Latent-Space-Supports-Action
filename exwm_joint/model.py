"""Four attention ablations on one shared GC0 or GC1 world. Labels are not accepted here."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from exwm_core.model.decoder import InstructionTokens
from exwm_core.model.latent_formation import DynamicState
from exwm_core.model.latent_physics import so3_exp
from exwm_core.model.predictor import StepRoot
from exwm_core.model.predictor_v9 import CommandBatch, Predictor, Run, WorldState

from .code import World, as_json, osc_tokens
from .task import TASK, TaskWords
from .variants import CONTROLLED

MODES = ("M00", "M01", "M10", "M11")


@dataclass(frozen=True)
class Config:
    """Experiment switches for the two attention directions. The released D293 trainer supplies horizon 8 and text width 512."""

    mode: str
    horizon: int = 8
    text_width: int = 1024
    rounds: int = 2
    variant: str = "main"

    def __post_init__(self):
        """Reject unsupported modes, text widths, horizons and controls before allocating parameters."""
        if (
            self.mode not in MODES
            or self.variant not in CONTROLLED
            or (
                self.variant in ("visual_query_only", "no_goal_gradient")
                and not self.a_reads_w
            )
            or self.horizon not in (8, 16, 32)
            or self.rounds not in (1, 2, 3)
            or self.text_width < 1
        ):
            raise ValueError(
                "invalid ablation, control horizon, text interface or refinement count"
            )

    @property
    def a_reads_w(self):
        """Return the first bit, which enables action queries over predicted H2 and H8 states."""
        return self.mode[1] == "1"

    @property
    def w_reads_a(self):
        """Return the second bit, which exposes the preceding self-generated proposal to W."""
        return self.mode[2] == "1"


def episode(key):
    """D293 uses a signed episode@tick identifier, never a raw index as a clock."""
    name, sep, t = key.root.rpartition("@")
    if not name or not sep or not t.isdecimal():
        raise ValueError("missing episode@tick")
    return (
        key.parent,
        key.world,
        key.interface,
        key.reference_frame,
        key.source_version,
        key.view_ids,
        name,
    ), int(t)


def history_times(root, past):
    """Require strictly increasing past observations, same physical episode per row."""
    z = root.latent.values
    if not past:
        return []
    ids = [episode(k) for k in root.snapshot.keys]
    prev = [-1] * len(ids)
    times = []
    for item in past:
        if item.latent.values.shape != z.shape or item.latent.values.device != z.device:
            raise ValueError("history shape/device")
        offsets = []
        for i, (key, (identity, now)) in enumerate(
            zip(item.snapshot.keys, ids, strict=True)
        ):
            parent, then = episode(key)
            if parent != identity or not prev[i] < then < now:
                raise ValueError("cross-episode, future or unordered history")
            offsets.append((then - now) * 0.05)
            prev[i] = then
        times.append(z.new_tensor(offsets)[:, None, None])
    return times


@dataclass(frozen=True)
class Proposal:
    """Candidate commands have no execution status. Gripper 1=close, -1=open."""

    arm: Tensor
    close_logit: Tensor
    goal: World

    @property
    def commands(self):
        """Concatenate normalized OSC controls and thresholded jaw sign into [B,H,7]. Positive closes."""
        return torch.cat(
            (self.arm, torch.where(self.close_logit >= 0, 1.0, -1.0)[..., None]), -1
        )

    def query(self, h=8):
        """Wrap the first h predicted actions as one [B,1,h,7] physics query at 50 ms intervals."""
        if type(h) is not int or not 1 <= h <= min(8, self.arm.shape[1]):
            raise ValueError("physical horizon is 1..8")
        u = self.commands[:, None, :h]
        return CommandBatch(
            u,
            u.new_full(u.shape[:-1], 0.05),
            torch.ones_like(u[..., 0], dtype=torch.bool),
        )


@dataclass(frozen=True)
class Prediction:
    """Both predictions share H0. physical has K specified branches, proposal has one goal and goal_gap_m is [B,K] or absent."""

    physical: World | None = None
    proposal: Proposal | None = None
    # Geometric discrepancy with language goal, not a reward or success probability.
    goal_gap_m: Tensor | None = None
    captions: tuple[str, ...] | None = None
    precision: str | None = None

    def code(self, h):
        """Build the interval ending at h. INTENT holds proposed commands [B,K,7] separately from externally specified OSC."""
        world = self.physical if self.physical is not None else self.proposal.goal
        out = world.code(h)
        out["blocks"]["OSC"]["precision"] = self.precision
        intent = out["blocks"]["INTENT"]
        intent["instruction"] = self.captions
        intent["task_id"] = (
            None
            if self.captions is None
            else tuple(
                TASK["id"] if s == TASK["instruction"] else None for s in self.captions
            )
        )
        if self.proposal is not None:
            # H0 slots are the same for every candidate. This is not a target-object classifier.
            target = self.proposal.goal.code(h)["blocks"]["SCENE"]["origin_world_m"]
            intent = out["blocks"]["INTENT"]
            draft = self.proposal.commands[:, None, h - 1].expand(
                -1, world.candidates, -1
            )
            intent["proposed_u"] = draft
            intent["proposed_tokens"] = osc_tokens(draft)
            intent["predicted_slot_goals_m"] = target.expand(
                -1, world.candidates, -1, -1
            )
            if self.physical is not None:
                actual = out["blocks"]["SCENE"]["origin_world_m"]
                intent["residual_to_goal_m"] = target - actual
        return out

    def export_code(self, h):
        """Return the interval as a JSON-compatible dictionary. Unobserved values become null with their masks."""
        return as_json(self.code(h))


class Block(nn.Module):
    """Every query sees the same immutable context. No writes to context."""

    def __init__(self, d, heads):
        """Configure d-wide queries and heads attention heads. The feed-forward hidden size is 2d."""
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True, dropout=0.0)
        self.ff = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d)
        )

    def forward(self, q, ctx, extra, keep, allow):
        """Update q [B,Q,d] from ctx [B,N,d], extra [B,M,d] and keep [B,N]. Output shape equals q. True in keep means readable."""
        m = torch.cat((ctx, q, extra), 1)
        pad = torch.cat(
            (
                ~keep,
                keep.new_zeros(q.shape[:2]),
                keep.new_full(extra.shape[:2], not allow),
            ),
            1,
        )
        kv = self.norm(m)
        q = (
            q
            + self.attn(self.norm(q), kv, kv, key_padding_mask=pad, need_weights=False)[
                0
            ]
        )
        return q + self.ff(q)


class Joint(nn.Module):
    """A sees only language, canonical Z history and optionally predicted Z.
    Physical queries run separately, never becoming actor context. No BC noising path.
    World weights may be frozen without losing derivatives through the world queries.
    """

    def __init__(self, physics: Predictor, cfg: Config):
        """Reuse a GC0 or GC1 predictor. Initialize learned action and world queries with width d and independent readouts."""
        super().__init__()
        if physics.cfg.run not in (Run.GC0, Run.GC1):
            raise ValueError("GC0/GC1 required for structured event outputs")
        self.cfg = cfg
        self.physics = physics
        d = physics.cfg.width
        self.to_z = nn.Sequential(nn.Linear(96, d), nn.LayerNorm(d))
        self.text = nn.Sequential(
            nn.LayerNorm(cfg.text_width), nn.Linear(cfg.text_width, d)
        )
        self.time = nn.Sequential(nn.Linear(1, d), nn.SiLU(), nn.Linear(d, d))
        self.role = nn.Embedding(17, d)
        # Entity rows share a role. No teacher identity or arbitrary slot-ID embeddings.
        self.register_buffer(
            "roles",
            torch.tensor(list(range(8)) + [8] * 16 + list(range(9, 17))),
            persistent=False,
        )
        self.a = nn.Embedding(cfg.horizon, d)
        self.w = nn.Embedding(8, d)
        self.action_embed = nn.Linear(7, d)
        self.blocks = nn.ModuleList(
            Block(d, physics.cfg.heads) for _ in range(physics.cfg.layers)
        )
        self.read = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 7))
        self.drive = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, physics.cfg.action_width)
        )
        self.register_buffer("arm_center", torch.zeros(6))
        self.register_buffer("arm_scale", torch.ones(6))

    @torch.no_grad()
    def calibrate(self, center, scale):
        """Copy two training-fold [6] tensors into registered buffers without fitting on a test command."""
        if (
            center.shape != (6,)
            or (center.abs() > 1).any()
            or scale.shape != (6,)
            or not (
                torch.isfinite(center).all()
                and torch.isfinite(scale).all()
                and (scale > 0).all()
            )
        ):
            raise ValueError(
                "expected six finite centers and positive training-fold scales"
            )
        self.arm_center.copy_(center)
        self.arm_scale.copy_(scale)

    def _memory(self, z, t):
        """Project canonical Z [B,32,96] into [B,32,d] with role and time offsets. Mask the previous raw command and availability bits."""
        if z.ndim != 3 or z.shape[1:] != (32, 96) or z.dtype != torch.float32:
            raise ValueError("expected FP32 Z [B,32,96]")
        # The upstream robot encoder used past commands. Do not expose the raw
        # previous-command vector and its validity bits as direct attention features.
        z = z.clone()
        z[:, 24, 31:38] = 0
        z[:, 24, 69:76] = 0
        return self.to_z(z) + self.role(self.roles)[None] + self.time(t)

    def context(self, root, language, history):
        """Join past and current Z with text [B,T,E] into [B,32*(P+1)+T,d] and a Boolean row mask. P is the number of past roots."""
        if root.latent.interface != "D293_OSC":
            raise ValueError("no policy for this actuator interface")
        z = root.latent.values
        b = len(z)
        times = history_times(root, history)
        vec = [
            self._memory(r.canonical(), t) for r, t in zip(history, times, strict=True)
        ]
        vec.append(self._memory(root.canonical(), z.new_zeros((b, 1, 1))))
        x = torch.cat(vec, dim=1)
        if not torch.isfinite(x).all():
            raise ValueError("invalid observation memory")
        words, mask = language.values, language.valid
        if (
            words.ndim != 3
            or words.shape[0] != b
            or words.shape[-1] != self.cfg.text_width
            or mask.dtype != torch.bool
            or mask.shape != words.shape[:2]
            or not mask.any(1).all()
            or words.device != z.device
            or mask.device != z.device
            or not words.is_floating_point()
            or not torch.isfinite(words[mask]).all()
        ):
            raise ValueError("one valid instruction per root required")
        text = self.text(words.detach().masked_fill(~mask[..., None], 0).float())
        if self.cfg.variant == "no_text":
            mask = torch.zeros_like(mask)
        alive = mask.new_ones(x.shape[:2])
        if self.cfg.variant == "no_history":
            alive[:, :-32] = False
        return torch.cat((x, text), 1), torch.cat((alive, mask), 1)

    def _read(self, a):
        """Decode hidden queries [B,H,d] into bounded arm commands [B,H,6] and unthresholded jaw logits [B,H]."""
        raw = self.read(a)
        arm = torch.tanh(
            torch.atanh(self.arm_center.clamp(-0.99999, 0.99999))
            + self.arm_scale * raw[..., :6]
        )
        return arm, raw[..., 6]

    def _prior(self, root, condition):
        """Map goal drives [B,8,64] through the shared GC0 or GC1 physics blocks to a one-branch World.
        The learned modulation is not a native command. No latch or unobserved action
        can enter the controller. Its free recurrent memory is still predicted.
        """
        f = self.physics
        c = root.snapshot.fixed
        state = WorldState.lift(root)
        states = [state]
        events = []
        for mod in condition.unbind(1):
            dyn, mem = f.tokens(state, c)
            edge = f.geometry(state, c)
            bias = f.geometry.attention_bias(edge, c) if f.cfg.geometry_bias else None
            for layer in f.blocks:
                dyn = layer(dyn, mem, mod, bias)
            h = f.norm(dyn)
            old = state.physical
            dp, dr, dv, dw, free = f.write.body(h[:, 8:27]).split((3, 3, 3, 3, 78), -1)
            missing = torch.zeros_like(old.controller_valid)
            phys = DynamicState(
                old.origin_ref + 0.01 * dp,
                so3_exp(0.1 * dr) @ old.rotation_ref_from_body,
                old.velocity_ref + 0.1 * dv,
                old.omega_ref + dw,
                torch.zeros_like(old.controller),
                missing,
                missing,
                old.controller_supported,
            )
            state = WorldState(
                phys,
                state.visual + f.write.visual(h[:, :8]),
                state.body + free,
                state.control + f.write.control(h[:, 27]),
                state.rotation_ok,
            )
            events.append(f.code(h, mod, edge, f.geometry(state, c), c.interface))
            states.append(state)
        return World(root, tuple(states), tuple(events), len(condition), 1)

    @torch.no_grad()
    def action_only(self, root, language, history=()):
        """Return [B,H,7] from past and current observations and text. In evaluation M00 and M01 can omit unread world rollouts."""
        if self.training:
            raise ValueError("call eval() for the inference shortcut")
        if self.cfg.a_reads_w:
            return self.generate(root, language, history).commands
        ctx, keep = self.context(root, language, history)
        a = self.a.weight[None].expand(len(ctx), -1, -1)
        rounds = 1 if self.cfg.variant == "one_round" else self.cfg.rounds
        for j in range(rounds + 1):
            # Preserve the final masked length for matching attention kernel shapes.
            ignored = ctx.new_zeros((len(ctx), 64 if j == rounds else 0, ctx.shape[-1]))
            for block in self.blocks:
                a = block(a, ctx, ignored, keep, False)
        arm, jaw = self._read(a)
        if not torch.isfinite(arm).all() or not torch.isfinite(jaw).all():
            raise FloatingPointError("invalid action")
        return torch.cat((arm, torch.where(jaw >= 0, 1.0, -1.0)[..., None]), -1)

    def generate(
        self,
        root: StepRoot,
        language: InstructionTokens,
        history: tuple[StepRoot, ...] = (),
    ):
        """Produce a Proposal from StepRoot, masked text and strictly earlier roots. Neither issued nor noisy expert commands are arguments. Pure language mode. No action argument exists, even in training."""
        ctx, keep = self.context(root, language, history)
        b = len(ctx)
        a = self.a.weight[None].expand(b, -1, -1)
        w = self.w.weight[None].expand(b, -1, -1)
        for block in self.blocks:
            a = block(a, ctx, ctx[:, :0], keep, False)
        loops = 1 if self.cfg.variant == "one_round" else self.cfg.rounds
        for i in range(loops):
            arm, jaw = self._read(a)
            own = self.action_embed(
                torch.cat((arm[:, :8], jaw[:, :8, None].sigmoid()), -1)
            )
            own = own + self.time(
                (torch.arange(1, 9, device=ctx.device, dtype=ctx.dtype) * 0.05)[
                    None, :, None
                ]
            )
            for block in self.blocks:
                w = block(w, ctx, own, keep, self.cfg.w_reads_a)
            # Intermediate W rollouts cannot be read when W→A is off. Skip only the unused physics call.
            # Keep the shared query blocks and the same number of updates in all four arms.
            if i < loops - 1 and not self.cfg.a_reads_w:
                for block in self.blocks:
                    a = block(a, ctx, ctx[:, :0], keep, False)
                continue
            goal = self._prior(root, self.drive(w))
            # Use the actual future Z, including object motion and the hand, not ground truth.
            future = torch.cat(
                [
                    self._memory(
                        goal.latent(t)[:, 0], ctx.new_full((b, 1, 1), 0.05 * t)
                    )
                    for t in (2, 8)
                ],
                1,
            )
            if self.cfg.variant == "visual_query_only":
                future = future.unflatten(1, (2, 32))[:, :, :8].flatten(1, 2)
            if self.cfg.variant == "no_goal_gradient":
                future = future.detach()
            for block in self.blocks:
                a = block(a, ctx, future, keep, self.cfg.a_reads_w)
        arm, jaw = self._read(a)
        if not (
            torch.isfinite(arm).all()
            and torch.isfinite(jaw).all()
            and torch.isfinite(goal.latent(8)).all()
        ):
            raise FloatingPointError("nonfinite proposal")
        return Proposal(arm, jaw, goal)

    def commanded(self, root, query):
        """Propagate [B,K,h,7] OSC plans independently to their physical World on the observed root."""
        if root.latent.interface == "D293_OSC" and (query.u.abs() > 1).any():
            raise ValueError("OSC outside [-1,1]")
        return World.from_rollout(self.physics(root, query, emit_code=True))

    def forward(
        self,
        root: StepRoot,
        *,
        language: InstructionTokens | None = None,
        query: CommandBatch | None = None,
        history: tuple[StepRoot, ...] = (),
    ):
        """Dispatch language, commands or both into a Prediction. A supplied plan can change physical outputs and gaps only."""
        if language is None and query is None:
            raise ValueError("supply a command, language or both")
        if language is None and history:
            raise ValueError("extra history belongs to the task branch only")
        prop = None if language is None else self.generate(root, language, history)
        physical = None if query is None else self.commanded(root, query)
        gap = None
        if prop is not None and physical is not None:
            # Compare same H0 slots only, excluding uncertain environment slots from equal weighting.
            k = physical.H
            delta = (
                physical.latent(k)[:, :, 8:24, :3] - prop.goal.latent(k)[:, :, 8:24, :3]
            )
            wt = root.snapshot.fixed.existence_logits[:, :16].sigmoid()[:, None]
            gap = (delta.norm(dim=-1) * wt).sum(-1) / wt.sum(-1).clamp_min(1e-8)
        captions = language.captions if isinstance(language, TaskWords) else None
        if captions is not None and len(captions) != len(root.snapshot.keys):
            raise ValueError("caption identity mismatch")
        return Prediction(
            physical,
            prop,
            gap,
            captions,
            "continuous_fp32" if query is not None else None,
        )
