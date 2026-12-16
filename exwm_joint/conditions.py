"""Coarse task text, discrete OSC and exact commands, bound to the same query.
This type has no execution receipts, future state, event, reward or BC flag.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from exwm_core.model.predictor_v9 import CommandBatch

from .code import osc_tokens
from .task import encode_task


def decode_tokens(tokens):
    """Invert WC1 integer [...,7] codes to normalized float commands. Signed squares undo the angular companding."""
    if (
        tokens.dtype != torch.long
        or tokens.ndim < 1
        or tokens.shape[-1] != 7
        or not (
            ((tokens[..., :6] >= 0) & (tokens[..., :6] <= 4096)).all()
            and ((tokens[..., 6] == 4097) | (tokens[..., 6] == 4098)).all()
        )
    ):
        raise ValueError("invalid WC1 OSC vocabulary")
    a = (tokens[..., :6].float() - 2048) / 2048
    r = a[..., 3:]
    return torch.cat(
        [a[..., :3], r.sign() * r.square(), (tokens[..., 6:] - 4097).float() * 2 - 1],
        -1,
    )


@dataclass(frozen=True)
class ControlCode:
    """Typed condition at a single clock. texts has B instructions. Continuous u and discrete tokens each use [B,K,H,7]."""

    texts: tuple[str, ...] | None = None
    u: torch.Tensor | None = None
    tokens: torch.Tensor | None = None
    dt_ns: int = 50_000_000

    def __post_init__(self):
        """Validate 20 Hz, horizon 1 to 8, batch alignment, FP32 commands and equality of any duplicate token representation."""
        if type(self.dt_ns) is not int or self.dt_ns != 50_000_000:
            raise ValueError("20 Hz OSC only")
        if self.texts is None and self.u is None and self.tokens is None:
            raise ValueError("missing task condition")
        if self.texts is not None and (
            not isinstance(self.texts, tuple)
            or not self.texts
            or not all(isinstance(s, str) and s.strip() for s in self.texts)
        ):
            raise ValueError("invalid instruction")
        if self.tokens is not None:
            decode_tokens(self.tokens)
        if self.u is not None:
            if self.u.dtype != torch.float32:
                raise ValueError("expected FP32 OSC")
            t = osc_tokens(self.u)
            if self.tokens is not None and not torch.equal(t, self.tokens):
                raise ValueError("OSC precision mismatch")
        x = self.u if self.u is not None else self.tokens
        if x is not None and (
            x.ndim != 4
            or x.shape[0] < 1
            or x.shape[1] < 1
            or not 1 <= x.shape[2] <= 8
            or (self.texts is not None and len(self.texts) != len(x))
        ):
            raise ValueError("condition batch layout")

    @property
    def precision(self):
        """Return the authoritative command representation, or None for language alone."""
        if self.u is not None:
            return "continuous_fp32"
        return "wc1_quantized" if self.tokens is not None else None

    def query(self, device):
        """Build an OSC CommandBatch on device. When both are present the continuous tensor takes precedence over tokens."""
        if self.precision is None:
            return None
        values = self.u if self.u is not None else decode_tokens(self.tokens)
        values = values.to(device)
        return CommandBatch.from_ns(
            values,
            torch.full(values.shape[:-1], self.dt_ns, dtype=torch.long, device=device),
        )

    def predict(self, net, root, text_encoder=None, history=()):
        """Encode the optional instruction and route the condition into Joint. Return a Prediction with its command precision recorded."""
        from dataclasses import replace

        if root.latent.interface != "D293_OSC":
            raise ValueError("only OSC task codes are currently signed")
        device = root.latent.values.device
        words = None
        if self.texts is not None:
            if text_encoder is None:
                raise ValueError("text encoder required")
            words = encode_task(text_encoder, self.texts)
            words = replace(
                words,
                values=words.values.float().to(device),
                valid=words.valid.to(device),
            )
        return replace(
            net(root, language=words, query=self.query(device), history=history),
            precision=self.precision,
        )
