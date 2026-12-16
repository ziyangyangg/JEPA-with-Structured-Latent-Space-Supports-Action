"""Probe coordinates only. Preserve the raw controller in Z and physics inputs."""

import torch
from torch import Tensor

from .latent_formation import StructuredLatent


def bounded_readout(z: StructuredLatent) -> Tensor:
    """Return a copy [B,32,96] with one bounded block, not a new physical state.

    L3 controller[22:31] contains the last measured effort in native N or Nm.
    Divide each coordinate by one of its native SI units before the vector norm.
    Use r/sqrt(1+r'r) to cap total readout energy at one while preserving sign.
    The other fields, including measurement bits, stay unchanged. A consumer
    requiring calibrated effort or derivatives in SI must still take z directly.
    """
    if z.interface not in ("L3_P", "L3_R1") or z.reference_frame != "world":
        raise ValueError("L3 world controls required")
    values = z.values.clone()
    ctrl = z.controller
    valid = ctrl[:, 38 + 22 : 38 + 31] > 0.5
    effort = ctrl[:, 22:31].masked_fill(~valid, 0.0)
    if not torch.isfinite(effort).all():
        raise ValueError("Nonfinite observed effort")
    values[:, 24, 22:31] = effort * torch.rsqrt(
        1 + effort.square().sum(1, keepdim=True)
    )
    return values
