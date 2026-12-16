"""Optional L3 calibration of the eight visual rows. No additional policy inputs.

This small-data baseline fits one camera-specific linear subspace per stream.
Only the last CURRENT frame is encoded. The other 24 latent rows keep their
existing meanings and gradients. A frozen downstream checkpoint trained with
the old visual coordinates is NOT compatible without refitting its readout.
"""

from __future__ import annotations

import math
from dataclasses import replace

import torch
from torch import Tensor, nn

from .latent_formation import StructuredLatent

WIDTH = 192


class _Basis(nn.Module):
    """Two independent affine maps [B,2,D] -> [B,2,192] and their tied inverse.

    Centre and scale are fixed at calibration. The inverse is exact only on the
    retained row space. The fit takes no task IDs, commands or physical targets.
    """

    def __init__(self, size: int):
        super().__init__()
        self.register_buffer("mean", torch.zeros(2, size))
        self.register_buffer("basis", torch.zeros(2, WIDTH, size))
        self.register_buffer("gain", torch.ones(2, WIDTH))

    @torch.no_grad()
    def calibrate(self, x: Tensor, rms: float):
        # Dual PCA in FP64, B << D. No whitening of numerical null directions.
        x = x.detach().double().transpose(0, 1)
        mean = x.mean(1)
        x = x - mean[:, None]
        eig, v = torch.linalg.eigh(x @ x.mT)
        eig = eig[:, -WIDTH:]
        live = eig > eig[:, -1:] * 1e-10
        if not live.any(-1).all():
            raise ValueError("Constant calibration camera")
        singular = eig.clamp_min(1e-20).sqrt()
        basis = (v[:, :, -WIDTH:].mT @ x) / singular[:, :, None]
        basis = basis.masked_fill(~live[:, :, None], 0)
        gains = singular.pow(-0.10).masked_fill(~live, 0)
        rms0 = (
            (singular * gains).square().sum(1, keepdim=True) / (x.shape[1] * WIDTH)
        ).sqrt()
        self.mean.copy_(mean)
        self.basis.copy_(basis)
        self.gain.copy_(torch.where(live, gains * rms / rms0, 1.0))

    def forward(self, x: Tensor) -> Tensor:
        # Per-view batched GEMM. Do not broadcast the entire basis over B.
        return ((x.float() - self.mean).transpose(0, 1) @ self.basis.mT).transpose(
            0, 1
        ) * self.gain

    def inverse(self, scores: Tensor) -> Tensor:
        return ((scores / self.gain).transpose(0, 1) @ self.basis).transpose(
            0, 1
        ) + self.mean


class SpatialCodec(nn.Module):
    """Optional replacement for the eight visual outputs only, specific to L3.

    Order in Z[:, :8] is [view0 DINO x2, view0 depth x2, view1 DINO x2,
    view1 depth x2], with each row of width 96. Both camera streams must use the
    signed 48x48 L3 calibration and fixed order. This version expects both views,
    does not use future teacher images and never accepts ground-truth poses.
    """

    def __init__(self, interface: str):
        super().__init__()
        if interface not in ("L3_P", "L3_R1"):
            raise ValueError("Expected an L3 interface")
        self.interface = interface
        self.appearance = _Basis(768 * 6 * 6)
        self.geometry = _Basis(48 * 48)
        self.register_buffer("baseline_m", torch.zeros(2, 48 * 48))
        self.register_buffer("seen", torch.zeros(2, 48 * 48, dtype=torch.bool))
        self.register_buffer("ready", torch.tensor(False))

    def get_extra_state(self):
        return {"version": 1, "interface": self.interface}

    def set_extra_state(self, state):
        if state != self.get_extra_state():
            raise ValueError("Incompatible spatial calibration")

    def _inputs(self, patch: Tensor, depth_m: Tensor, valid: Tensor):
        """DINOv3-S layer 9 then 12 [B,2,768,6,6], depth & mask [B,2,1,48,48].
        Depth is camera z in metres. Unknown or unseen rays never become real zeros.
        """
        if (
            patch.shape != (len(patch), 2, 768, 6, 6)
            or depth_m.shape != (len(patch), 2, 1, 48, 48)
            or valid.shape != depth_m.shape
            or valid.dtype != torch.bool
            or not patch.is_floating_point()
            or not depth_m.is_floating_point()
        ):
            raise ValueError("Invalid current L3 camera inputs")
        if (
            not torch.isfinite(patch).all()
            or (valid & (~torch.isfinite(depth_m) | (depth_m <= 0))).any()
        ):
            raise ValueError("Invalid measurements")
        return patch.flatten(2), depth_m.flatten(2), valid.flatten(2)

    def _residual(self, d, m):
        # Clip distances from the training-only background statistic, never raw depth.
        return (
            (d.float() - self.baseline_m)
            .masked_fill(~(m & self.seen), 0)
            .clamp(-0.01, 0.01)
        )

    @torch.no_grad()
    def fit(self, patch: Tensor, depth_m: Tensor, valid: Tensor):
        """Call once per driver, training roots only. Save state_dict with split metadata."""
        a, d, m = self._inputs(patch, depth_m, valid)
        if self.ready or len(a) <= WIDTH:
            raise ValueError("Use a fresh codec and >192 calibration roots")
        self.seen.copy_(m.any(0))
        self.baseline_m.copy_(
            d.double().masked_fill(~m, 0).sum(0) / m.sum(0).clamp_min(1)
        )
        self.appearance.calibrate(a, math.sqrt(2.0))
        self.geometry.calibrate(self._residual(d, m), 0.4 * math.sqrt(2.0))
        self.ready.fill_(True)
        return self

    def forward(
        self,
        root: StructuredLatent,
        patch: Tensor,
        depth_m: Tensor,
        valid: Tensor,
        frame_valid: Tensor,
    ) -> StructuredLatent:
        """Join CURRENT maps to a root [B,32,96]. Require both signed frames [B,2].

        The caller must pass maps from the same observations used for this root.
        No teacher-only tensor, simulation ID or hidden state goes to the consumer.
        """
        if (
            not self.ready
            or root.interface != self.interface
            or root.reference_frame != "world"
        ):
            raise ValueError("Unfitted or incompatible root")
        if (
            root.values.shape != (len(patch), 32, 96)
            or frame_valid.shape != (len(patch), 2)
            or frame_valid.dtype != torch.bool
            or not frame_valid.all()
        ):
            raise ValueError("Missing view or mismatched root")
        a, d, m = self._inputs(patch, depth_m, valid)
        if not (m & self.seen).any(-1).all():
            raise ValueError("Missing calibrated depth view")
        with torch.autocast(device_type=patch.device.type, enabled=False):
            v = torch.cat((self.appearance(a), self.geometry(self._residual(d, m))), -1)
            return replace(
                root,
                values=torch.cat((v.reshape(len(v), 8, 96), root.values[:, 8:]), 1),
            )

    def decode_patch(self, z: StructuredLatent) -> Tensor:
        """Z only -> [B,2,768,6,6] in teacher coordinates. No raw-image skip."""
        if (
            not self.ready
            or z.interface != self.interface
            or z.reference_frame != "world"
        ):
            raise ValueError("Incompatible visual rows")
        scores = z.visual.reshape(len(z.values), 2, 2 * WIDTH)
        with torch.autocast(device_type=z.values.device.type, enabled=False):
            return self.appearance.inverse(scores[:, :, :WIDTH]).reshape(
                -1, 2, 768, 6, 6
            )
