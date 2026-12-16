"""Strict assembly for V9. No model edits, no frozen student map, no trainable loss head."""

import numpy as np
import torch
from torch import nn

from ..model import encoder as E
from ..model import latent_formation as LF
from ..model.decoder import Decoder, DecoderConfig
from ..model.predictor_v9 import Predictor, PredictorConfig, Run
from .manifest import (
    BATCH,
    TRANSFER,
    VAE,
    checked,
    verify_model,
    verify_visual,
)


def category(name):
    """Map a named parameter to its original training group for verifying diagnostic overlays."""
    if name.startswith("encoder.visual.dino."):
        if name.startswith(
            tuple(f"encoder.visual.dino.model.blocks.{i}." for i in range(8, 12))
        ):
            return "dino"
        return None
    if name.startswith("encoder.visual.wan."):
        if name.startswith(
            (
                "encoder.visual.wan.vae.encoder.norm_out.",
                "encoder.visual.wan.vae.encoder.conv_out.",
            )
        ):
            return "wan"
        return None
    if name.startswith(("formation.", "compiler.", "encoder.visual.fusion.")):
        return "shared"
    if name.startswith("encoder."):
        return "observations"
    if name.startswith(
        (
            "decoder.stem.",
            "decoder.spatial.",
            "decoder.depth.",
            "decoder.semantics.patch.",
        )
    ):
        return "decoder"
    if name.startswith("predictor."):
        return "dynamics"
    if name.startswith("policy.") and not name.startswith(
        ("policy.text.", "policy.visual.", "policy.slot.", "policy.read_visual.")
    ):
        return "policy"
    return None


class Chain(nn.Module):
    """Own exactly one instance of each approved module. Policy is added from a specific world."""

    def __init__(self, seed=71, *, packaged=None, fit_view=False):
        """Assemble vision, latent formation, compiler and transition with a pinned workspace or packaged release metadata."""
        super().__init__()
        self.seed = seed
        self.model_hash = verify_model()
        dino = vae = None
        if packaged is None:
            self.weights = verify_visual()
            if fit_view:
                # Exact three FP32 workspace constants from the signed camera transfer.
                center = (-0.0651770532131195, 0.17501300573349, 0.9154730439186096)
            else:
                checked(TRANSFER / "batch.npz", BATCH)
                with np.load(TRANSFER / "batch.npz") as d:
                    center = tuple(d["center"].tolist())
        else:
            # Release reconstruction only. This path must be followed by strict loading.
            # It does not open the training dataset or a pretrained asset on disk.
            import timm
            from diffusers import AutoencoderKLWan

            self.weights = packaged["upstream"]
            center = tuple(packaged["center"])
            dino = timm.create_model(
                E.DINO_NAME, pretrained=False, num_classes=0, img_size=96
            )
            vae = AutoencoderKLWan.from_config(packaged["vae_config"])
        self.center = center
        torch.manual_seed(seed)
        self.encoder = E.Encoder(
            E.EncoderConfig(
                trainable_dino_blocks=4,
                dino_layers=(9, 12),
                dino_checkpoint=TRANSFER / "model.safetensors",
                wan_checkpoint=VAE,
                wan_mode="W3",
            ),
            dino_model=dino,
            wan_vae=vae,
        )
        self.formation = LF.LatentFormation(
            LF.LatentFormationConfig(d293_workspace_world_m=center)
        )
        self.compiler = LF.PhysicsCompiler()
        self.decoder = Decoder(
            DecoderConfig(
                rgb_mode="off",
                depth_mode="axial",
                semantic_layers=(9, 12),
                semantic_fusion="concat",
            )
        )
        self.predictor = Predictor(
            PredictorConfig(
                run=Run.GC0 if fit_view else Run.GC1,
                width=192,
                heads=6,
                layers=3,
                ffn=384,
                action_width=64,
                code_seed=7101,
            )
        )
        self.predictor.tokens.center_m[0].copy_(torch.tensor(center))
        self.policy = None
        self.eval().requires_grad_(False)

    def encode(self, w, support=()):
        # The physical root is observation-only. Do not pass actual object state into formation.
        """Map an ObservationWindow and optional support episodes to canonical latent [B,32,96] and formation diagnostics."""
        encoded = self.encoder(w, support=support)
        return self.formation(
            encoded,
            current=LF.window_evidence(w, self.encoder.config),
            support=tuple(LF.window_evidence(x, self.encoder.config) for x in support),
            return_aux=True,
        )
