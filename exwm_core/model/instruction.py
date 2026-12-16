"""One optional frozen language source for both Decoder and WorldAction.

No prompt, task ID or generated code is substituted for missing words. A caller
may cache InstructionTokens per exact prompt and encoder/tokenizer revision.
Only the small projection inside the consuming model belongs to its optimizer.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import torch
from torch import Tensor, nn

from .decoder import InstructionTokens


class FrozenText(nn.Module):
    """Encode raw strings or pre-tokenized rows, preserving every valid token.

    Token IDs are [B,L] integers. The attention mask is True for real tokens.
    Output values [B,L,Dt] are FP32, with Dt=1024 for FLAN-T5-large and 512
    for mT5-small. Use the same Dt in DecoderConfig and WorldActionConfig.
    """

    def __init__(self, tokenizer, encoder: nn.Module, *, max_length: int = 64):
        super().__init__()
        if type(max_length) is not int or max_length < 1:
            raise ValueError("Positive text length required")
        self.tokenizer = tokenizer
        self.encoder = encoder.requires_grad_(False).eval()
        self.width = encoder.config.d_model
        self.max_length = max_length

    @classmethod
    def from_local(cls, folder: str | Path, *, max_length: int = 64) -> FrozenText:
        """Open a pinned HF T5/mT5 folder without downloading or running repo code."""
        from transformers import (
            AutoConfig,
            AutoTokenizer,
            MT5EncoderModel,
            T5EncoderModel,
        )

        path = Path(folder).resolve(strict=True)
        options = {"local_files_only": True}
        config = AutoConfig.from_pretrained(path, **options)
        model = {"t5": T5EncoderModel, "mt5": MT5EncoderModel}.get(config.model_type)
        if model is None:
            raise ValueError("Expected a T5 or mT5 encoder")
        tok = AutoTokenizer.from_pretrained(path, use_fast=True, **options)
        enc, info = model.from_pretrained(
            path, config=config, use_safetensors=True, output_loading_info=True, **options
        )
        if info["missing_keys"] or info["mismatched_keys"]:
            raise ValueError("Incomplete text encoder weights")
        return cls(tok, enc, max_length=max_length)

    def train(self, mode: bool = True):
        """A parent train() call must not activate teacher dropout."""
        super().train(mode)
        self.encoder.eval()
        return self

    def encode(self, texts: Sequence[str | None]) -> InstructionTokens:
        """Tokenize non-empty user commands only. Never truncate a goal silently."""
        if isinstance(texts, str) or not texts:
            raise ValueError("Expected a nonempty batch of commands")
        if any(x is not None and not isinstance(x, str) for x in texts):
            raise TypeError("Commands must be strings or None")
        rows = [i for i, text in enumerate(texts) if text and text.strip()]
        device = next(self.encoder.parameters()).device
        if not rows:
            return InstructionTokens(
                torch.zeros(len(texts), 1, self.width, device=device),
                torch.zeros(len(texts), 1, dtype=torch.bool, device=device),
            )
        batch = self.tokenizer(
            [texts[i] for i in rows], padding=True, truncation=False, return_tensors="pt"
        )
        tokens = self(batch["input_ids"].to(device), batch["attention_mask"].bool().to(device))
        values = tokens.values.new_zeros(len(texts), *tokens.values.shape[1:])
        valid = tokens.valid.new_zeros(len(texts), tokens.valid.shape[1])
        values[rows], valid[rows] = tokens.values, tokens.valid
        return InstructionTokens(values, valid)

    @torch.no_grad()
    def forward(self, ids: Tensor, valid: Tensor) -> InstructionTokens:
        """Skip absent rows and clear padding before embedding, including sentinel IDs."""
        if (
            ids.ndim != 2
            or ids.dtype != torch.long
            or valid.shape != ids.shape
            or valid.dtype != torch.bool
            or ids.device != valid.device
            or not 0 < ids.shape[1] <= self.max_length
        ):
            raise ValueError("Expected [B,L] long IDs and bool validity within length bound")
        values = torch.zeros(*ids.shape, self.width, device=ids.device, dtype=torch.float32)
        rows = valid.any(-1)
        if rows.any():
            mask = valid[rows]
            output = self.encoder(
                input_ids=ids[rows].masked_fill(~mask, 0),
                attention_mask=mask.long(),
                return_dict=True,
            ).last_hidden_state
            values[rows] = output.float().masked_fill(~mask[..., None], 0)
        if not values.isfinite().all():
            raise ValueError("Nonfinite language embedding")
        return InstructionTokens(values, valid)
