"""Pinned model, visual asset and D293 digests for the LIBERO release."""

import hashlib
import json
import os
import tempfile
from pathlib import Path

CODE = Path(__file__).resolve().parent.parent
TRANSFER = Path(os.environ.get("EXWM_TRANSFER", "data/base/transfer"))
VAE = Path(os.environ.get("EXWM_VAE", "data/base/vae"))
MODEL = "5463b29c9c274ccdcab40fbf0c840a9b1b2f1f03824b05514fa0bfef9664f5c8"
DINO = "2a1ec16ae28ffa07bc0ead0241ee7df9fc26451fe6f9f839b7b3afa0a906b040"
BATCH = "d3c7e684dda2748dfe7945111d3e0af1509de4a42716d75c09cf06b5b5925783"
WAN = "62cd18f19438e35b32ac63020e2852f566e9b02f46b6cdbd87972a356e3c6f4b"
CONFIG = "d996c340fe9a7df5d7371f76a7d8d6956f6c98256080074d8434fa5eeac11360"


def require(ok, msg):
    """Raise ValueError with a descriptive reason if a data or model invariant fails."""
    if not ok:
        raise ValueError(msg)


def sha(path):
    """Stream a file into SHA-256 and return the hexadecimal digest."""
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked(path, expected):
    """Compare a file digest with the expected value and return it only on a match."""
    digest = sha(path)
    require(digest == expected, f"Input hash mismatch {path}: {digest} vs {expected}")
    return digest


def verify_model():
    """Verify the exact frozen Python source tree and return the model digest used by GC1 release files."""
    msg = "".join(
        f"{sha(p)}  {p.name}\n" for p in sorted((CODE / "model").glob("*.py"))
    )
    digest = hashlib.sha256(msg.encode()).hexdigest()
    require(digest == MODEL, "Unapproved model change: " + digest)
    return digest


def verify_visual():
    """Validate the three local DINO and Wan assets and return their content hashes by filename."""
    return {
        p.name: checked(p, d)
        for p, d in [
            (TRANSFER / "model.safetensors", DINO),
            (VAE / "config.json", CONFIG),
            (VAE / "diffusion_pytorch_model.safetensors", WAN),
        ]
    }


def publish(path, data):
    """Publish one complete, fsynced result. Refuse to overwrite an earlier run."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        f.write(
            data
            if isinstance(data, bytes)
            else (
                json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
            ).encode()
        )
        f.flush()
        os.fsync(f.fileno())
    try:
        if path.exists():
            require(sha(path) == sha(tmp), f"Immutable output differs: {path}")
        else:
            os.link(tmp, path)
    finally:
        tmp.unlink()
