"""Obtain only pinned assets. A private mirror or directory must be supplied by its owner."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, build_opener

from exwm_core.bridge.manifest import CONFIG, DINO, WAN, checked, require

from .fitpack import CONTRACT
from .task import TASK


class SecureRedirect(HTTPRedirectHandler):
    """Prevent download redirects from leaving HTTPS."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        """Check the redirect scheme before delegating to the standard URL opener."""
        require(urlsplit(newurl).scheme == "https", "redirect must use TLS")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def copy_pinned(source, path, digest, size=None):
    """Stream a mirror file or HTTPS asset to a temporary file. Verify content before publishing a new destination."""
    path = Path(path)
    if path.exists():
        checked(path, digest)
        return
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    u = urlsplit(source)
    require(
        u.scheme in ("", "https") and not u.username and not u.password,
        "use a local path or HTTPS",
    )
    opener = build_opener(SecureRedirect)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            with (
                opener.open(source, timeout=90) if u.scheme else Path(source).open("rb")
            ) as incoming:
                shutil.copyfileobj(incoming, stream, 1024 * 1024)
            stream.flush()
            os.fsync(stream.fileno())
            require(size is None or stream.tell() == size, "size mismatch")
            checked(tmp, digest)
            os.link(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def plan(kind, mirror=None):
    """Yield local name, source URL, expected digest and optional byte length for each requested asset."""
    if kind == "fit":
        require(mirror, "authorized D293 fit mirror required")
        for name, info in json.loads(CONTRACT.read_text())["files"].items():
            yield name, mirror.rstrip("/") + "/" + name, info["sha256"], info["bytes"]
        return
    t = TASK["text"]
    paths = []
    if kind in ("text", "base"):
        paths.extend(
            ("text/" + name, t["repo"], t["revision"], name, h)
            for name, h in t["files"].items()
        )
    if kind == "base":
        paths.append(
            (
                "transfer/model.safetensors",
                "timm/vit_small_patch16_dinov3.lvd1689m",
                "main",
                "model.safetensors",
                DINO,
            )
        )
        for key, digest in [
            ("config.json", CONFIG),
            ("diffusion_pytorch_model.safetensors", WAN),
        ]:
            paths.append(
                (
                    "vae/" + key,
                    "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
                    "main",
                    "vae/" + key,
                    digest,
                )
            )
    for local, repo, rev, name, digest in paths:
        url = (
            mirror.rstrip("/") + "/" + local
            if mirror
            else f"https://huggingface.co/{repo}/resolve/{rev}/{name}"
        )
        yield local, url, digest, None


def main():
    """Fetch or verify the selected files and print the count. No weights are loaded into the model."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=["base", "text", "fit"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--mirror", help="mounted private directory or HTTPS prefix, no credentials"
    )
    p.add_argument("--verify-only", action="store_true")
    a = p.parse_args()
    mirror = a.mirror or (str(a.out) if a.verify_only else None)
    count = 0
    for name, url, digest, size in plan(a.kind, mirror):
        if a.verify_only:
            checked(a.out / name, digest)
        else:
            copy_pinned(url, a.out / name, digest, size)
        count += 1
    print(json.dumps({"kind": a.kind, "verified": count}))


if __name__ == "__main__":
    main()
