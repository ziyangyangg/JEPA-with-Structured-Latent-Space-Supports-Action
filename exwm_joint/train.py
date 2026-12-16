"""Explicit opt-in trainer. No job submission, downloads or changes to upstream runs."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from dataclasses import asdict
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from exwm_core.model.decoder import InstructionTokens
from exwm_core.model.instruction import FrozenText

from .model import MODES, Config, Joint
from .task import TASK, TaskWords, encode_task, require_task, verify_text
from .variants import CONTROLLED, loss_weights


def parser():
    """Build the command-line options for data checks, frozen-world checks or explicit joint-head training."""
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument(
        "--check-data",
        action="store_true",
        help="verify fit, RGB digests and two native batches, no weights",
    )
    g.add_argument(
        "--check-model",
        action="store_true",
        help="load a released world and local text encoder, check the four routes without updates",
    )
    g.add_argument(
        "--train", action="store_true", help="start a new job or resume a matching head"
    )
    p.add_argument("--transfer", type=Path)
    p.add_argument("--fit-pack", type=Path)
    p.add_argument("--physical-dir", type=Path)
    p.add_argument("--lag", type=int, choices=(0, 1, 2, 4, 8), default=2)
    p.add_argument("--mode", choices=MODES)
    p.add_argument("--variant", choices=CONTROLLED, default="main")
    weights = p.add_mutually_exclusive_group()
    weights.add_argument("--world", type=Path, help="original GC1 world.pt")
    weights.add_argument(
        "--foundation", type=Path, help="completed D293-only GC0 dynamics checkpoint"
    )
    p.add_argument("--text-dir", type=Path)
    p.add_argument(
        "--instruction",
        default=TASK["instruction"],
        help="verified single D293 task instruction",
    )
    p.add_argument("--out", type=Path)
    p.add_argument(
        "--steps", type=int, help="total optimizer updates, including completed steps"
    )
    p.add_argument("--batch-size", type=int, default=4, help="per process")
    p.add_argument("--seed", type=int, default=71)
    p.add_argument("--save-every", type=int, default=512)
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--resume", type=Path)
    p.add_argument(
        "--stop-at",
        type=int,
        help="pause after this update without changing planned steps",
    )
    p.add_argument(
        "--no-preload",
        action="store_true",
        help="slower native NPZ reads, lower CPU RAM",
    )
    return p


def text_batch(token, b):
    """Expand a single frozen instruction [1,T,E] to [B,T,E] and preserve its mask and any original captions."""
    if isinstance(token, TaskWords):
        return TaskWords(
            token.values.expand(b, -1, -1),
            token.valid.expand(b, -1),
            token.captions * b,
        )
    return InstructionTokens(token.values.expand(b, -1, -1), token.valid.expand(b, -1))


def text_digest(token):
    """Hash the exact text tensor and validity mask to detect a different tokenizer or embedding."""
    h = hashlib.sha256()
    for a in (token.values, token.valid):
        h.update(a.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def report(info):
    """Emit one finite JSON log record and flush it so progress can be read without buffered output."""
    print(
        json.dumps(info, allow_nan=False, sort_keys=True, ensure_ascii=False),
        flush=True,
    )


def audit(fit):
    """Verify the model hash and camera shards, then read four H2 and four H8 examples. Return only aggregate counts."""
    from exwm_core.bridge.manifest import verify_model

    from .checkpoint import code_id

    result = {
        "model": verify_model(),
        "code": code_id(),
        "lag": fit.lag,
        "fit": fit.info,
        "rgb_files_sha256": fit.verify_rgb(),
        "sampled": {},
    }
    for step in (0, 3):
        h, rows = fit.draw(71, step, 4)
        r = fit.records(h, rows)
        result["sampled"][h] = {
            "roots": len(r.observed),
            "physical_ticks": int(r.prefix.sum()),
            "event_bits": int(r.events.global_events.valid.sum()),
        }
    return result


def main():
    """Load the approved world and task, run requested checks or optimize one named joint ablation."""
    p = parser()
    a = p.parse_args()
    if a.fit_pack:
        if a.physical_dir or a.transfer or a.lag != 2:
            p.error("--fit-pack replaces raw paths and uses lag 2")
    elif a.transfer and a.physical_dir:
        os.environ["EXWM_TRANSFER"] = str(a.transfer.resolve(strict=True))
    else:
        p.error("supply --fit-pack or both native source paths")
    # manifest.py reads the immutable transfer path at import. CLI owns process startup.
    from exwm_core.bridge.manifest import TRANSFER, publish, require

    from .checkpoint import code_id, install, load_world, read, save
    from .data import PINS, Fit
    from .fitpack import PortableFit
    from .loss import joint_loss

    def inputs():
        """Choose a portable fit directory or the native signed files. Both return the same observation and teacher interface."""
        return PortableFit(a.fit_pack) if a.fit_pack else Fit(a.physical_dir, a.lag)

    require(
        a.fit_pack is not None or TRANSFER.resolve() == a.transfer.resolve(),
        "start a new process for each transfer root",
    )
    size = int(os.environ.get("WORLD_SIZE", "1"))
    if a.check_data:
        require(size == 1, "run --check-data once, without torchrun")
        report(audit(inputs()))
        return
    if not (
        (a.world or a.foundation)
        and a.text_dir
        and a.instruction
        and a.instruction.strip()
    ):
        p.error("provide --world or --foundation, and --text-dir")
    if a.check_model:
        require(
            size == 1 and not a.resume,
            "use --check-model on one process, without --resume",
        )
    if a.train and not (
        a.mode
        and a.out
        and a.steps
        and min(a.steps, a.batch_size, a.save_every, a.log_every) > 0
        and a.seed >= 0
    ):
        p.error(
            "supply --mode, positive --steps and batch size, a non-negative seed and --out"
        )
    limit = a.steps if a.stop_at is None else a.stop_at
    if a.train and not (0 < limit <= a.steps):
        p.error("--stop-at outside planned duration")
    require_task(a.instruction)
    verify_text(a.text_dir)
    if a.variant == "no_history" and not a.lag:
        p.error("history control requires the same nonzero lag")
    require(a.batch_size * size <= 100, "batch must fit distinct parents")
    cuda = torch.cuda.is_available()
    rank = int(os.environ.get("RANK", "0"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    device = torch.device("cuda", local) if cuda else torch.device("cpu")
    if cuda:
        torch.cuda.set_device(device)
    if size > 1:
        dist.init_process_group(backend="nccl" if cuda else "gloo")
    try:
        fit = inputs()
        if rank == 0:
            report(audit(fit))
        if size > 1:
            dist.barrier()
        text = FrozenText.from_local(a.text_dir)
        with torch.no_grad():
            token = encode_task(text, [a.instruction])
        del text
        token = TaskWords(
            token.values.float().to(device), token.valid.to(device), token.captions
        )
        if a.foundation:
            from .foundation import load_foundation

            world, world_sha = load_foundation(a.foundation, device, fit.bank)
        else:
            world, world_sha = load_world(a.world, device, fit.bank)
        if a.check_model:
            with torch.no_grad():
                for i in (0, 3):
                    h, rows = fit.draw(a.seed, i, 1)
                    root, past, y, future = fit.batch(world, h, rows, device)
                    for m in MODES:
                        torch.manual_seed(a.seed)
                        candidate = (
                            Joint(
                                world.predictor,
                                Config(m, text_width=token.values.shape[-1]),
                            )
                            .to(device)
                            .eval()
                        )
                        candidate.calibrate(*fit.scale())
                        result = candidate(
                            root, language=token, history=past, query=y.query
                        )
                        result.export_code(h)
                        for end, keys in enumerate(y.keys, 1):
                            result.physical.rollout.check_keys(end, keys)
                        loss, _ = joint_loss(
                            result.proposal, y, future, candidate.arm_scale
                        )
                        report(
                            {
                                "route_check": m,
                                "horizon": h,
                                "world": world_sha,
                                "finite_loss": bool(loss.isfinite()),
                                "command_shape": list(result.proposal.commands.shape),
                                "trajectory_shape": list(
                                    result.physical.trajectory().shape
                                ),
                            }
                        )
            return
        cfg = Config(a.mode, text_width=token.values.shape[-1], variant=a.variant)
        torch.manual_seed(a.seed)
        net = Joint(world.predictor, cfg).to(device)
        net.calibrate(*fit.scale())
        net.train()
        net.physics.eval()
        params = [v for v in net.parameters() if v.requires_grad]
        opt = torch.optim.AdamW(params, lr=3e-4, weight_decay=0.01)
        meta = {
            "config": asdict(cfg),
            "world": world_sha,
            "world_type": "D293_GC0" if a.foundation else "released_GC1",
            "seed": a.seed,
            "steps": a.steps,
            "batch_size": a.batch_size,
            "processes": size,
            "lag": a.lag,
            "pins": PINS,
            "weights": loss_weights(a.variant),
            "instruction": a.instruction,
            "embedding": text_digest(token),
            "code": code_id(),
            "torch": str(torch.__version__),
        }
        if size > 1:
            peers = [None] * size
            dist.all_gather_object(peers, (meta, limit))
            require(all(m == (meta, limit) for m in peers), "rank input mismatch")
        start = 0
        if a.resume:
            payload, resume_hash = read(a.resume)
            install(net, payload, meta)
            opt.load_state_dict(payload["optimizer"])
            start = payload["step"]
            require(0 < start < limit, "no work left or wrong checkpoint")
        if size > 1:
            dist.all_gather_object(peers, (start, resume_hash if a.resume else None))
            require(all(t == peers[0] for t in peers), "resume mismatch between ranks")
        folder = a.out / meta["world_type"] / a.variant / a.mode / f"seed-{a.seed}"
        if rank == 0:
            if not a.resume:
                folder.mkdir(parents=True, exist_ok=False)
                publish(folder / "experiment.json", meta)
            else:
                require(
                    json.loads((folder / "experiment.json").read_text()) == meta
                    and a.resume.resolve()
                    == (folder / f"step-{start:08d}.pt").resolve()
                    and max(int(f.stem[5:]) for f in folder.glob("step-*.pt")) == start,
                    "resume latest checkpoint of this run only",
                )
            report(
                {
                    "run": str(folder),
                    "start": start,
                    "trainable": sum(x.numel() for x in params),
                    "meta": meta,
                }
            )
        if size > 1:
            dist.barrier()
        if not a.no_preload:
            fit.preload()
        runner = (
            DistributedDataParallel(
                net, device_ids=[local] if cuda else None, broadcast_buffers=False
            )
            if size > 1
            else net
        )
        text = text_batch(token, a.batch_size)
        for i in range(start, limit):
            h, global_rows = fit.draw(
                a.seed,
                i,
                size * a.batch_size,
                short_period=16 if a.variant == "prefix_1of16" else 4,
            )
            rows = global_rows[rank::size]
            root, past, y, future = fit.batch(world, h, rows, device)
            opt.zero_grad(set_to_none=True)
            prediction = runner(root, language=text, history=past)
            loss, terms = joint_loss(
                prediction.proposal, y, future, net.arm_scale, variant=a.variant
            )
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            opt.step()
            step = i + 1
            if step == 1 or step % a.log_every == 0 or step == limit:
                metrics = {"loss": loss.detach(), **terms, "grad_norm": norm}
                values = torch.stack(list(metrics.values()))
                if size > 1:
                    dist.all_reduce(values)
                    values /= size
                if rank == 0:
                    report(
                        dict(
                            step=step,
                            horizon=h,
                            global_rows=len(global_rows),
                            draw=hashlib.sha256(
                                global_rows.astype("<i8").tobytes()
                            ).hexdigest(),
                            **dict(zip(metrics, values.tolist(), strict=True)),
                        )
                    )
            if step % a.save_every == 0 or step == limit:
                if rank == 0:
                    digest = save(folder / f"step-{step:08d}.pt", net, opt, step, meta)
                    report({"step": step, "checkpoint_sha256": digest})
                if size > 1:
                    dist.barrier()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
