"""Build a linked API index from the exact checkout without importing a single model.

Run python tools/build_reference.py --check in a review. Every defined function
and class needs an explanation. The original model digest is checkpoint-bound,
so historical helpers missing a docstring have reviewed notes below.
"""

from __future__ import annotations

import argparse
import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "docs/api"
GROUPS = {
    "joint": ("Action and world queries", "exwm_joint"),
    "bridge": ("Observations and model assembly", "exwm_core/bridge"),
    "foundation": ("Frozen model sources", "exwm_core/model"),
    "libero": ("LIBERO and LIBERO-Plus", "benchmarks"),
    "examples": ("Runnable examples", "examples"),
    "tools": ("Audits and reproducibility", "tools"),
    "tests": ("Contract tests", "tests"),
}
# Keep archived code byte-compatible with published source fingerprints.
NOTES = {
    "d293_experts": {
        "D293Experts.__init__": "Load an approved tar archive for the supplied parent set. Build the in-memory command index.",
        "read": "Read one named member as a byte stream without extracting an archive.",
        "rows": "Read a Parquet member from that stream as Python records.",
    },
    "future_state_loss": {
        "StepTargets": "H0/H1 teacher batch. Origins [B,2,19,3], rotations [B,2,19,3,3], validity [B,19,4,3] and feedback [B,38].",
        "StepTargets.__post_init__": "Reject partial rotations, unreliable feedback and targets outside the H1 contract.",
        "LossReport": "Optional scalar total, component values, per-group reductions and four counts per term.",
        "_index": "Map arbitrary root IDs to contiguous group indices [B] on device and return group count.",
        "_average": "Reduce x along dim over the Boolean mask. Return a mean and a nonempty flag.",
        "_group": "Scatter valid values into n groups. Return [n] masked means and support flags.",
        "_clean": "Set unavailable coordinates to zero and reject nonfinite eligible values.",
        "_huber": "Elementwise unit-threshold robust penalty preserving the input shape.",
        "FutureStateLoss.__init__": "Configure one-step physical scales and grouping weights.",
        "FutureStateLoss.forward": "Compare a ForecastFrame to a signed H1 teacher using the H0 root. Return LossReport.",
        "add": "Accumulate one loss term and its counts over valid coordinates and hierarchy levels.",
    },
    "instruction": {
        "FrozenText.__init__": "Bind the frozen encoder, tokenizer and maximum token count for a batch of instructions."
    },
    "predictor": {
        "StepRoot.__post_init__": "Check the batch, canonical world frame, interface, observed keys and [B,19] rotation mask.",
        "StepRoot.from_scene": "Bind [B,32,96] Z to an already decoded scene at H0 without recompiling.",
        "StepRoot._pack": "Collect the initial physical state, snapshot and rotation flags into one StepRoot.",
        "StepRoot.select": "Select batch rows and their keys in the same order. Return a smaller or repeated root.",
        "_controller": "Apply a masked residual to [B,38] feedback and copy the deterministic previous command.",
        "_frame": "Pair a predicted physical state and latent with branch identities in a forecast frame.",
        "RootStep.__init__": "Configure the historical one-step transition and its physical heads.",
    },
    "predictor_linear": {
        "dense": "Wrap a continuous perturbation point and function in a fully supported TangentMap.",
        "physical": "Replace one physical input field at the chosen suffix boundary and differentiate that suffix.",
        "output": "Roll continuous inputs to the selected boundary and return the requested differentiable readout.",
    },
    "predictor_tj3": {
        "stack": "Stack the named per-root NumPy arrays into a batch-first Torch tensor.",
        "field": "Select observed H0 object coordinates only under the trusted teacher mask.",
        "relative": "Normalize a directional discrepancy by the larger norm or the noise floor.",
    },
    "representation_training": {
        "ResponseProbe.__init__": "Configure entity and masked prefix projections and a metric displacement readout.",
        "ResponseProbe.forward": "Map L3 latent [B,32,96] and controls [B,K,8,4] to object displacement per branch and horizon.",
    },
    "spatial_codec": {
        "_Basis.__init__": "Reserve means, gain and bases for two views of feature width size.",
        "_Basis.calibrate": "Estimate the retained basis and scale from training samples at a requested RMS.",
        "_Basis.forward": "Project [B,2,D] features to [B,2,192] normalized coefficients.",
        "_Basis.inverse": "Reconstruct [B,2,D] from retained [B,2,192] coefficients.",
        "SpatialCodec.__init__": "Set interface, calibrated appearance and geometry bases and persistent flags.",
        "SpatialCodec.get_extra_state": "Serialize schema version and robot interface along with the state dictionary.",
        "SpatialCodec.set_extra_state": "Reject an incompatible codec version or interface when restoring weights.",
        "SpatialCodec._residual": "Form valid normalized depth residuals for the geometric basis.",
    },
    "world_action": {
        "WorldActionConfig.__post_init__": "Check the historical stream masks, horizon, width and head constraints.",
        "_Layer.__init__": "Configure a masked attention layer in the experimental flow model.",
        "WorldAction.__init__": "Construct the archived flow head and its calibration buffers. The main recipe uses Joint.",
        "hide": "Mask an inaccessible feature slice with a fixed fill value.",
    },
    "world_action_loss": {
        "noisy": "Mix clean targets with sampled noise at time s and return mixture, flow and noise of equal shape."
    },
}
OVERRIDE = {
    "text_encoder": "Historical empty module. Current text entry points are instruction.FrozenText and exwm_joint.task.encode_task.",
    "predicter_actor_coupling": "Historical empty module. Use exwm_joint.model.Joint and predictor_v9.Predictor.",
    "world_action": "Historical flow experiment with noisy inputs. Excluded from all four public Joint runs.",
    "world_action_loss": "Historical training targets for the optional flow experiment.",
}


def summary(doc):
    """Return the first logical paragraph as escaped single-line Markdown."""
    first = re.split(r"\n\s*\n", doc.strip(), maxsplit=1)[0]
    return (
        " ".join(first.split())
        .replace("|", "&#124;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def symbols(node, prefix=""):
    """Yield dotted symbols recursively, including private helpers local to a method."""
    for n in ast.iter_child_nodes(node):
        if isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            name = prefix + n.name
            yield name, n
            yield from symbols(n, name + ".")
        else:
            yield from symbols(n, prefix)


def render(path):
    """Build the source-linked table for a Python file and count its classes and functions."""
    src = path.read_text()
    tree = ast.parse(src)
    rel = path.relative_to(ROOT).as_posix()
    link = "../../" + rel
    info = OVERRIDE.get(path.stem) or ast.get_docstring(tree)
    if not info:
        raise ValueError(f"Missing module description in {rel}")
    lines = [f"## [{rel}]({link})", "", summary(info), ""]
    entries = list(symbols(tree))
    if entries:
        lines += ["| Symbol and definition | Contract |", "|---|---|"]
    for name, n in entries:
        doc = (
            ast.get_docstring(n)
            or NOTES.get(path.stem, {}).get(".".join(name.split(".")[-2:]))
            or NOTES.get(path.stem, {}).get(n.name)
        )
        if not doc:
            raise ValueError(f"Missing documentation for {rel} / {name}")
        if isinstance(n, ast.ClassDef):
            title = "class " + name
            fields = [
                f"{a.target.id}: {ast.unparse(a.annotation)}"
                for a in n.body
                if isinstance(a, ast.AnnAssign) and isinstance(a.target, ast.Name)
            ]
            desc = summary(doc)
            if fields:
                desc += "<br>`" + ", ".join(fields).replace("|", "&#124;") + "`"
        else:
            args = ast.unparse(n.args)
            title = f"{name}({args})"
            if n.returns:
                title += " → " + ast.unparse(n.returns)
            desc = summary(doc)
        title = title.replace("|", "&#124;")
        lines.append(f"| [`{title}`]({link}#L{n.lineno}) | {desc} |")
    return "\n".join(lines), len(entries)


def main():
    """Write deterministic API pages or verify that all checked-in pages match the source."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    check = p.parse_args().check
    index = [
        "# API reference",
        "",
        "[Project](../../README.md) · [Tensor guide](../ARCHITECTURE.md) · [Runbook](../RUNBOOK.md)",
        "",
        "Signatures link to the implementation. The archived model files retain the exact digest used by existing checkpoints. A small set of original helpers is annotated externally in the reference builder.",
        "",
        "| Area | Files | Classes and functions |",
        "|---|---:|---:|",
    ]
    outputs = {}
    for slug, (title, folder) in GROUPS.items():
        modules = sorted((ROOT / folder).glob("*.py"))
        parts = [render(f) for f in modules]
        count = sum(n for _, n in parts)
        index.append(f"| [{title}]({slug}.md) | {len(parts)} | {count} |")
        contents = [
            f"# {title}",
            "",
            "[Index](README.md) · [Tensor guide](../ARCHITECTURE.md)",
            "",
        ]
        outputs[slug + ".md"] = (
            "\n".join(contents) + "\n\n".join(body for body, _ in parts) + "\n"
        )
    outputs["README.md"] = "\n".join(index) + "\n"
    for name, body in outputs.items():
        path = TARGET / name
        if check:
            if not path.exists() or path.read_text() != body:
                raise SystemExit(f"Stale documentation in {path}")
        else:
            path.write_text(body)


if __name__ == "__main__":
    main()
