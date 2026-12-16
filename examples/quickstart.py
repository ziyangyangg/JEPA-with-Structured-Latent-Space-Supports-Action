"""A fully offline forward pass on synthetic tensors, including a two-step action JVP.

Run from the checkout with python -m examples.quickstart. This deliberately starts
after the image and text encoders. Its outputs test interfaces, never accuracy.
"""

import torch

from exwm_core.model.decoder import InstructionTokens, SampleKey
from exwm_core.model.latent_formation import PhysicsCompiler, StructuredLatent
from exwm_core.model.latent_physics import controller_mask
from exwm_core.model.predictor import StepRoot
from exwm_core.model.predictor_v9 import Predictor, PredictorConfig, Run
from exwm_joint import Config, ControlCode, Joint


def example_root(tick: int) -> StepRoot:
    """Compile one artificial [1,32,96] Z with valid rotation columns and a 20 Hz timestamp."""
    z = 0.1 * torch.randn(1, 32, 96)
    z[:, 24, 38:76] = controller_mask("D293_OSC", z.device)
    # First two columns of the identity, in the exact order read by the compiler.
    z[:, 8:24, 3:9] = torch.tensor([1, 0, 0, 0, 1, 0])
    z[:, 25:28, 3:9] = z[:, 8:11, 3:9]
    key = SampleKey(
        "demo",
        0,
        f"example@{tick}",
        "observed",
        0,
        "D293_OSC",
        "world",
        (0, 1),
        "synthetic",
    )
    latent = StructuredLatent(z, "world", "D293_OSC")
    return StepRoot.compile(latent, PhysicsCompiler().requires_grad_(False), (key,))


def main():
    """Inspect proposal, physical rollout, structured Code and derivative shapes on CPU."""
    torch.set_num_threads(1)
    torch.manual_seed(71)
    past, current = example_root(16), example_root(18)
    physics = Predictor(PredictorConfig(run=Run.GC0))
    policy = Joint(physics, Config("M11", text_width=512)).eval().requires_grad_(False)

    # A real session uses Session.words to encode the actual BDDL instruction.
    words = InstructionTokens(
        torch.randn(1, 24, 512), torch.ones(1, 24, dtype=torch.bool)
    )
    with torch.no_grad():
        predicted = policy(current, language=words, history=(past,))
        actions = predicted.proposal.commands  # [1,8,7]

        # Two alternative command sequences sharing the very same observation.
        u = actions[:, None].repeat(1, 2, 1, 1)
        u[:, 1, 0, 0] = (u[:, 1, 0, 0] + 0.02).clamp(-1, 1)
        q = ControlCode(u=u).query("cpu")
        physical = policy(current, query=q).physical
        both = policy(current, language=words, query=q, history=(past,))
        torch.testing.assert_close(both.proposal.commands, actions)
        torch.testing.assert_close(both.physical.latent(8), physical.latent(8))
        print("Action plan       ", list(actions.shape))
        print("Future Z          ", list(physical.latent(8).shape))
        print("Rigid trajectories", list(physical.trajectory().shape))
        print("World Code        ", " / ".join(both.export_code(8)["blocks"]))

    # The H2 map differentiates six continuous OSC axes, excluding the binary jaw.
    linear = physical.tangent(physics, field="U", start=0, end=2)
    direction = torch.zeros_like(linear.point)
    direction[:, 0, 0] = 0.01
    response = linear.jvp(direction)
    if not response.isfinite().all():
        raise FloatingPointError("nonfinite directional response")
    print("JVP of H2 latent  ", list(response.shape))


if __name__ == "__main__":
    main()
