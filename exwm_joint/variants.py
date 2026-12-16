"""A single experimental intervention per run. Factors Mxy keep their original meaning."""

CONTROLLED = (
    "main",
    "no_text",
    "no_history",
    "no_visual_teacher",
    "no_contact",
    "no_object_motion",
    "no_goal_loss",
    "visual_query_only",
    "no_goal_gradient",
    "one_round",
    "prefix_1of16",
)


def loss_weights(arm):
    """Return an independent scalar weight map with only the requested auxiliary terms disabled."""
    from .loss import WEIGHTS

    if arm not in CONTROLLED:
        raise ValueError("unknown control")
    ignore = {
        "no_visual_teacher": {"visual"},
        "no_contact": {"contact"},
        "no_object_motion": {"objects"},
        "no_goal_loss": set(WEIGHTS) - {"arm", "jaw"},
    }.get(arm, set())
    return {k: 0.0 if k in ignore else v for k, v in WEIGHTS.items()}
