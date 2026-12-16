"""Isolate the contribution of future reads while keeping joint weights fixed."""

import pytest
import torch
from test_model import fixture

from tools.frozen_query import summarize, without_future


@pytest.mark.parametrize("mode", ["M10", "M11"])
def test_only_readout_changes(mode):
    """Mask only the W-to-A read and check numerical equality of the unmodified original policy."""
    net, root, text = fixture(mode)
    with pytest.raises(ValueError):
        without_future(net)
    net.eval()
    ref = net.action_only(root, text)
    view = without_future(net)
    assert view.cfg.mode == "M0" + mode[2] and net.cfg.mode == mode
    assert all(x is y for x, y in zip(net.parameters(), view.parameters(), strict=True))
    assert (view.action_only(root, text) - ref).abs().max() > 0
    torch.testing.assert_close(net.action_only(root, text), ref, rtol=0, atol=0)
    with pytest.raises(ValueError):
        without_future(view)


def test_independent_unit():
    """Verify per-ancestor aggregation when two ancestors have unequal window counts."""
    rows = {
        ("a", 1): {"x": [1, 3], "none": None},
        ("a", 2): {"x": [3, 5], "none": None},
        ("b", 3): {"x": [1, 1], "none": None},
    }
    report = summarize(rows)
    assert report["x"]["parents"] == 2 and report["x"]["off_minus_on"] == 1
    assert report["none"] is None
