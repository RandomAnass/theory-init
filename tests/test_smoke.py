"""Smoke test for the core method (src/). Runs via `pytest` or directly."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
import torch


def test_imports():
    import model, initializers  # noqa: F401
    from model import ReLUNet
    assert ReLUNet is not None


def test_relunet_forward_and_determinism():
    from model import ReLUNet
    arch = [4, 8, 8, 1]
    torch.manual_seed(0)
    net = ReLUNet(arch)  # default He init
    x = torch.randn(5, 4, dtype=torch.float64)
    y1, y2 = net(x), net(x)
    assert tuple(y1.shape) == (5, 1)
    assert torch.allclose(y1, y2), "forward not deterministic"
    expected = (4 * 8 + 8) + (8 * 8 + 8) + (8 * 1 + 1)
    assert net.param_count() == expected


def test_weight_loading_roundtrip():
    from model import ReLUNet
    arch = [3, 5, 1]
    W1 = np.random.RandomState(0).randn(5, 3); b1 = np.zeros(5)
    W2 = np.random.RandomState(1).randn(1, 5); b2 = np.zeros(1)
    net = ReLUNet(arch, [(W1, b1), (W2, b2)])
    assert net.get_flat_params().shape[0] == net.param_count()
    assert np.allclose(net.layers[0].weight.detach().cpu().numpy(), W1)


if __name__ == "__main__":
    test_imports()
    test_relunet_forward_and_determinism()
    test_weight_loading_roundtrip()
    print("SMOKE OK")
