import numpy as np
import torch

from ser.model import Head, fit_head, predict_head


def test_head_accepts_single_layer_and_layer_stack():
    assert Head(16, 8)(torch.randn(4, 16)).shape == (4, 8)
    assert Head(16, 8, n_layers=5)(torch.randn(4, 5, 16)).shape == (4, 8)


def test_fit_head_learns_separable_classes_despite_imbalance():
    rng = np.random.default_rng(0)
    centres = rng.normal(0, 3, size=(3, 16))
    counts = [10, 100, 100]                                # rare class 0
    x = np.concatenate([centres[c] + rng.normal(0, 0.5, size=(n, 16)) for c, n in enumerate(counts)])
    y = np.concatenate([np.full(n, c) for c, n in enumerate(counts)])
    head = fit_head(x.astype(np.float32), y, 3, seed=0, epochs=60)
    pred = predict_head(head, x.astype(np.float32))
    assert (pred[y == 0] == 0).mean() > 0.9
    assert (pred == y).mean() > 0.95
