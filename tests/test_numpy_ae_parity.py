"""Numerical parity test: pure NumPy Autoencoder + Adam vs PyTorch nn.Sequential + Adam (< 1e-5)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from iot50.numpy_ae import NumPyAutoencoder, create_initial_weights


def test_numpy_ae_matches_pytorch_adam_and_forward() -> None:
    w0 = create_initial_weights(42, input_dim=80)
    X_np = np.random.default_rng(7).normal(0.0, 1.0, size=(32, 80)).astype(np.float32)

    # Pure NumPy AE
    np_ae = NumPyAutoencoder(input_dim=80, optimizer="adam", lr=1e-3)
    np_ae.load_state(w0)
    for _ in range(5):
        recon, cache = np_ae.forward_with_cache(X_np)
        grads, _ = np_ae.backward(X_np, recon, cache)
        np_ae.step(grads)
    np_out = np_ae.forward(X_np)

    # PyTorch AE initialized with exact same weights
    layers = []
    dims = [80, 64, 32, 8, 32, 64, 80]
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        if i < len(dims) - 2:
            layers.append(nn.ReLU())
    pt_ae = nn.Sequential(*layers)
    pt_sd = {k: torch.from_numpy(v.copy()) for k, v in w0.items()}
    pt_ae.load_state_dict({k.replace("net.", ""): v for k, v in pt_sd.items()})
    opt = torch.optim.Adam(pt_ae.parameters(), lr=1e-3)
    X_pt = torch.from_numpy(X_np)
    for _ in range(5):
        opt.zero_grad()
        loss = nn.functional.mse_loss(pt_ae(X_pt), X_pt)
        loss.backward()
        opt.step()
    with torch.no_grad():
        pt_out = pt_ae(X_pt).numpy()

    max_diff = float(np.max(np.abs(np_out - pt_out)))
    assert max_diff < 1e-5, f"NumPy vs PyTorch max_diff={max_diff}"


def test_clipped_loss_caps_outlier_gradient_norm() -> None:
    w0 = create_initial_weights(11, input_dim=80)
    X = np.random.default_rng(3).normal(0.0, 0.5, size=(16, 80)).astype(np.float32)
    X[0] += 50.0  # extreme dirty attack outlier

    ae = NumPyAutoencoder(input_dim=80)
    ae.load_state(w0)
    r, c = ae.forward_with_cache(X)
    g_raw, l_raw = ae.backward(X, r, c, loss_clip_c=0.0)
    g_clip, l_clip = ae.backward(X, r, c, loss_clip_c=0.5)

    n_raw = sum(float(np.sum(v * v)) for v in g_raw.values()) ** 0.5
    n_clip = sum(float(np.sum(v * v)) for v in g_clip.values()) ** 0.5
    assert l_clip < l_raw
    assert n_clip < n_raw * 0.25


def test_noisy_training_reduces_benign_loss() -> None:
    w0 = create_initial_weights(5, input_dim=80)
    X = np.random.default_rng(9).normal(0.0, 0.3, size=(64, 80)).astype(np.float32)
    ae = NumPyAutoencoder(input_dim=80)
    ae.load_state(w0)
    l0 = ae.mse_loss(X)
    ae.train_round(X, 0, 100, 0, local_epochs=3, batch_size=32, noisy_train_std=0.05, loss_clip_c=1.0, anchor_x=X[:16])
    l1 = ae.mse_loss(X)
    assert l1 < l0
