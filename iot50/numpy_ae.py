"""Pure NumPy FP32 80-64-32-8-32-64-80 Autoencoder (15,128 params) with Adam/SGD & dirty-data defenses.

Matches PyTorch `nn.Sequential` + `nn.MSELoss` + `Adam` numerically (< 1e-5) while keeping
each container worker around ~35 MB RSS instead of ~400 MB for PyTorch.
"""
from __future__ import annotations

import hashlib
import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from .rng_streams import MODEL_INIT, NOISE, TRAIN, rng

DEFAULT_HIDDEN = (64, 32, 8, 32, 64)
DEFAULT_INPUT_DIM = 80


def layer_keys(dims: Tuple[int, ...]) -> List[Tuple[str, str]]:
    """Return PyTorch-compatible Sequential `(weight_key, bias_key)` pairs."""
    return [(f"net.{2 * i}.weight", f"net.{2 * i}.bias") for i in range(len(dims) - 1)]


def create_initial_weights(
    model_seed: int = 42,
    input_dim: int = DEFAULT_INPUT_DIM,
    hidden: Tuple[int, ...] = DEFAULT_HIDDEN,
    init_mode: str = "kaiming_uniform",
) -> Dict[str, np.ndarray]:
    """Deterministic initialization.

    - `kaiming_uniform`: uniform(-1/sqrt(fan_in), 1/sqrt(fan_in)) matching PyTorch Linear.
    - `xavier_uniform`: uniform(-sqrt(6/(fan_in+fan_out)), +sqrt(6/(fan_in+fan_out))) with bias=0
      (matching Kerem's optional/ae.py contract).
    """
    dims = tuple([int(input_dim)] + [int(h) for h in hidden] + [int(input_dim)])
    mode = str(init_mode).lower()
    if mode not in ("kaiming_uniform", "xavier_uniform"):
        raise ValueError(f"Unsupported init_mode: {init_mode}")
    g = rng(model_seed, MODEL_INIT, int(input_dim), len(hidden), 0 if mode == "kaiming_uniform" else 1)
    state: Dict[str, np.ndarray] = {}
    for i, (wk, bk) in enumerate(layer_keys(dims)):
        fan_in, fan_out = dims[i], dims[i + 1]
        if mode == "kaiming_uniform":
            bound = 1.0 / math.sqrt(fan_in)
            state[wk] = g.uniform(-bound, bound, size=(fan_out, fan_in)).astype(np.float32)
            state[bk] = g.uniform(-bound, bound, size=(fan_out,)).astype(np.float32)
        else:
            limit = math.sqrt(6.0 / float(fan_in + fan_out))
            state[wk] = g.uniform(-limit, limit, size=(fan_out, fan_in)).astype(np.float32)
            state[bk] = np.zeros((fan_out,), dtype=np.float32)
    return state


def clone_state(state: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    return {k: np.array(v, dtype=np.float32, copy=True) for k, v in state.items()}


def state_sha256(state: Dict[str, np.ndarray]) -> str:
    h = hashlib.sha256()
    for k in sorted(state.keys()):
        h.update(k.encode("utf-8"))
        h.update(np.ascontiguousarray(state[k], dtype=np.float32).tobytes(order="C"))
    return h.hexdigest()


def param_count(state: Dict[str, np.ndarray]) -> int:
    return int(sum(int(v.size) for v in state.values()))


def state_nbytes_fp32(state: Dict[str, np.ndarray]) -> int:
    return int(param_count(state) * 4)


def flatten_state(state: Dict[str, np.ndarray], keys: Optional[List[str]] = None) -> np.ndarray:
    ordered = keys if keys is not None else sorted(state.keys())
    return np.concatenate([np.ascontiguousarray(state[k], dtype=np.float32).ravel() for k in ordered])


def unflatten_state(vec: np.ndarray, template: Dict[str, np.ndarray], keys: Optional[List[str]] = None) -> Dict[str, np.ndarray]:
    ordered = keys if keys is not None else sorted(template.keys())
    out: Dict[str, np.ndarray] = {}
    offset = 0
    for k in ordered:
        n = int(template[k].size)
        out[k] = np.array(vec[offset : offset + n], dtype=np.float32).reshape(template[k].shape)
        offset += n
    return out


class NumPyAutoencoder:
    """FP32 Symmetric MLP Autoencoder with Adam, SGD-momentum, or plain SGD."""

    def __init__(
        self,
        input_dim: int = DEFAULT_INPUT_DIM,
        hidden: Tuple[int, ...] = DEFAULT_HIDDEN,
        optimizer: str = "adam",
        lr: float = 1e-3,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        momentum: float = 0.9,
        activation: str = "relu",
    ):
        self.input_dim = int(input_dim)
        self.hidden = tuple(int(h) for h in hidden)
        self.dims = tuple([self.input_dim] + list(self.hidden) + [self.input_dim])
        self.keys = layer_keys(self.dims)
        self.state_keys = sorted([k for pair in self.keys for k in pair])
        self.n_layers = len(self.keys)
        self.activation = str(activation).lower()
        if self.activation not in ("relu", "tanh"):
            raise ValueError(f"Unsupported activation: {activation}")
        self.state: Dict[str, np.ndarray] = create_initial_weights(42, self.input_dim, self.hidden)
        self.mask: Optional[Dict[str, np.ndarray]] = None

        self.optimizer = str(optimizer).lower()
        self.lr = float(lr)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.eps = float(eps)
        self.momentum = float(momentum)
        self._reset_opt_state()

    def _reset_opt_state(self) -> None:
        self._step = 0
        if self.optimizer == "adam":
            self._m = {k: np.zeros_like(v, dtype=np.float32) for k, v in self.state.items()}
            self._v = {k: np.zeros_like(v, dtype=np.float32) for k, v in self.state.items()}
        elif self.optimizer in ("sgd_momentum", "sgd_m"):
            self._m = {k: np.zeros_like(v, dtype=np.float32) for k, v in self.state.items()}
            self._v = {}
        elif self.optimizer == "sgd":
            self._m = {}
            self._v = {}
        else:
            raise ValueError(f"Unsupported optimizer: {self.optimizer}")

    def set_mask(self, mask: Optional[Dict[str, np.ndarray]]) -> None:
        if mask is None:
            self.mask = None
            return
        self.mask = {k: np.array(mask[k], dtype=np.float32, copy=True) for k in self.state_keys}
        self._apply_mask()

    def _apply_mask(self) -> None:
        if self.mask is None:
            return
        for k in self.state_keys:
            self.state[k] *= self.mask[k]

    def load_state(self, state: Dict[str, np.ndarray]) -> None:
        self.state = clone_state(state)
        self._apply_mask()

    def get_state(self) -> Dict[str, np.ndarray]:
        return clone_state(self.state)

    def forward_with_cache(self, X: np.ndarray) -> Tuple[np.ndarray, List[Tuple[np.ndarray, Optional[np.ndarray]]]]:
        a = np.asarray(X, dtype=np.float32)
        cache: List[Tuple[np.ndarray, Optional[np.ndarray]]] = []
        for i, (wk, bk) in enumerate(self.keys):
            W = self.state[wk]
            b = self.state[bk]
            z = a @ W.T + b
            if i < self.n_layers - 1:
                if self.activation == "relu":
                    act_deriv = (z > 0.0).astype(np.float32)
                    cache.append((a, act_deriv))
                    a = z * act_deriv
                else:
                    h = np.tanh(z).astype(np.float32)
                    act_deriv = (np.float32(1.0) - h * h).astype(np.float32)
                    cache.append((a, act_deriv))
                    a = h
            else:
                cache.append((a, None))
                a = z
        return a, cache

    def forward(self, X: np.ndarray) -> np.ndarray:
        recon, _ = self.forward_with_cache(X)
        return recon

    def mse_per_sample(self, X: np.ndarray) -> np.ndarray:
        xa = np.asarray(X, dtype=np.float32)
        if xa.shape[0] == 0:
            return np.empty(0, dtype=np.float64)
        recon = self.forward(xa)
        return np.mean((recon.astype(np.float64) - xa.astype(np.float64)) ** 2, axis=1)

    def mse_loss(self, X: np.ndarray) -> float:
        sc = self.mse_per_sample(X)
        return float(sc.mean()) if sc.size > 0 else 0.0

    def backward(
        self,
        X_target: np.ndarray,
        recon: np.ndarray,
        cache: List[Tuple[np.ndarray, Optional[np.ndarray]]],
        loss_clip_c: float = 0.0,
    ) -> Tuple[Dict[str, np.ndarray], float]:
        """Exact MSE backprop with optional per-sample clipped loss (SRS-SAV-07)."""
        tgt = np.asarray(X_target, dtype=np.float32)
        n, d = tgt.shape
        diff = recon - tgt  # (n, d)
        per_mse = np.mean(diff * diff, axis=1)  # (n,)

        c = float(loss_clip_c)
        if c > 0.0:
            scale = np.where(per_mse > c, np.sqrt(c / np.maximum(per_mse, 1e-12)), 1.0).astype(np.float32)
            # Reported loss uses capped values
            loss_val = float(np.mean(np.minimum(per_mse, c)))
            grad_out = (2.0 / float(n * d)) * diff * scale[:, None]
        else:
            loss_val = float(np.mean(per_mse))
            grad_out = (2.0 / float(n * d)) * diff

        grads: Dict[str, np.ndarray] = {}
        delta = grad_out
        for i in range(self.n_layers - 1, -1, -1):
            wk, bk = self.keys[i]
            a_prev, relu_mask = cache[i]
            if relu_mask is not None:
                delta = delta * relu_mask
            grads[wk] = (delta.T @ a_prev).astype(np.float32)
            grads[bk] = np.sum(delta, axis=0).astype(np.float32)
            if self.mask is not None:
                grads[wk] *= self.mask[wk]
                grads[bk] *= self.mask[bk]
            if i > 0:
                delta = delta @ self.state[wk]
        return grads, loss_val

    def step(self, grads: Dict[str, np.ndarray]) -> None:
        self._step += 1
        if self.optimizer == "adam":
            bc1 = 1.0 - self.beta1 ** self._step
            bc2 = 1.0 - self.beta2 ** self._step
            step_size = self.lr / bc1
            sqrt_bc2 = math.sqrt(bc2)
            for k in self.state_keys:
                gk = grads[k]
                m = self._m[k]
                v = self._v[k]
                m *= self.beta1
                m += (1.0 - self.beta1) * gk
                v *= self.beta2
                v += (1.0 - self.beta2) * (gk * gk)
                denom = (np.sqrt(v) / sqrt_bc2) + self.eps
                self.state[k] -= (step_size * m / denom).astype(np.float32)
        elif self.optimizer in ("sgd_momentum", "sgd_m"):
            for k in self.state_keys:
                v = self._m[k]
                v *= self.momentum
                v += grads[k]
                self.state[k] -= (self.lr * v).astype(np.float32)
        else:
            for k in self.state_keys:
                self.state[k] -= (self.lr * grads[k]).astype(np.float32)
        self._apply_mask()

    def train_round(
        self,
        X_train: np.ndarray,
        round_idx: int,
        train_seed: int,
        device_idx: int,
        local_epochs: int = 2,
        batch_size: int = 32,
        noisy_train_std: float = 0.0,
        loss_clip_c: float = 0.0,
        anchor_x: Optional[np.ndarray] = None,
        anchor_weight: float = 0.20,
    ) -> float:
        """Train locally using keyed mini-batches plus optional SRS-SAV-07 dirty-data defenses."""
        xa = np.asarray(X_train, dtype=np.float32)
        n = int(xa.shape[0])
        bs = min(int(batch_size), n)
        last_loss = 0.0
        has_anchor = anchor_x is not None and len(anchor_x) > 0 and float(anchor_weight) > 0.0
        anc = np.asarray(anchor_x, dtype=np.float32) if has_anchor else None
        aw = float(anchor_weight)

        for ep in range(int(local_epochs)):
            g = rng(train_seed, TRAIN, device_idx, round_idx, ep)
            perm = g.permutation(n)
            g_noise = rng(train_seed, NOISE, device_idx, round_idx, ep) if float(noisy_train_std) > 0.0 else None
            total = 0.0
            seen = 0
            for start in range(0, n, bs):
                idx = perm[start : start + bs]
                bx_tgt = xa[idx]
                if g_noise is not None:
                    bx_in = bx_tgt + g_noise.normal(0.0, float(noisy_train_std), size=bx_tgt.shape).astype(np.float32)
                else:
                    bx_in = bx_tgt
                recon, cache = self.forward_with_cache(bx_in)
                grads, b_loss = self.backward(bx_tgt, recon, cache, loss_clip_c=loss_clip_c)

                if anc is not None:
                    a_idx = g.choice(len(anc), size=min(len(anc), max(8, bs // 2)), replace=False)
                    a_batch = anc[a_idx]
                    a_recon, a_cache = self.forward_with_cache(a_batch)
                    a_grads, _ = self.backward(a_batch, a_recon, a_cache, loss_clip_c=0.0)
                    for k in self.state_keys:
                        grads[k] = (1.0 - aw) * grads[k] + aw * a_grads[k]

                self.step(grads)
                total += b_loss * float(len(idx))
                seen += len(idx)
            last_loss = total / max(seen, 1)
        return float(last_loss)
