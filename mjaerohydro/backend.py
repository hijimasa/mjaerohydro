"""The array library the models are written against: numpy, or torch for many environments
at once (on the CPU or on a GPU). The models do their arithmetic with the usual operators,
which numpy arrays and torch tensors share; what the two name differently is here."""
from __future__ import annotations

import numpy as np


class NumpyBackend:
    name = "numpy"

    def __init__(self, dtype=np.float64):
        self.dtype = dtype

    def array(self, x):
        return np.asarray(x, dtype=self.dtype)

    def bools(self, x):
        return np.asarray(x, dtype=bool)

    def zeros(self, shape):
        return np.zeros(shape, dtype=self.dtype)

    def full_bool(self, shape, value):
        return np.full(shape, value, dtype=bool)

    def copy(self, x):
        return np.array(x, copy=True)

    def to_numpy(self, x):
        return np.asarray(x)

    sin = staticmethod(np.sin)
    cos = staticmethod(np.cos)
    acos = staticmethod(np.arccos)
    atan2 = staticmethod(np.arctan2)
    sqrt = staticmethod(np.sqrt)
    exp = staticmethod(np.exp)
    log10 = staticmethod(np.log10)
    abs = staticmethod(np.abs)
    where = staticmethod(np.where)
    isfinite = staticmethod(np.isfinite)

    def maximum(self, a, b):
        return np.maximum(a, b)

    def minimum(self, a, b):
        return np.minimum(a, b)

    def clip(self, x, low, high):
        return np.minimum(np.maximum(x, low), high)

    def sum(self, x, axis):
        return np.sum(x, axis=axis)

    def amax(self, x, axis):
        return np.max(x, axis=axis)

    def amin(self, x, axis):
        return np.min(x, axis=axis)

    ceil = staticmethod(np.ceil)

    def take(self, table, index):
        """table[index] of a one-dimensional table, the index given as whole numbers in floats."""
        return table[np.asarray(index).astype(np.int64)]

    def index(self, x):
        """Whole numbers to pick with: x[:, index]."""
        return np.asarray(x, dtype=np.int64)

    def add_at(self, target, index, values):
        """target[:, index[k]] += values[:, k], an index met twice counted twice."""
        np.add.at(target, (slice(None), index), values)
        return target

    def stack(self, parts, axis=-1):
        return np.stack(np.broadcast_arrays(*parts), axis=axis)

    def cross(self, a, b):
        a, b = np.broadcast_arrays(a, b)
        out = np.empty(a.shape)  # (written out: numpy's own is slow for a few vectors)
        out[..., 0] = a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1]
        out[..., 1] = a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2]
        out[..., 2] = a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
        return out

    def eigh(self, a):
        """The values (..., n) and vectors (..., n, n), in columns, of symmetric matrices."""
        return np.linalg.eigh(a)

    def solve(self, a, b):
        """x of a @ x = b, for stacks of matrices a (..., n, n) and of vectors b (..., n)."""
        return np.linalg.solve(a, b[..., None])[..., 0]

    def errstate(self):
        return np.errstate(all="ignore")  # the branch a where() does not take may divide by zero


class TorchBackend:
    name = "torch"

    def __init__(self, device="cpu", dtype=None):
        import torch

        self.torch = torch
        self.device = torch.device(device)
        self.dtype = dtype or torch.float64
        for fn in ("sin", "cos", "acos", "atan2", "sqrt", "exp", "log10", "abs", "isfinite"):
            setattr(self, fn, getattr(torch, fn))

    def array(self, x):
        return self.torch.as_tensor(x, dtype=self.dtype, device=self.device)

    def bools(self, x):
        return self.torch.as_tensor(x, dtype=self.torch.bool, device=self.device)

    def zeros(self, shape):
        return self.torch.zeros(shape, dtype=self.dtype, device=self.device)

    def full_bool(self, shape, value):
        return self.torch.full(shape, bool(value), dtype=self.torch.bool, device=self.device)

    def copy(self, x):
        return x.clone()

    def to_numpy(self, x):
        return x.detach().cpu().numpy()

    def _t(self, x, like):
        if isinstance(x, self.torch.Tensor):
            return x
        if isinstance(like, self.torch.Tensor):
            return self.torch.as_tensor(x, dtype=like.dtype, device=like.device)
        return self.array(x)

    def _pair(self, a, b):
        like = a if isinstance(a, self.torch.Tensor) else b
        return self._t(a, like), self._t(b, like)

    def where(self, c, a, b):
        a, b = self._pair(a, b)
        return self.torch.where(c, a, b)

    def maximum(self, a, b):
        return self.torch.maximum(*self._pair(a, b))

    def minimum(self, a, b):
        return self.torch.minimum(*self._pair(a, b))

    def clip(self, x, low, high):
        return self.minimum(self.maximum(x, low), high)

    def sum(self, x, axis):
        return self.torch.sum(x, dim=axis)

    def amax(self, x, axis):
        return self.torch.amax(x, dim=axis)

    def amin(self, x, axis):
        return self.torch.amin(x, dim=axis)

    def ceil(self, x):
        return self.torch.ceil(x)

    def take(self, table, index):
        return table[index.long()]

    def index(self, x):
        return self.torch.as_tensor(x, dtype=self.torch.long, device=self.device)

    def add_at(self, target, index, values):
        return target.index_add_(1, index, values)

    def stack(self, parts, axis=-1):
        like = next(p for p in parts if isinstance(p, self.torch.Tensor))
        return self.torch.stack(self.torch.broadcast_tensors(*[self._t(p, like) for p in parts]), dim=axis)

    def cross(self, a, b):
        a, b = self.torch.broadcast_tensors(a, b)
        return self.torch.linalg.cross(a, b, dim=-1)

    def eigh(self, a):
        return tuple(self.torch.linalg.eigh(a))

    def solve(self, a, b):
        return self.torch.linalg.solve(a, b.unsqueeze(-1)).squeeze(-1)

    def errstate(self):
        import contextlib

        return contextlib.nullcontext()
