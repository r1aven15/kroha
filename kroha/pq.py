"""Product quantisation: a 256-float vector (1024 bytes) becomes 16 bytes.

Trained on-device in a couple of seconds. This is what makes the memory small:
a document costs `m` bytes instead of `4 * dim` bytes.

All distances use ||x - c||^2 = ||x||^2 - 2 x.c + ||c||^2, so the heavy part is a
single matrix multiply per subspace — the same shape a phone NPU runs in int8.
"""

from __future__ import annotations

import numpy as np


def _sq_dist(X: np.ndarray, C: np.ndarray) -> np.ndarray:
    """(n, k) squared euclidean distances."""
    return ((X * X).sum(1)[:, None] - 2.0 * (X @ C.T) + (C * C).sum(1)[None, :]).astype(np.float32)


class PQ:
    def __init__(self, dim: int = 256, m: int = 16, k: int = 256, iters: int = 15, seed: int = 0):
        if dim % m:
            raise ValueError("dim must be divisible by m")
        self.dim, self.m, self.k_max, self.iters = dim, m, k, iters
        self.k = k
        self.dsub = dim // m
        self.centroids: np.ndarray | None = None
        self.rng = np.random.default_rng(seed)

    @property
    def nbytes_per_doc(self) -> int:
        return self.m

    def fit(self, X: np.ndarray) -> "PQ":
        if len(X) == 0:
            raise ValueError("need at least one vector to train")
        if len(X) == 1:
            X = np.vstack([X, X])  # один документ: кодовая книга из одного центроида
        k = max(2, min(self.k_max, len(X)))
        C = np.zeros((self.m, k, self.dsub), dtype=np.float32)
        for j in range(self.m):
            Xj = X[:, j * self.dsub : (j + 1) * self.dsub]
            Cj = Xj[self.rng.choice(len(Xj), size=k, replace=False)].copy()
            for _ in range(self.iters):
                assign = _sq_dist(Xj, Cj).argmin(1)
                new_C = Cj.copy()
                for c in range(k):
                    sel = Xj[assign == c]
                    if len(sel):
                        new_C[c] = sel.mean(0)
                if np.allclose(new_C, Cj):
                    break
                Cj = new_C
            C[j] = Cj
        self.centroids = C
        self.k = k
        return self

    def encode(self, X: np.ndarray) -> np.ndarray:
        if self.centroids is None:
            raise RuntimeError("PQ is not trained")
        X = np.atleast_2d(X)
        codes = np.zeros((len(X), self.m), dtype=np.uint8)
        for j in range(self.m):
            Xj = X[:, j * self.dsub : (j + 1) * self.dsub]
            codes[:, j] = _sq_dist(Xj, self.centroids[j]).argmin(1)
        return codes

    def decode(self, codes: np.ndarray) -> np.ndarray:
        """Approximate vector reconstruction, used to rerank candidates."""
        single = np.ndim(codes) == 1
        codes = np.atleast_2d(codes)
        out = np.zeros((len(codes), self.dim), dtype=np.float32)
        for j in range(self.m):
            out[:, j * self.dsub : (j + 1) * self.dsub] = self.centroids[j][codes[:, j]]
        return out[0] if single else out

    def adc_table(self, q: np.ndarray) -> np.ndarray:
        """(m, k) squared distances from the query to every centroid."""
        if self.centroids is None:
            raise RuntimeError("PQ is not trained")
        qs = q.reshape(self.m, self.dsub)
        table = np.zeros((self.m, self.centroids.shape[1]), dtype=np.float32)
        for j in range(self.m):
            table[j] = _sq_dist(qs[j : j + 1], self.centroids[j])[0]
        return table

    def search(self, q: np.ndarray, codes: np.ndarray, topn: int = 8) -> tuple[np.ndarray, np.ndarray]:
        if len(codes) == 0:
            return np.array([], dtype=int), np.array([], dtype=np.float32)
        table = self.adc_table(q)
        dist = np.zeros(len(codes), dtype=np.float32)
        for j in range(self.m):
            dist += table[j][codes[:, j]]
        topn = min(topn, len(codes))
        part = np.argpartition(dist, topn - 1)[:topn]
        part = part[np.argsort(dist[part])]
        return part, dist[part]

    def save(self, path) -> None:
        np.savez_compressed(path, centroids=self.centroids)

    def load(self, path) -> "PQ":
        with np.load(path) as data:
            self.centroids = data["centroids"]
        self.k = self.k_max = self.centroids.shape[1]
        return self
