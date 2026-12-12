"""Full-cardinality exclusive C/A, including zero-pT leaves and exact ties.

Four-vector order is (px, py, pz, E), in GeV. The heap and deliberately slow
reference have separate candidate-maintenance algorithms and identical physics.
No identity, label, source index, beam removal, or pruning enters clustering.
"""
from __future__ import annotations

from dataclasses import dataclass
import heapq
import math
import numpy as np


def physical_p4(p4):
    x = np.array(p4, dtype=np.float64, copy=True)
    if x.ndim != 2 or x.shape[1] != 4 or not len(x) or not np.isfinite(x).all():
        raise ValueError("Expected nonempty finite physical four-vectors")
    if np.any(x[:, 3] < 0):
        raise ValueError("Negative physical energy")
    mass2(x)
    x[x == 0] = 0.  # signed zeros cannot introduce a hidden physical tie key
    return x


def mass2(x):
    x = np.asarray(x, np.float64)
    e2 = x[..., 3] ** 2
    p2 = np.sum(x[..., :3] ** 2, axis=-1)
    m2 = e2 - p2
    if not np.isfinite(m2).all() or np.any(m2 < -1e-6 * np.maximum(np.maximum(e2, p2), 1.)):
        raise ValueError("Nonphysical invariant mass beyond roundoff tolerance")
    return np.maximum(m2, 0.)


def rapidity_phi(p4):
    x = np.asarray(p4, np.float64)
    y = .5 * np.log(np.maximum(x[..., 3] + x[..., 2], 1e-12) /
                     np.maximum(x[..., 3] - x[..., 2], 1e-12))
    return y, np.arctan2(x[..., 1], x[..., 0])


def wrap(x):
    return np.arctan2(np.sin(x), np.cos(x))


@dataclass(frozen=True)
class SplitTree:
    leaves: np.ndarray
    p4: np.ndarray
    children: np.ndarray
    parents: np.ndarray
    features: np.ndarray
    primary: np.ndarray

    @property
    def edges(self):
        n = len(self.leaves)
        edges = [(i, int(child)-n) for i, pair in enumerate(self.children)
                 for child in pair if child >= n]
        return np.array(edges + [(b, a) for a, b in edges], np.int64).reshape(-1, 2)

    def validate(self):
        n = len(self.leaves)
        if (self.p4.shape != (2*n-1, 4) or self.children.shape != (n-1, 2)
                or self.parents.shape != (n-1,) or self.features.shape != (n-1, 5)
                or self.primary.shape != (n-1,)):
            raise ValueError("Tree cardinality differs")
        for i, (a, b) in enumerate(self.children):
            if not 0 <= a < n+i or not 0 <= b < n+i or a == b:
                raise ValueError("Malformed tree children")
            np.testing.assert_array_equal(self.p4[n+i], self.p4[a] + self.p4[b])
        if not np.isfinite(self.features).all():
            raise ValueError("Nonfinite splitting features")
        if n > 1 and sorted(self.children.ravel().tolist()) != list(range(2*n-2)):
            raise ValueError("Lost or multiply used leaf/subtree")
        return self


def _cluster(p4, *, heap):
    leaves = physical_p4(p4)
    order = sorted(range(len(leaves)), key=lambda i: tuple(leaves[i]))
    leaves = leaves[order]
    n = len(leaves)
    vectors = [p.copy() for p in leaves]
    keys = [(tuple(p),) for p in leaves]
    active = set(range(n))
    children, features, candidates = [], [], []

    def candidate(i, j):
        if keys[j] < keys[i]:
            i, j = j, i
        ya, pa = rapidity_phi(vectors[i]); yb, pb = rapidity_phi(vectors[j])
        d2 = float((ya-yb)**2 + wrap(pa-pb)**2)
        return d2, keys[i], keys[j], i, j

    if heap:
        for i in range(n):
            for j in range(i+1, n):
                heapq.heappush(candidates, candidate(i, j))
    while len(active) > 1:
        if heap:
            while True:
                _, _, _, a, b = heapq.heappop(candidates)
                if a in active and b in active:
                    break
        else:
            ids = sorted(active)
            _, _, _, a, b = min(candidate(a, b) for ix, a in enumerate(ids) for b in ids[ix+1:])
        pta, ptb = (float(np.hypot(*vectors[i][:2])) for i in (a, b))
        if (-ptb, keys[b]) < (-pta, keys[a]):
            a, b, pta, ptb = b, a, ptb, pta
        ya, pa = rapidity_phi(vectors[a]); yb, pb = rapidity_phi(vectors[b])
        dy, dp = float(yb-ya), float(wrap(pb-pa))
        delta = math.hypot(dy, dp)
        v = vectors[a] + vectors[b]
        z = ptb/(pta+ptb) if pta+ptb else 0.
        features.append([math.log(max(ptb*delta, 1e-8)), math.log(max(delta, 1e-8)),
                         math.log(max(z, 1e-8)), math.log(max(math.sqrt(float(mass2(v))), 1e-8)),
                         (math.atan2(dy, dp)/math.pi) if dy or dp else 0.])
        children.append((a, b))
        new = len(vectors)
        vectors.append(v); keys.append(tuple(sorted(keys[a]+keys[b])))
        active.remove(a); active.remove(b)
        if heap:
            for other in sorted(active):
                heapq.heappush(candidates, candidate(new, other))
        active.add(new)
    children = np.asarray(children, np.int64).reshape(-1, 2)
    parents = np.full(n-1, -1, np.int64)
    for i, pair in enumerate(children):
        for child in pair:
            if child >= n:
                parents[child-n] = i
    primary = np.zeros(n-1, bool)
    node = 2*n-2
    while node >= n:
        primary[node-n] = True
        node = children[node-n, 0]
    return SplitTree(leaves, np.asarray(vectors), children, parents,
                     np.asarray(features, np.float64).reshape(-1, 5), primary).validate()


def cluster(p4):
    return _cluster(p4, heap=True)


def reference_cluster(p4):
    return _cluster(p4, heap=False)


def relations(tree):
    """Ordered self/parent/child/ancestor/descendant/other, plus clipped distance."""
    n = len(tree.parents)
    relation = np.full((n, n), 5, np.int64)
    distance = np.zeros((n, n), np.int64)
    paths = []
    for i in range(n):
        path = [i]
        while tree.parents[path[-1]] != -1:
            path.append(int(tree.parents[path[-1]]))
        paths.append(path)
    for i in range(n):
        for j in range(n):
            if i == j:
                r = 0
            elif tree.parents[i] == j:
                r = 1
            elif tree.parents[j] == i:
                r = 2
            elif j in paths[i]:
                r = 3
            elif i in paths[j]:
                r = 4
            else:
                r = 5
            common = next(k for k in paths[i] if k in paths[j])
            relation[i, j] = r
            distance[i, j] = min(8, paths[i].index(common)+paths[j].index(common))
    return relation, distance
