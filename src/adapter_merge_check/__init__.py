"""adapter_merge_check: before merging LoRA adapters, measure how much they fire on each other's inputs.

A tool from The Science of Insight case study on expert consolidation (SLM Fine-Tuning, 2026-12-11).
Prototype. Tested on our simulations only; not peer reviewed.

What it does, for ONE adapted linear layer at a time
  Give it each adapter's weight update dW_i (d_out x d_in, or the LoRA factors (B_i, A_i)) and a few
  unlabeled inputs to that layer from each task (rows of X_i, captured with a forward hook). It reports
    1. weight cosine between adapters (the usual screen),
    2. cross-firing F[i, j] = ||dW_j X_i|| / ||dW_i X_i||: how strongly adapter j changes this layer's output
       on task i's inputs, relative to task i's own adapter (the quantity Aharoni and Wolf call off-task
       cross-firing, and, for a linear layer, the directional change Hidekel and Raviv forecast),
    3. data-metric cosine tr(dW_i C dW_j') / norms, with C the pooled input second moment,
    4. three candidate merges (average, a scaled sum with the scale fitted on the calibration inputs, and the
       closed-form Gram merge in the RegMean form) and each one's output error on held-out inputs:
       ||X_i (merged - dW_i)'|| / ||X_i dW_i'|| per task (0 is perfect, 1 is as large as the adapter itself),
    5. warnings, and the Gram-merged update so you can try it.
  The scaled sum here ("fitted_sum") picks its scale in closed form by least squares on the layer output
  error. It is NOT the tuned sum evaluated in the case study, which chose its scale from ten values by
  agreement of the full model's top class, and fitted_sum was not tested in any round.

When to trust it (from the case study's simulations, one layer, tiny frozen model)
  - Cross-firing from 48 inputs per task ranked which adapter pairs damage each other in an additive merge
    with Spearman about 0.8 in structured inputs, while weight cosine and data-metric cosine were near 0.
    Sixteen inputs per task came close to 256.
  - The layer-level output error of a merge is NOT a per-merge reliability measure. Pooled over two merge
    methods and three input settings it correlated with final agreement at Spearman about -0.7, but most of
    that came from differences between methods and settings. Within one method and one setting, across
    simulated sets, it was weakly related to agreement for the Gram merge (Spearman about -0.6 to -0.4) and
    not related for the scaled sum (about -0.2 to +0.1). Treat it as a coarse screen,
    not as evidence that a particular merge keeps each task.

When not to trust it
  - It looks at one layer. Real interference also compounds across layers; run it per layer and still
    evaluate the merged model on your tasks before shipping.
  - Inputs that look alike for every task (close to isotropic): no measure ranked damage well there. The
    tool warns when the pooled inputs look isotropic (threshold calibrated on the case study's worlds only).
  - Cosines (weight or data-metric) measure whether two adapters push outputs the same way, not how loudly
    one fires on another's inputs; in our simulation only cross-firing tracked damage. Real adapters whose
    outputs align may behave differently.
  - The Gram merge stayed well short of the solo adapters in every setting we tried; even when the shared
    part of the inputs carried a strong trace of the task it closed less than two fifths of the gap between the
    base model and the solo adapters. A low output error here does not guarantee a good merge.
  - Fewer calibration inputs than input dimensions: the Gram merge then relies on the shrinkage alpha.
  - Fold the LoRA scaling (lora_alpha / r) into dW yourself before calling.

Use it from Python (numpy only)
  from adapter_merge_check import check_adapters
  rep = check_adapters({"math": dW_math, "code": (B_code, A_code), ...},
                       {"math": X_math, "code": X_code, ...})       # X: (n_i, d_in) layer inputs per task
  print(rep.summary())
  rep.to_dict()                 # for a notebook or CI job
  rep.merged["gram"]            # the Gram-merged update for this layer

Use it from the command line, on an .npz with arrays delta_<task> (or A_<task> and B_<task>) and X_<task>
  python adapter_merge_check.py layer.npz [--json] [--alpha 0.9] [--holdout 0.25]
"""
import argparse
import json
import sys
from dataclasses import dataclass, field

import numpy as np

__version__ = "0.1.0"
ISO_THRESHOLD = 0.7      # share of the white-noise participation ratio above which inputs count as isotropic


# ---------- measures (identical to investigate.py) ----------
def weight_cosine(deltas):
    """K x K cosine between flattened adapter updates."""
    F = np.stack([d.ravel() for d in deltas])
    F = F / np.linalg.norm(F, axis=1, keepdims=True)
    return F @ F.T


def cross_firing(deltas, X):
    """F[i, j] = ||dW_j X_i|| / ||dW_i X_i||. X[i] is (n_i, d_in). The diagonal is 1."""
    K = len(deltas)
    out = np.zeros((K, K))
    for i in range(K):
        own = np.linalg.norm(X[i] @ deltas[i].T)
        for j in range(K):
            out[i, j] = np.linalg.norm(X[i] @ deltas[j].T) / own
    return out


def data_cosine(deltas, X):
    """K x K cosine in the data metric tr(dW_i C dW_j'), C the pooled uncentered input second moment."""
    Xp = np.vstack(X)
    C = Xp.T @ Xp / len(Xp)
    K = len(deltas)
    M = np.array([[np.trace(deltas[i] @ C @ deltas[j].T) for j in range(K)] for i in range(K)])
    s = np.sqrt(np.diag(M))
    return M / np.outer(s, s)


def output_error(merged, deltas, X):
    """Per task, ||X_i (dW - dW_i)'|| / ||X_i dW_i'||."""
    return np.array([np.linalg.norm(x @ (merged - d).T) / np.linalg.norm(x @ d.T) for d, x in zip(deltas, X)])


def gram_merge(deltas, X, alpha=0.9, eps=1e-3):
    """Closed-form merge, RegMean form: argmin sum_i ||(dW - dW_i) G_i^(1/2)||^2 + ridge, with
    G_i = alpha * X_i'X_i / n_i + (1 - alpha) * diag(...) and ridge eps * mean diagonal of sum_i G_i."""
    d = deltas[0].shape[1]
    Gs = []
    for x in X:
        G = x.T @ x / len(x)
        Gs.append(alpha * G + (1 - alpha) * np.diag(np.diag(G)))
    Gsum = sum(Gs)
    rhs = sum(dw @ G for dw, G in zip(deltas, Gs))
    reg = eps * np.trace(Gsum) / d
    return np.linalg.solve((Gsum + reg * np.eye(d)).T, rhs.T).T


def fitted_sum(deltas, X):
    """lambda * sum_i dW_i with lambda minimizing sum_i output_error_i^2 on X (closed form, label-free)."""
    T = sum(deltas)
    num = den = 0.0
    for d, x in zip(deltas, X):
        own = np.linalg.norm(x @ d.T) ** 2
        xt = x @ T.T
        num += float(np.sum(xt * (x @ d.T))) / own
        den += float(np.sum(xt * xt)) / own
    lam = num / den if den > 0 else 0.0
    return lam * T, lam


# ---------- report ----------
@dataclass
class Report:
    names: list
    weight_cosine: np.ndarray
    cross_firing: np.ndarray
    data_cosine: np.ndarray
    errors: dict
    scale: float
    merged: dict = field(repr=False)
    warnings: list
    n_cal: list
    n_held: list

    def pairs(self):
        """Directed pairs (receiver, source) by cross-firing, highest first."""
        K = len(self.names)
        p = [(self.names[i], self.names[j], float(self.cross_firing[i, j]), float(self.weight_cosine[i, j]))
             for i in range(K) for j in range(K) if i != j]
        return sorted(p, key=lambda t: -t[2])

    def summary(self, top=8):
        lines = [f"adapter_merge_check {__version__}: {len(self.names)} adapters, one layer",
                 "Highest cross-firing (adapter j on task i's inputs, relative to i's own adapter):"]
        for i, j, f, c in self.pairs()[:top]:
            lines.append(f"  {j:>14} on {i:<14} {f:6.2f}   (weight cosine {c:+.3f})")
        lines.append(f"Held-out output error per task (0 perfect, 1 as large as the adapter; fitted scale {self.scale:.2f}):")
        lines.append("  " + f"{'task':<14}" + "".join(f"{m:>12}" for m in self.errors))
        for k, n in enumerate(self.names):
            lines.append("  " + f"{n:<14}" + "".join(f"{self.errors[m][k]:12.2f}" for m in self.errors))
        lines += [f"Warning: {w}" for w in self.warnings]
        lines.append("A screen for one layer, not a verdict: evaluate the merged model on your tasks.")
        return "\n".join(lines)

    def to_dict(self):
        return {"tool": f"adapter_merge_check {__version__}", "names": self.names,
                "weight_cosine": self.weight_cosine.round(6).tolist(),
                "cross_firing": self.cross_firing.round(6).tolist(),
                "data_cosine": self.data_cosine.round(6).tolist(),
                "held_out_error": {m: v.round(6).tolist() for m, v in self.errors.items()},
                "fitted_scale": self.scale, "pairs": self.pairs(), "warnings": self.warnings,
                "n_calibration": self.n_cal, "n_held_out": self.n_held}


def _as_delta(v, name):
    if isinstance(v, (tuple, list)) and len(v) == 2:
        B, A = (np.asarray(m, float) for m in v)
        if B.ndim != 2 or A.ndim != 2 or B.shape[1] != A.shape[0]:
            raise ValueError(f"{name}: LoRA factors must be (B: d_out x r, A: r x d_in)")
        return B @ A
    d = np.asarray(v, float)
    if d.ndim != 2:
        raise ValueError(f"{name}: an update must be a 2-D array (d_out x d_in) or a (B, A) pair")
    return d


def check_adapters(deltas, inputs, alpha=0.9, eps=1e-3, holdout=0.25, seed=0):
    """deltas: dict name -> dW (d_out x d_in) or (B, A); inputs: dict name -> X (n_i x d_in), the inputs this
    layer sees on task i. A share `holdout` of each X_i is kept aside to score the merges."""
    if not isinstance(deltas, dict) or not isinstance(inputs, dict):
        raise TypeError("deltas and inputs must be dicts keyed by task name")
    names = list(deltas)
    if len(names) < 2:
        raise ValueError("need at least two adapters")
    if set(names) != set(inputs):
        raise ValueError(f"tasks differ between deltas and inputs: {sorted(set(names) ^ set(inputs))}")
    if not 0 <= alpha <= 1 or eps <= 0 or not 0 < holdout < 1:
        raise ValueError("need 0 <= alpha <= 1, eps > 0 and 0 < holdout < 1")
    D = [_as_delta(deltas[n], n) for n in names]
    if len({d.shape for d in D}) != 1:
        raise ValueError("all updates must have the same shape")
    d_out, d_in = D[0].shape
    rng = np.random.default_rng(seed)
    cal, held, warn = [], [], []
    for n, d in zip(names, D):
        X = np.asarray(inputs[n], float)
        if X.ndim != 2 or X.shape[1] != d_in:
            raise ValueError(f"{n}: inputs must be (n, {d_in})")
        if not np.all(np.isfinite(X)) or not np.all(np.isfinite(d)):
            raise ValueError(f"{n}: non-finite values")
        if X.shape[0] < 4:
            raise ValueError(f"{n}: need at least 4 input rows")
        if np.linalg.norm(X @ d.T) == 0:
            raise ValueError(f"{n}: the adapter does not change this layer's output on its own inputs")
        idx = rng.permutation(X.shape[0])
        k = max(2, int(round(holdout * X.shape[0])))
        held.append(X[idx[:k]]); cal.append(X[idx[k:]])
    ncal = [len(x) for x in cal]
    if min(ncal) < 16:
        warn.append(f"only {min(ncal)} calibration inputs for some task; in our simulation rankings from "
                    "fewer than 16 were noticeably noisier")
    if min(ncal) < d_in:
        warn.append(f"fewer calibration inputs per task than input dimensions ({d_in}); the Gram merge leans on alpha")
    rank = sum(np.linalg.matrix_rank(d) for d in D)
    if rank >= 0.75 * d_in:
        warn.append(f"total adapter rank {rank} is close to the input width {d_in}; few unread directions remain")
    Xp = np.vstack(cal)
    s = np.linalg.svd(Xp - Xp.mean(0), compute_uv=False) ** 2
    # Participation ratio of the pooled inputs against its expected value for white noise of the same shape
    # (about N*d/(N+d) for N rows of width d). In the case study's isotropic world the ratio is near 1; in its
    # structured worlds it was below 0.5. Calibrated on those worlds only.
    n_rows = Xp.shape[0]
    if s.sum() > 0 and (s.sum() ** 2 / (s ** 2).sum()) > ISO_THRESHOLD * n_rows * d_in / (n_rows + d_in):
        warn.append("inputs are close to isotropic; no measure ranked damage well in that setting")
    T, lam = fitted_sum(D, cal)
    merged = {"average": sum(D) / len(D), "fitted_sum": T, "gram": gram_merge(D, cal, alpha, eps)}
    errors = {m: output_error(v, D, held) for m, v in merged.items()}
    F = cross_firing(D, cal)
    return Report(names, weight_cosine(D), F, data_cosine(D, cal), errors, lam, merged, warn, ncal,
                  [len(x) for x in held])


def _load_npz(path):
    z = np.load(path)
    files = set(z.files)
    deltas, inputs = {}, {}
    for k in sorted(files):
        if k.startswith("delta_"):
            t = k[6:]
            if "A_" + t in files or "B_" + t in files:
                raise ValueError(f"task {t!r}: give either delta_{t} or A_{t} and B_{t}, not both")
            deltas[t] = z[k]
        elif k.startswith("A_"):
            t = k[2:]
            if "B_" + t not in files:
                raise ValueError(f"task {t!r}: A_{t} has no matching B_{t}")
            deltas[t] = (z["B_" + t], z[k])
        elif k.startswith("B_"):
            if "A_" + k[2:] not in files:
                raise ValueError(f"task {k[2:]!r}: B_{k[2:]} has no matching A_{k[2:]}")
        elif k.startswith("X_"):
            inputs[k[2:]] = z[k]
    return deltas, inputs


def main(argv=None):
    ap = argparse.ArgumentParser(description="Check LoRA adapters for interference on real inputs before merging.")
    ap.add_argument("npz", help="arrays delta_<task> (or A_<task>, B_<task>) and X_<task>")
    ap.add_argument("--alpha", type=float, default=0.9)
    ap.add_argument("--holdout", type=float, default=0.25)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    deltas, inputs = _load_npz(a.npz)
    rep = check_adapters(deltas, inputs, alpha=a.alpha, holdout=a.holdout)
    print(json.dumps(rep.to_dict(), indent=1) if a.json else rep.summary())


if __name__ == "__main__":
    main()
