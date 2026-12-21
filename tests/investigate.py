"""Active synthesis: our own investigation, bounded at four rounds.

SLM Fine-Tuning, issue 23 (2026-12-11), candidate "Adapters that look orthogonal by weights still interfere
on real inputs" (theme expert-consolidation). Our own simulations, not peer reviewed, not evidence for the
theme's grade.

Opening question: before merging LoRA adapters, can a team tell from a few unlabeled inputs per task which
adapters will damage each other, and does a data-aware merge then recover the damage? We set no expected
answer. Each round's question was chosen after reading the previous round's result.

Simulated world: one adapted linear layer (d_in=128 -> d_h=64) inside a tiny frozen model,
logits = V relu((W0 + dW) x). Each task's inputs live in its own subspace plus a shared subspace; each LoRA
adapter dW_i = B_i A_i (rank r) reads mostly its task's directions and partly the shared ones. A task's
"skill" is agreement of the merged model's top class with its own solo adapter model on held-out inputs.

Run everything:   python investigate.py
Run one round:    python investigate.py R2
Faster, rougher:  python investigate.py --scale 0.25      (numpy only; also runs in the browser)
"""
import hashlib, json, sys, time
import numpy as np

SEED, SCALE = 20261211, 1.0
D_IN, D_H, N_CLS, M_TASK, M_SHARED = 128, 64, 10, 8, 8


def reps(n):
    return max(10, int(n * SCALE))


# ---------- the measures the tool implements ----------
def weight_cosine(deltas):
    """K x K cosine between flattened adapter updates."""
    F = np.stack([d.ravel() for d in deltas])
    F = F / np.linalg.norm(F, axis=1, keepdims=True)
    return F @ F.T


def cross_firing(deltas, X):
    """F[i, j] = ||dW_j X_i|| / ||dW_i X_i||: how strongly adapter j fires on task i's inputs, relative to
    task i's own adapter. X[i] is (n_i, d_in). The diagonal is 1."""
    K = len(deltas)
    out = np.zeros((K, K))
    for i in range(K):
        own = np.linalg.norm(X[i] @ deltas[i].T)
        for j in range(K):
            out[i, j] = np.linalg.norm(X[i] @ deltas[j].T) / own
    return out


def data_cosine(deltas, X):
    """K x K cosine of adapter updates in the data metric: <dW_i, dW_j>_C = tr(dW_i C dW_j'), with C the
    pooled uncentered second moment of all tasks' inputs. With C = I it is the weight cosine."""
    Xp = np.vstack(X)
    C = Xp.T @ Xp / len(Xp)
    K = len(deltas)
    M = np.array([[np.trace(deltas[i] @ C @ deltas[j].T) for j in range(K)] for i in range(K)])
    s = np.sqrt(np.diag(M))
    return M / np.outer(s, s)


def output_error(merged, deltas, X):
    """Per task, ||X_i (dW - dW_i)'|| / ||X_i dW_i'||: how far the merged layer's change is from the task's
    own adapter on that task's inputs. 0 is perfect; 1 is as large as the adapter's own effect."""
    return np.array([np.linalg.norm(x @ (merged - d).T) / np.linalg.norm(x @ d.T) for d, x in zip(deltas, X)])


def gram_merge(deltas, X, alpha=0.9, eps=1e-3):
    """Data-aware closed-form merge (RegMean form): argmin sum_i ||(dW - dW_i) G_i^(1/2)||^2 + eps*s*||dW||^2,
    G_i = alpha*X_i'X_i/n + (1-alpha)*diag. s is the mean diagonal of the summed Grams."""
    d = deltas[0].shape[1]
    Gs = []
    for x in X:
        G = x.T @ x / len(x)
        Gs.append(alpha * G + (1 - alpha) * np.diag(np.diag(G)))
    Gsum = sum(Gs)
    rhs = sum(dw @ G for dw, G in zip(deltas, Gs))
    reg = eps * np.trace(Gsum) / d
    return np.linalg.solve((Gsum + reg * np.eye(d)).T, rhs.T).T


# ---------- simulated world ----------
def orth(rng, d, m):
    q, _ = np.linalg.qr(rng.standard_normal((d, m)))
    return q


def world(rng, K, r=4, shared_read=(0.0, 0.8), shared_in=(0.5, 3.0), iso=False, scale=1.6, corr=0.0):
    """One simulated layer with K adapters. Returns dict with base weights, adapters and task samplers."""
    W0 = rng.standard_normal((D_H, D_IN)) / np.sqrt(D_IN)
    V = rng.standard_normal((N_CLS, D_H)) / np.sqrt(D_H)
    S = orth(rng, D_IN, M_SHARED)
    U = [orth(rng, D_IN, M_TASK) for _ in range(K)]
    g = rng.uniform(*shared_in, K)                                # strength of the shared input part, per task
    th = rng.uniform(*shared_read, K) * np.pi / 2                 # how much each adapter reads shared directions
    deltas = []
    for i in range(K):
        a_task = U[i] @ rng.standard_normal((M_TASK, r))
        a_sh = S @ rng.standard_normal((M_SHARED, r))
        A = np.cos(th[i]) * a_task / np.linalg.norm(a_task, axis=0) + np.sin(th[i]) * a_sh / np.linalg.norm(a_sh, axis=0)
        B = rng.standard_normal((D_H, r)) / np.sqrt(D_H)
        deltas.append(scale * B @ A.T)
    Q = [orth(rng, M_TASK, M_SHARED) for _ in range(K)] if corr > 0 else None   # task part -> shared part

    def sample(i, n, shared_mult=1.0):
        if iso:
            return rng.standard_normal((n, D_IN)) * 0.35
        zc = rng.standard_normal((n, M_TASK))
        sc = rng.standard_normal((n, M_SHARED))
        if Q is not None:                                         # shared part carries a trace of the task
            sc = corr * zc @ Q[i] + np.sqrt(1 - corr ** 2) * sc
        z = zc @ U[i].T
        s = sc @ S.T * g[i] * shared_mult
        return z + s + 0.1 * rng.standard_normal((n, D_IN))
    return {"W0": W0, "V": V, "deltas": deltas, "sample": sample, "K": K, "r": r}


def top_class(w, dW, X):
    return np.argmax(np.maximum(X @ (w["W0"] + dW).T, 0) @ w["V"].T, axis=1)


def agreement(w, dW, i, X):
    """Share of task i inputs where the merged model's top class equals task i's solo adapter model."""
    return float(np.mean(top_class(w, dW, X) == top_class(w, w["deltas"][i], X)))


# ---------- statistics ----------
def midrank(x):
    x = np.asarray(x, float)
    o = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    xs = x[o]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and xs[j + 1] == xs[i]:
            j += 1
        r[o[i:j + 1]] = (i + j) / 2
        i = j + 1
    return r


def spearman(a, b):
    ra, rb = midrank(a), midrank(b)
    ra, rb = ra - ra.mean(), rb - rb.mean()
    den = np.sqrt((ra * ra).sum() * (rb * rb).sum())
    return float((ra * rb).sum() / den) if den > 0 else 0.0


# ---------- rounds ----------
def pair_study(rng, n_sets, K, n_cal, n_test, iso=False, cal_mult=1.0):
    """Within each simulated set, rank directed pairs (i receives j) by damage of the additive merge
    dW_i + dW_j to task i, and correlate with |weight cosine| and with the cross-firing forecast."""
    rc, rf, dam, cosv = [], [], [], []
    for _ in range(n_sets):
        w = world(rng, K, iso=iso)
        D = w["deltas"]
        cal = [w["sample"](i, n_cal, cal_mult) for i in range(K)]
        test = [w["sample"](i, n_test) for i in range(K)]
        C = np.abs(weight_cosine(D))
        F = cross_firing(D, cal)
        d, c, f = [], [], []
        for i in range(K):
            for j in range(K):
                if i != j:
                    d.append(1 - agreement(w, D[i] + D[j], i, test[i]))
                    c.append(C[i, j])
                    f.append(F[i, j])
        rc.append(spearman(c, d)); rf.append(spearman(f, d))
        dam += d; cosv += c
    return {"rho_cosine": float(np.mean(rc)), "rho_forecast": float(np.mean(rf)),
            "forecast_beats_cosine": float(np.mean(np.array(rf) > np.array(rc))),
            "mean_damage": float(np.mean(dam)), "max_abs_cosine": float(np.max(cosv)),
            "median_abs_cosine": float(np.median(cosv)), "sets": n_sets}


def r1(rng):
    """Weight cosine versus a 48-input forecast, in structured inputs and in isotropic inputs."""
    n = reps(200)
    return {"structured": pair_study(rng, n, 6, 48, 400),
            "isotropic": pair_study(rng, n, 6, 48, 400, iso=True)}


def r2(rng):
    """How many calibration inputs; data-metric cosine; shifted calibration inputs. Same worlds for all."""
    n_sets, K, NS = reps(150), 6, (4, 8, 16, 48, 256)
    rho = {f"n{n}": [] for n in NS}
    rho["data_cosine_n48"], rho["shifted_n48"], rho["weight_cosine"] = [], [], []
    for _ in range(n_sets):
        w = world(rng, K)
        D = w["deltas"]
        test = [w["sample"](i, 400) for i in range(K)]
        big = [w["sample"](i, 256) for i in range(K)]
        shifted = [w["sample"](i, 48, 0.5) for i in range(K)]
        pairs = [(i, j) for i in range(K) for j in range(K) if i != j]
        dmg = [1 - agreement(w, D[i] + D[j], i, test[i]) for i, j in pairs]
        for n in NS:
            F = cross_firing(D, [b[:n] for b in big])
            rho[f"n{n}"].append(spearman([F[p] for p in pairs], dmg))
        Cd = np.abs(data_cosine(D, [b[:48] for b in big]))
        rho["data_cosine_n48"].append(spearman([Cd[p] for p in pairs], dmg))
        Fs = cross_firing(D, shifted)
        rho["shifted_n48"].append(spearman([Fs[p] for p in pairs], dmg))
        Cw = np.abs(weight_cosine(D))
        rho["weight_cosine"].append(spearman([Cw[p] for p in pairs], dmg))
    return {"rho": {k: float(np.mean(v)) for k, v in rho.items()},
            "rho_sd": {k: float(np.std(v)) for k, v in rho.items()}, "sets": n_sets}


LAMBDAS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)


def merge_methods(w, cal, test, alpha=0.9):
    """Mean agreement with each solo model on held-out inputs, for the base model and four merges."""
    D, K = w["deltas"], w["K"]
    total = sum(D)
    score = lambda dW, X: float(np.mean([agreement(w, dW, i, X[i]) for i in range(K)]))
    lam = max(LAMBDAS, key=lambda l: score(l * total, cal))      # tuned on calibration inputs, no labels
    return {"base": score(np.zeros_like(total), test), "sum": score(total, test),
            "average": score(total / K, test), "tuned_sum": score(lam * total, test),
            "gram": score(gram_merge(D, cal, alpha), test), "lambda": lam}


def r3(rng):
    """Merges versus number of adapters."""
    out = {}
    for K in (2, 4, 8, 12):
        rows = []
        for _ in range(reps(60)):
            w = world(rng, K)
            cal = [w["sample"](i, 48) for i in range(K)]
            test = [w["sample"](i, 400) for i in range(K)]
            rows.append(merge_methods(w, cal, test))
        out[f"K{K}"] = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
    return out


def r4(rng):
    """Shared part correlated with the task part; and whether layer-level error on unlabeled inputs tracks skill."""
    K, out, err_all, agr_all = 8, {}, [], []
    for c in (0.0, 0.5, 0.9):
        rows, ge, ga, te, ta = [], [], [], [], []
        for _ in range(reps(60)):
            w = world(rng, K, corr=c)
            D = w["deltas"]
            cal = [w["sample"](i, 48) for i in range(K)]
            held = [w["sample"](i, 48) for i in range(K)]              # unlabeled, as a team would hold out
            test = [w["sample"](i, 400) for i in range(K)]
            m = merge_methods(w, cal, test)
            G, T = gram_merge(D, cal), m["lambda"] * sum(D)
            m["gram_error"] = float(output_error(G, D, held).mean())
            m["tuned_sum_error"] = float(output_error(T, D, held).mean())
            err_all += [m["gram_error"], m["tuned_sum_error"]]
            agr_all += [m["gram"], m["tuned_sum"]]
            ge.append(m["gram_error"]); ga.append(m["gram"])
            te.append(m["tuned_sum_error"]); ta.append(m["tuned_sum"])
            rows.append(m)
        key = f"corr{int(round(10 * c)):02d}"
        out[key] = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
        out[key]["gram_gain"] = out[key]["gram"] - out[key]["tuned_sum"]
        # Added after independent review 1: the pooled correlation below mixes two merges and three settings.
        # Within one merge and one setting, does a set's layer error track its agreement?
        out[key]["rho_gram_error_vs_agreement"] = spearman(ge, ga)
        out[key]["rho_tuned_sum_error_vs_agreement"] = spearman(te, ta)
        # Share of the gap between the base model and the solo adapters (agreement 1) that the Gram merge closed.
        out[key]["gram_gap_closed"] = (out[key]["gram"] - out[key]["base"]) / (1 - out[key]["base"])
    out["rho_error_vs_agreement"] = spearman(err_all, agr_all)       # pooled over merges and settings
    return out


ROUNDS = {"R1": r1, "R2": r2, "R3": r3, "R4": r4}


def _own_sha():
    try:
        return hashlib.sha256(open(__file__, encoding="utf-8").read().encode()).hexdigest()
    except Exception:
        return ""


def main(argv):
    global SCALE
    if "--scale" in argv:
        SCALE = float(argv[argv.index("--scale") + 1])
    which = [a for a in argv if a in ROUNDS] or list(ROUNDS)
    out = {"seed": SEED, "scale": SCALE, "code_sha256": _own_sha(), "results": {}}
    for k in which:
        t0 = time.time()
        r = ROUNDS[k](np.random.default_rng([SEED, int(k[1])]))
        r["seconds"] = round(time.time() - t0, 1)
        out["results"][k] = r
    json.dump(out, sys.stdout, indent=1, default=float)


if __name__ == "__main__":
    main(sys.argv[1:])
