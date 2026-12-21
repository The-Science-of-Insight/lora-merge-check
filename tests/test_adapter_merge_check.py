"""Tests for adapter_merge_check: it must reproduce the case study's measures exactly and refuse bad input.

Run: python test_adapter_merge_check.py   (or pytest)"""
from conftest import load_study
import io
import json
import os
import tempfile
from contextlib import redirect_stdout

import numpy as np

import adapter_merge_check as amc
inv = load_study()


def _world(seed=3, K=6, corr=0.0):
    rng = np.random.default_rng(seed)
    w = inv.world(rng, K, corr=corr)
    X = [w["sample"](i, 48) for i in range(K)]
    return rng, w, X


def test_measures_match_investigation_exactly():
    _, w, X = _world()
    D = w["deltas"]
    assert np.array_equal(amc.weight_cosine(D), inv.weight_cosine(D))
    assert np.array_equal(amc.cross_firing(D, X), inv.cross_firing(D, X))
    assert np.array_equal(amc.data_cosine(D, X), inv.data_cosine(D, X))
    G = amc.gram_merge(D, X)
    assert np.array_equal(G, inv.gram_merge(D, X))
    assert np.array_equal(amc.output_error(G, D, X), inv.output_error(G, D, X))


def test_reproduces_round1_rank_correlations():
    # Rerun round 1's pair study on 8 fresh sets and recompute it with the tool's own cross_firing.
    got = inv.pair_study(np.random.default_rng([inv.SEED, 99]), 8, 6, 48, 400)
    rng = np.random.default_rng([inv.SEED, 99])
    rf, rc = [], []
    for _ in range(8):
        w = inv.world(rng, 6)
        D = w["deltas"]
        cal = [w["sample"](i, 48) for i in range(6)]
        test = [w["sample"](i, 400) for i in range(6)]
        F, C = amc.cross_firing(D, cal), np.abs(amc.weight_cosine(D))
        p = [(i, j) for i in range(6) for j in range(6) if i != j]
        dmg = [1 - inv.agreement(w, D[i] + D[j], i, test[i]) for i, j in p]
        rf.append(inv.spearman([F[q] for q in p], dmg)); rc.append(inv.spearman([C[q] for q in p], dmg))
    assert abs(np.mean(rf) - got["rho_forecast"]) < 1e-12 and abs(np.mean(rc) - got["rho_cosine"]) < 1e-12
    assert got["rho_forecast"] > got["rho_cosine"] + 0.3      # the case study's direction, on a small rerun


def _with_tool(names, fn):
    """Run an investigation round with the tool's functions swapped in for investigate.py's own."""
    saved = {n: getattr(inv, n) for n in names}
    try:
        for n in names:
            setattr(inv, n, getattr(amc, n))
        inv.SCALE = 1.0
        return fn()
    finally:
        for n, f in saved.items():
            setattr(inv, n, f)


def test_round2_and_round4_numbers_match_results_json_exactly():
    here = os.path.dirname(os.path.abspath(__file__))
    res = json.load(open(os.path.join(here, "results.json")))["results"]
    r2 = _with_tool(["cross_firing", "data_cosine", "weight_cosine"],
                    lambda: inv.r2(np.random.default_rng([inv.SEED, 2])))
    for k, v in res["R2"]["rho"].items():
        assert abs(r2["rho"][k] - v) < 1e-12, k
    r4 = _with_tool(["gram_merge", "output_error"], lambda: inv.r4(np.random.default_rng([inv.SEED, 4])))
    for c in ("corr00", "corr05", "corr09"):
        for k in ("gram", "gram_error", "tuned_sum_error", "gram_gain", "rho_gram_error_vs_agreement",
                  "rho_tuned_sum_error_vs_agreement", "gram_gap_closed"):
            assert abs(r4[c][k] - res["R4"][c][k]) < 1e-12, (c, k)
    assert abs(r4["rho_error_vs_agreement"] - res["R4"]["rho_error_vs_agreement"]) < 1e-12


def test_fitted_scale_is_the_least_squares_optimum():
    _, w, X = _world(seed=5)
    D = w["deltas"]
    T, lam = amc.fitted_sum(D, X)
    loss = lambda l: float(np.sum(amc.output_error(l * sum(D), D, X) ** 2))
    assert all(loss(lam) <= loss(lam + e) + 1e-12 for e in (-0.05, -0.01, 0.01, 0.05))


def test_report_on_simulated_layer():
    _, w, _ = _world(seed=7, K=4, corr=0.9)
    names = ["math", "code", "chat", "sql"]
    deltas = {n: d for n, d in zip(names, w["deltas"])}
    inputs = {n: w["sample"](i, 96) for i, n in enumerate(names)}
    rep = amc.check_adapters(deltas, inputs)
    assert rep.n_cal == [72] * 4 and rep.n_held == [24] * 4
    assert np.allclose(np.diag(rep.cross_firing), 1)
    off = [rep.cross_firing[i, j] for i in range(4) for j in range(4) if i != j]
    assert rep.pairs()[0][2] == max(off) and len(rep.pairs()) == 12
    assert rep.errors["gram"].mean() < rep.errors["average"].mean()
    s = rep.summary()
    assert "cross-firing" in s and "gram" in s
    d = rep.to_dict()
    assert d["tool"].startswith("adapter_merge_check") and len(d["held_out_error"]["gram"]) == 4
    json.dumps(d)


def test_lora_factors_and_identical_adapters():
    rng = np.random.default_rng(0)
    B, A = rng.standard_normal((16, 2)), rng.standard_normal((2, 32))
    X = rng.standard_normal((64, 32))
    rep = amc.check_adapters({"a": (B, A), "b": B @ A}, {"a": X, "b": X.copy()})
    assert np.allclose(rep.weight_cosine, 1) and np.allclose(rep.cross_firing, 1)
    assert rep.errors["average"].max() < 1e-12            # merging an adapter with itself loses nothing
    assert abs(rep.scale - 0.5) < 1e-12


def _raises(f, exc=ValueError):
    try:
        f()
    except exc:
        return True
    return False


def test_rejects_bad_input():
    rng = np.random.default_rng(1)
    d = rng.standard_normal((8, 10)); X = rng.standard_normal((20, 10))
    assert _raises(lambda: amc.check_adapters({"a": d}, {"a": X}))                         # one adapter
    assert _raises(lambda: amc.check_adapters({"a": d, "b": d}, {"a": X, "c": X}))         # names differ
    assert _raises(lambda: amc.check_adapters({"a": d, "b": d[:, :9]}, {"a": X, "b": X}))  # shapes differ
    assert _raises(lambda: amc.check_adapters({"a": d, "b": d}, {"a": X, "b": X[:, :9]}))  # input width
    assert _raises(lambda: amc.check_adapters({"a": d, "b": d}, {"a": X, "b": X[:3]}))     # too few rows
    bad = X.copy(); bad[0, 0] = np.nan
    assert _raises(lambda: amc.check_adapters({"a": d, "b": d}, {"a": X, "b": bad}))       # NaN
    assert _raises(lambda: amc.check_adapters({"a": d, "b": np.zeros_like(d)}, {"a": X, "b": X}))  # dead adapter
    assert _raises(lambda: amc.check_adapters({"a": d, "b": d}, {"a": X, "b": X}, alpha=2))
    assert _raises(lambda: amc.check_adapters({"a": d, "b": np.ones(5)}, {"a": X, "b": X}))
    assert _raises(lambda: amc.check_adapters([d, d], [X, X]), TypeError)


def test_warnings_and_cli():
    rng = np.random.default_rng(2)
    d1, d2 = rng.standard_normal((8, 40)), rng.standard_normal((8, 40))
    X1, X2 = rng.standard_normal((12, 40)), rng.standard_normal((12, 40))
    rep = amc.check_adapters({"a": d1, "b": d2}, {"a": X1, "b": X2})
    assert any("calibration inputs" in w for w in rep.warnings)
    assert any("input dimensions" in w for w in rep.warnings)
    with tempfile.TemporaryDirectory() as t:
        p = os.path.join(t, "layer.npz")
        np.savez(p, delta_a=d1, B_b=d2[:, :4], A_b=np.eye(4, 40), X_a=X1, X_b=X2)
        buf = io.StringIO()
        with redirect_stdout(buf):
            amc.main([p, "--json"])
        out = json.loads(buf.getvalue())
        assert sorted(out["names"]) == ["a", "b"] and len(out["cross_firing"]) == 2


def test_isotropic_warning_fires_on_the_studys_isotropic_world_only():
    # Round 1's isotropic and structured worlds, six adapters, 48 inputs per task as in the study.
    for iso, expect in ((True, True), (False, False)):
        for seed in (11, 12, 13):
            rng = np.random.default_rng(seed)
            w = inv.world(rng, 6, iso=iso)
            names = [f"t{i}" for i in range(6)]
            rep = amc.check_adapters(dict(zip(names, w["deltas"])),
                                     {n: w["sample"](i, 48) for i, n in enumerate(names)})
            assert any("isotropic" in m for m in rep.warnings) == expect, (iso, seed, rep.warnings)


def test_npz_loader_rejects_unpaired_or_double_adapters():
    rng = np.random.default_rng(4)
    d = rng.standard_normal((8, 40)); X = rng.standard_normal((20, 40))
    B, A = d[:, :4], np.eye(4, 40)
    cases = {"A without B": dict(delta_a=d, A_b=A, X_a=X, X_b=X),
             "B without A": dict(delta_a=d, B_b=B, X_a=X, X_b=X),
             "delta and A": dict(delta_a=d, delta_b=d, A_b=A, B_b=B, X_a=X, X_b=X),
             "delta and B": dict(delta_a=d, delta_b=d, B_b=B, X_a=X, X_b=X)}
    with tempfile.TemporaryDirectory() as t:
        for label, arrays in cases.items():
            p = os.path.join(t, "bad.npz")
            np.savez(p, **arrays)
            try:
                amc._load_npz(p)
            except ValueError as e:
                assert "'b'" in str(e), label
            else:
                raise AssertionError(f"accepted {label}")
        p = os.path.join(t, "good.npz")
        np.savez(p, delta_a=d, A_b=A, B_b=B, X_a=X, X_b=X)
        deltas, inputs = amc._load_npz(p)
        assert sorted(deltas) == ["a", "b"] and np.array_equal(deltas["b"][0] @ deltas["b"][1], B @ A)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t(); print("pass", t.__name__)
        except Exception as e:
            failed += 1; print("FAIL", t.__name__, repr(e))
    print(f"{len(tests) - failed} passed, {failed} failed")
    raise SystemExit(1 if failed else 0)
