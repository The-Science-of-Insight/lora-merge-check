# lora-merge-check

[![CI](https://github.com/The-Science-of-Insight/lora-merge-check/actions/workflows/ci.yml/badge.svg)](https://github.com/The-Science-of-Insight/lora-merge-check/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/soi-lora-merge-check.svg)](https://pypi.org/project/soi-lora-merge-check/)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](https://github.com/The-Science-of-Insight/lora-merge-check/blob/main/LICENSE)
![Status](https://img.shields.io/badge/status-prototype%2C%20simulation--tested-orange)

**In a simulated layer, task-distinct unlabeled inputs flag colliding LoRA adapters.**

adapter_merge_check is a Python prototype that takes each adapter's update and a few unlabeled inputs per task for one layer and returns how strongly each adapter fires on other tasks' inputs, three candidate merges with their errors, and warnings. Tested only in simulation, it is a screen to run before merging LoRA adapters; still test the merged model.

In its case study, and in the docstring below, this tool is called `adapter_merge_check`. Import it as `lora_merge_check`.

A product of [The Science of Insight](https://github.com/The-Science-of-Insight). It came out of a published
Small-model fine-tuning case study (2026-12-11): [overview](https://insight.agenticstandardmodel.ai/slm/2026-12-11/case/) · [paper](https://insight.agenticstandardmodel.ai/slm/2026-12-11/case/paper/) ·
[software](https://insight.agenticstandardmodel.ai/slm/2026-12-11/case/software/) · [knowledge graph](https://insight.agenticstandardmodel.ai/slm/2026-12-11/case/graph/).

## Install

```bash
pip install soi-lora-merge-check
```

numpy is the only dependency (pandas optional). Python 3.10 or newer.

## Use

```python
import lora_merge_check
```

```bash
lora-merge-check --help          # or: python -m lora_merge_check --help
```

| Function |
|---|
| `weight_cosine(deltas)` |
| `cross_firing(deltas, X)` |
| `data_cosine(deltas, X)` |
| `output_error(merged, deltas, X)` |
| `gram_merge(deltas, X, alpha=0.9, eps=1e-3)` |
| `fitted_sum(deltas, X)` |
| `check_adapters(deltas, inputs, alpha=0.9, eps=1e-3, holdout=0.25, seed=0)` |

## Worked example

[docs/examples/walkthrough.ipynb](examples/walkthrough.ipynb) applies the tool to data outside its case study, step by step, with outputs.

## When to trust it

Every result from this tool is scoped to the case study's simulation. The docstring below, copied verbatim from the reviewed code, says when to trust it and when not to.

```text
adapter_merge_check: before merging LoRA adapters, measure how much they fire on each other's inputs.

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
```

## Tests

The tests re-run the case study's simulation and check every number matches the published results exactly
(same seed, same code hash), check the tool's functions agree with the investigation's, and check bad input is
refused. CI builds the wheel, installs it and tests the installed package on Python 3.10 to 3.13.

```bash
pip install -e ".[test]"
pytest                 # everything
pytest -m "not slow"   # skip the full simulation re-run
```

## Benchmarks

```bash
python benchmarks/bench.py
```

## Documentation

[https://the-science-of-insight.github.io/lora-merge-check/](https://the-science-of-insight.github.io/lora-merge-check/) (built from `docs/` with `mkdocs serve`).

## Releases

Tag `vX.Y.Z` matching the version in `pyproject.toml`; the release workflow tests the wheel and publishes it
to PyPI with trusted publishing.

## License

Apache 2.0. Copyright The Science of Insight.
