"""Benchmark case for adapter_merge_check: make(n, rng) returns a zero-argument call to time."""
import numpy as np

import adapter_merge_check as tool

SIZES = {"small": 200, "large": 5000}


def make(n, rng):
    d = 64
    deltas = {f"t{i}": rng.normal(0, 0.01, (d, d)) for i in range(3)}
    inputs = {f"t{i}": rng.normal(0, 1, (n, d)) for i in range(3)}
    return lambda: tool.check_adapters(deltas, inputs)
