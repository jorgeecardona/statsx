# ruff: noqa: INP001, T201, PTH123, B023, PLR2004
r"""Time the experiment checks and the state-space filter against statsmodels and pandas, one run.

Run from the repo root:

    OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 RAYON_NUM_THREADS=4 \\
        uv run --with statsmodels --with pandas python scripts/compare_experiment.py

It prints the versions, the machine, checks that both give the same numbers, and one line of JSON
for each timing. Each timing is the best of 5 runs after one warm-up run.
"""

from __future__ import annotations

import json
import os
import platform
import time
import warnings
from collections.abc import Callable

import numpy as np
import pandas as pd
import statsmodels
import statsmodels.api as sm
from statsmodels.tsa.statespace.structural import UnobservedComponents

import statsx
from statsx.experiment import adjusted_effect, ratio_effect
from statsx.statespace import (
    StateSpace,
    diffuse_start,
    ewma,
    filter_series,
    smooth,
    update,
)

REPEATS = 5
SIZES = (10_000, 100_000, 1_000_000)


def best(call: Callable[[], object], repeats: int = REPEATS) -> float:
    call()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        call()
        times.append(time.perf_counter() - start)
    return min(times)


def cpu() -> str:
    with open("/proc/cpuinfo") as handle:
        return next(
            line.split(":", 1)[1].strip() for line in handle if line.startswith("model name")
        )


def report(task: str, library: str, n: int, seconds: float) -> None:
    print(json.dumps({"task": task, "library": library, "n": n, "seconds": seconds}))


def experiment(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    arm = (rng.uniform(size=n) < 0.5).astype(float)
    x = rng.normal(size=(n, 3))
    y = 0.1 * arm + x @ np.array([0.5, 0.3, 0.1]) + rng.normal(size=n)
    return y, arm, x


def sm_adjust(y: np.ndarray, arm: np.ndarray, x: np.ndarray) -> float:
    centred = x - x.mean(axis=0)
    design = sm.add_constant(np.column_stack([arm, centred, arm[:, None] * centred]))
    return float(sm.OLS(y, design).fit(cov_type="HC1").params[1])


def units(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(1)
    unit = rng.integers(0, n // 5, size=n)
    arm_of_unit = (np.arange(n // 5) % 2).astype(float)
    den = rng.poisson(4.0, size=n) + 1.0
    num = den * (2.0 + 0.1 * arm_of_unit[unit]) + rng.normal(size=n)
    return num, den, arm_of_unit[unit], unit


def hand_delta(num: np.ndarray, den: np.ndarray, arm: np.ndarray, unit: np.ndarray) -> float:
    """What a user writes: sum by unit with pandas, then the delta method of each arm."""
    frame = pd.DataFrame({"u": unit, "y": num, "x": den, "a": arm}).groupby("u").sum()
    arm_of = pd.Series(arm).groupby(unit).first()
    out = []
    for flag in (1.0, 0.0):
        y, x = frame["y"][arm_of == flag].to_numpy(), frame["x"][arm_of == flag].to_numpy()
        r = y.sum() / x.sum()
        u = y - r * x
        out.append((r, float(u @ u) / (y.size - 1) / (y.size * x.mean() ** 2)))
    return out[0][0] - out[1][0]


def series(n: int) -> np.ndarray:
    rng = np.random.default_rng(2)
    return np.cumsum(rng.normal(0.0, 0.1, n)) + rng.normal(0.0, 1.0, n)


def main() -> None:
    warnings.simplefilter("ignore")
    print(
        json.dumps(
            {
                "machine": cpu(),
                "cpus": os.cpu_count(),
                "python": platform.python_version(),
                "statsx": getattr(statsx, "__version__", "dev"),
                "statsmodels": statsmodels.__version__,
                "pandas": pd.__version__,
                "numpy": np.__version__,
                "threads": os.environ.get("OMP_NUM_THREADS"),
            }
        )
    )
    y, arm, x = experiment(100_000)
    print(
        json.dumps(
            {
                "check": "adjusted effect, statsx minus statsmodels OLS with arm slopes",
                "gap": adjusted_effect(y, arm, x).effect - sm_adjust(y, arm, x),
            }
        )
    )
    num, den, a, u = units(100_000)
    print(
        json.dumps(
            {
                "check": "ratio effect, statsx minus the hand delta method",
                "gap": ratio_effect(num, den, a, unit=u).effect - hand_delta(num, den, a, u),
            }
        )
    )
    for n in SIZES:
        y, arm, x = experiment(n)
        report("adjusted effect", "statsx", n, best(lambda: adjusted_effect(y, arm, x)))
        report("adjusted effect", "statsmodels", n, best(lambda: sm_adjust(y, arm, x)))
        num, den, a, u = units(n)
        report("ratio effect", "statsx", n, best(lambda: ratio_effect(num, den, a, unit=u)))
        report("ratio effect", "pandas and numpy", n, best(lambda: hand_delta(num, den, a, u)))
    model = StateSpace.local_linear_trend(
        observation_variance=1.0, level_variance=0.01, slope_variance=1e-4
    )
    params = [1.0, 0.01, 1e-4]
    sm_model = lambda v: UnobservedComponents(v, "local linear trend")  # noqa: E731
    v = series(2000)
    ours = filter_series(model, diffuse_start(model), v).errors
    theirs = np.asarray(sm_model(v).filter(params).standardized_forecasts_error[0])
    print(
        json.dumps(
            {
                "check": "filter errors, largest gap after 10 values",
                "gap": float(np.nanmax(np.abs(ours[10:] - theirs[10:]))),
            }
        )
    )
    for n in SIZES:
        v = series(n)
        report("filter", "statsx", n, best(lambda: filter_series(model, diffuse_start(model), v)))
        report("filter", "statsmodels", n, best(lambda: sm_model(v).filter(params)))
        report(
            "smoother",
            "statsx",
            n,
            best(lambda: smooth(model, diffuse_start(model), v, require=False), 3),
        )
        report("smoother", "statsmodels", n, best(lambda: sm_model(v).smooth(params), 3))
        report("ewma", "statsx", n, best(lambda: ewma(v, weight=0.3)))
        report("ewma", "pandas", n, best(lambda: pd.Series(v).ewm(alpha=0.3, adjust=False).mean()))
    # one observation at a time, after 10,000 observations
    v = series(10_010)
    state = filter_series(model, diffuse_start(model), v[:10_000]).state
    new = v[10_000:]

    def one_by_one() -> None:
        s = state
        for value in new:
            s = update(model, s, float(value)).state

    base = sm_model(v[:10_000]).filter(params)

    def sm_extend() -> None:
        r = base
        for value in new:
            r = r.extend(np.array([value]))

    report("update, 10 observations one at a time", "statsx", 10, best(one_by_one))
    report("update, 10 observations one at a time", "statsmodels extend", 10, best(sm_extend, 3))


if __name__ == "__main__":
    main()
