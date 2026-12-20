# ruff: noqa: INP001, T201, PTH123, B023
"""Time statsx against statsmodels on the filter and on the trend with a step, in one run.

Run from the repo root:

    uv run --with statsmodels python scripts/compare_statsmodels.py

It prints the versions, the machine, a check that both give the same numbers, and one line of
JSON for each timing. Each timing is the best of 5 runs after one warm-up run.
"""

from __future__ import annotations

import json
import os
import platform
import time
import warnings
from collections.abc import Callable

import numpy as np
import statsmodels
from statsmodels.tsa.statespace.structural import UnobservedComponents

import statsx
from statsx.conjugate import Beta
from statsx.detection import fit_step, fit_trend_with_detection
from statsx.filtering import anomaly_scores

NOISE, LEVEL = 1.0, 0.2
REPEATS = 5


def best(call: Callable[[], object]) -> float:
    call()
    times = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        call()
        times.append(time.perf_counter() - start)
    return min(times)


def cpu() -> str:
    with open("/proc/cpuinfo") as handle:
        return next(
            line.split(":", 1)[1].strip() for line in handle if line.startswith("model name")
        )


def series(n: int) -> np.ndarray:
    rng = np.random.default_rng(0)
    return np.cumsum(rng.normal(0.0, LEVEL**0.5, n)) + rng.normal(0.0, NOISE**0.5, n)


def sm_filter(y: np.ndarray) -> np.ndarray:
    model = UnobservedComponents(y, "local level")
    result = model.filter([NOISE, LEVEL])
    return np.asarray(result.standardized_forecasts_error[0])


def statsx_filter(y: np.ndarray) -> np.ndarray:
    return anomaly_scores(
        y,
        false_alarm_rate=0.01,
        observation_variance=NOISE,
        level_variance=LEVEL,
        require=False,
    ).errors


def counts(n: int) -> np.ndarray:
    rng = np.random.default_rng(1)
    p = np.where(np.arange(n) < n // 2, 0.2, 1.0)
    return rng.poisson(p * 100 * np.exp(rng.normal(0.0, 0.05, n))).astype(float)


def sm_trend(y: np.ndarray) -> object:
    step = (np.arange(y.size) >= y.size // 2).astype(float)[:, None]
    return UnobservedComponents(y, "local level", exog=step).fit(disp=False)


def statsx_trend(y: np.ndarray) -> object:
    return fit_step(y, changepoint=y.size // 2, harmonics=0, require=False)


def statsx_detection(y: np.ndarray) -> object:
    return fit_trend_with_detection(
        y, changepoints=[y.size // 2], detection=Beta(8, 32), harmonics=0, require=False
    )


def main() -> None:
    warnings.simplefilter("ignore")
    print(
        json.dumps(
            {
                "machine": cpu(),
                "cpus": os.cpu_count(),
                "python": platform.python_version(),
                "statsx": statsx.__version__ if hasattr(statsx, "__version__") else "dev",
                "statsmodels": statsmodels.__version__,
                "numpy": np.__version__,
                "threads": os.environ.get("OMP_NUM_THREADS"),
            }
        )
    )
    y = series(2000)
    ours, theirs = statsx_filter(y), sm_filter(y)
    # statsmodels starts with an approximate diffuse prior, so compare after the first values
    gap = float(np.nanmax(np.abs(ours[5:] - theirs[5:])))
    print(json.dumps({"check": "filter errors, largest gap after 5 values", "gap": gap}))
    for n in (1_000, 100_000, 1_000_000):
        y = series(n)
        for name, call in (("statsx", statsx_filter), ("statsmodels", sm_filter)):
            print(
                json.dumps(
                    {"task": "filter", "library": name, "n": n, "seconds": best(lambda: call(y))}
                )
            )
    for n in (104, 520, 2_600):
        y = counts(n)
        for task, name, call in (
            ("step", "statsx", statsx_trend),
            ("step", "statsmodels", sm_trend),
            ("detection", "statsx", statsx_detection),
        ):
            print(
                json.dumps(
                    {"task": task, "library": name, "n": n, "seconds": best(lambda: call(y))}
                )
            )


if __name__ == "__main__":
    main()
