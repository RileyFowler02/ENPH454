"""Fit the slow and fast wave speeds and the delay offset from recordings
with known leak positions, and report leave-one-position-out accuracy.

Input: a CSV with columns  recording,distance_from_ch1_m,sensor_spacing_m
(one row per recording; paths relative to this file or absolute).

    python calibrate_speeds.py calibration.csv

Copy the printed C_SLOW_M_PER_S, C_FAST_M_PER_S and TAU_OFFSET_S into
src/leak_detection.py. Judge accuracy ONLY by the leave-one-position-out
errors, never by the errors on the positions used for fitting.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import src.leak_detection as ld
from src.loader import load_redpitaya_csv

SAMPLING_RATE_HZ = 20_000.0
C_SLOW_GRID = np.arange(250.0, 801.0, 10.0)
C_FAST_GRID = np.arange(900.0, 2501.0, 50.0)
OFFSET_GRID_S = np.arange(-2.0e-3, 2.0001e-3, 0.02e-3)
POSITION_POINTS = 151


def _load(table: pd.DataFrame, root: Path) -> list[dict]:
    runs = []
    for row in table.itertuples(index=False):
        path = Path(row.recording)
        path = path if path.is_absolute() else root / path
        data = load_redpitaya_csv(path)
        result = ld.analyze_leak(
            data["channel_1"].to_numpy(), data["channel_2"].to_numpy(),
            SAMPLING_RATE_HZ, sensor_spacing_m=float(row.sensor_spacing_m),
        )
        envelope = result.envelope / result.envelope.max()
        runs.append(dict(
            name=path.name, truth=float(row.distance_from_ch1_m),
            spacing=float(row.sensor_spacing_m), lag=result.lag_s,
            env=envelope, unreliable=result.unreliable,
        ))
    return runs


def _estimates(run: dict, c_slow: float, c_fast: float) -> np.ndarray:
    """Two-wave estimate of distance from Ch1 for every offset in the grid."""
    x = np.linspace(0.0, run["spacing"], POSITION_POINTS)
    diff = run["spacing"] - 2 * x
    lag, env = run["lag"], run["env"]
    dt = lag[1] - lag[0]
    score = np.zeros((len(OFFSET_GRID_S), len(x)))
    for c in (c_slow, c_fast):
        raw = diff[None, :] / c - OFFSET_GRID_S[:, None]
        idx = np.clip(np.rint((raw - lag[0]) / dt).astype(int), 0, len(env) - 1)
        score += env[idx]
    return x[np.argmax(score, axis=1)]


def fit(runs: list[dict]) -> tuple[float, float, float, float]:
    """Grid search minimising the median absolute position error."""
    best = (np.inf, None)
    for c_slow in C_SLOW_GRID:
        for c_fast in C_FAST_GRID:
            if c_fast <= c_slow * 1.5:
                continue
            errors = np.abs(np.stack(
                [_estimates(r, c_slow, c_fast) - r["truth"] for r in runs]
            ))
            median_err = np.median(errors, axis=0)
            k = int(np.argmin(median_err))
            if median_err[k] < best[0]:
                best = (median_err[k], (c_slow, c_fast, OFFSET_GRID_S[k]))
    c_slow, c_fast, offset = best[1]
    return c_slow, c_fast, offset, best[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("table", help="CSV: recording,distance_from_ch1_m,sensor_spacing_m")
    parser.add_argument("--include-unreliable", action="store_true",
                        help="Also fit on runs the analysis flags as unreliable.")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    table = pd.read_csv(args.table)
    runs = _load(table, root)
    if not args.include_unreliable:
        dropped = [r["name"] for r in runs if r["unreliable"]]
        runs = [r for r in runs if not r["unreliable"]]
        if dropped:
            print(f"Skipping {len(dropped)} unreliable runs: {', '.join(dropped)}")
    positions = sorted({(r["truth"], r["spacing"]) for r in runs})
    if len(positions) < 3:
        raise SystemExit("Need reliable runs at 3 or more different positions.")

    c_slow, c_fast, offset, err = fit(runs)
    print("\nFIT ON ALL POSITIONS (copy into src/leak_detection.py)")
    print(f"C_SLOW_M_PER_S = {c_slow:g}")
    print(f"C_FAST_M_PER_S = {c_fast:g}")
    print(f"TAU_OFFSET_S = {offset:.6f}")
    print(f"(median training error {err * 1000:.0f} mm; not a fair accuracy measure)")

    print("\nLEAVE-ONE-POSITION-OUT (the honest accuracy)")
    held_errors = []
    for pos in positions:
        train = [r for r in runs if (r["truth"], r["spacing"]) != pos]
        test = [r for r in runs if (r["truth"], r["spacing"]) == pos]
        cs, cf, off, _ = fit(train)
        k = int(np.argmin(np.abs(OFFSET_GRID_S - off)))
        for r in test:
            est = _estimates(r, cs, cf)[k]
            held_errors.append(abs(est - r["truth"]))
            print(f"  {r['name']}: true {r['truth'] * 1000:.0f} mm, "
                  f"predicted {est * 1000:.0f} mm (fit c_slow {cs:g}, c_fast {cf:g})")
    held = np.array(held_errors) * 1000
    print(f"\nHeld-out error: median {np.median(held):.0f} mm, max {held.max():.0f} mm")


if __name__ == "__main__":
    main()
