"""Compare the Layer 3 linear forecast with other methods on 30 boil-over runs.

Methods: linear fit, last-step slope, AR(1), Holt and ARIMA(1,1,0). Every
run is built to pass 100 C, so this tests timing, not whether a boil-over
can be told apart from normal cooking.
"""
import os
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import Holt

from common import OUT_DIR

warnings.filterwarnings('ignore')

HISTORY = 30        # seconds of temperature given to each method
HORIZON = 60        # forecast distance in seconds
OVERFLOW_THRESH = 100
STEP = 3            # forecast every 3 s, because refitting ARIMA and Holt is slow
N_TRIALS = 30
SEED = 1000


def boilover_run(rng):
    """Slow heating, then a rise past 100 C, then cooling."""
    ambient = rng.uniform(23, 27)
    rise = rng.uniform(75, 89)
    rise_tau = rng.uniform(350, 450)
    boil_start = int(rng.integers(450, 550))
    boil_temp = rng.uniform(100, 112)
    boil_tau = rng.uniform(100, 140)
    boil_time = int(rng.integers(350, 450))
    cool_tau = rng.uniform(700, 900)
    boil_end = boil_start + boil_time

    def heating(s):
        return rise * (1 - np.exp(-s / rise_tau)) + ambient

    def boiling(s):
        return start_temp + (boil_temp - start_temp) * (1 - np.exp(-s / boil_tau))

    start_temp = heating(boil_start)
    t = np.arange(boil_end + 400)
    temp = np.concatenate([
        heating(t[:boil_start]),
        boiling(t[boil_start:boil_end] - boil_start),
        ambient + (boiling(boil_time) - ambient) * np.exp(-(t[boil_end:] - boil_end) / cool_tau),
    ])
    return t, temp + rng.normal(0, 0.3, len(t))


def linear(w):
    slope, intercept = np.polyfit(np.arange(len(w)), w, 1)
    return slope * (len(w) + HORIZON) + intercept


def last_step(w):
    return w[-1] + (w[-1] - w[-2]) * HORIZON


def ar1(w):
    return AutoReg(w, lags=1, old_names=False).fit().predict(len(w), len(w) + HORIZON - 1)[-1]


def holt(w):
    return Holt(w).fit().forecast(HORIZON)[-1]


def arima(w):
    return ARIMA(w, order=(1, 1, 0)).fit().forecast(HORIZON)[-1]


METHODS = {'Linear (current)': linear, 'Naive dT/dt': last_step, 'AR(1)': ar1,
           'Holt': holt, 'ARIMA(1,1,0)': arima}


def forecast(method, window):
    try:
        return method(window)
    except Exception:       # statsmodels raises several types when a fit fails
        return np.nan


def main():
    errors = {name: [] for name in METHODS}
    leads = {name: [] for name in METHODS}

    for trial in range(N_TRIALS):
        t, temp = boilover_run(np.random.default_rng(SEED + trial))
        over = np.flatnonzero(temp >= OVERFLOW_THRESH)
        warned = {}
        for i in range(HISTORY, len(t) - HORIZON, STEP):
            for name, method in METHODS.items():
                value = forecast(method, temp[i - HISTORY:i])
                if np.isnan(value):
                    continue
                errors[name].append(value - temp[i + HORIZON])
                if value >= OVERFLOW_THRESH:
                    warned.setdefault(name, t[i])
        if len(over):
            for name, when in warned.items():
                leads[name].append(t[over[0]] - when)
        print(f"  run {trial + 1}/{N_TRIALS}")

    rows = []
    for name in METHODS:
        error, lead = np.array(errors[name]), leads[name]
        rows.append({'Method': name,
                     'MAE_C': round(np.mean(np.abs(error)), 2),
                     'RMSE_C': round(np.sqrt(np.mean(error ** 2)), 2),
                     'Mean_Lead_s': round(np.mean(lead), 1) if lead else None,
                     'Median_Lead_s': round(np.median(lead), 1) if lead else None,
                     'Std_Lead_s': round(np.std(lead), 1) if lead else None,
                     'Detected': f"{len(lead)}/{N_TRIALS}"})
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(OUT_DIR, 'forecast_method_comparison.csv'), index=False)
    print(table.to_string(index=False))

    names = [name for name in METHODS if leads[name]]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.boxplot([leads[name] for name in names])
    ax.set_xticklabels(names, rotation=15)
    ax.axhline(0, color='gray', linestyle='--', linewidth=1)
    ax.set_ylabel("Lead time (s), positive = before the crossing")
    ax.set_title("Lead Time by Forecasting Method", fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'forecast_method_comparison.png'),
                dpi=150, bbox_inches='tight')
    plt.close()


if __name__ == '__main__':
    main()
