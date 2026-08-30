# ============================================================
# layer3_forecast_comparison.py
# Reviewer #2, item 2: "comparisons with more advanced time-series
# forecasting approaches would better justify the design choice"
#
# Reuses the EXACT Layer-3 phase-based temperature curve from train.py
# (Part 3), but generates N independent randomized trials of it and
# compares the paper's linear-extrapolation method against AR(1),
# Holt's linear trend, and ARIMA(1,1,0) on the same trials.
# ============================================================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os, warnings, time
warnings.filterwarnings('ignore')
from statsmodels.tools.sm_exceptions import ConvergenceWarning
warnings.simplefilter('ignore', ConvergenceWarning)
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import Holt
from statsmodels.tsa.ar_model import AutoReg

BASE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = f'{BASE}/outputs'
os.makedirs(OUT_DIR, exist_ok=True)

PRED_WINDOW = 30
HORIZON = 60
OVERFLOW_THRESH = 100
STEP = 3            # forecast recomputed every 3s (paper's method is every 1s;
                     # this keeps ARIMA/Holt refitting tractable across many trials)
N_TRIALS = 30
dt = 1


def gen_layer3_trial(rng):
    """Same 3-phase curve as train.py Part 3, with trial-level randomization
    of rise rates/targets/durations — mirrors real trial-to-trial variability."""
    ambient   = rng.uniform(23, 27)
    rise1     = rng.uniform(75, 89)      # phase-1 target temp component
    tau1      = rng.uniform(350, 450)
    t_mid     = int(rng.integers(450, 550))
    target2   = rng.uniform(100, 112)    # phase-2 target (must clear 100C to boil over)
    tau2      = rng.uniform(100, 140)
    dur2      = int(rng.integers(350, 450))
    decay_tau = rng.uniform(700, 900)
    noise     = 0.3

    t = np.arange(0, t_mid + dur2 + 400, dt)
    temp = np.zeros(len(t))

    m1 = t < t_mid
    temp[m1] = rise1 * (1 - np.exp(-t[m1] / tau1)) + ambient
    temp_at_mid = rise1 * (1 - np.exp(-t_mid / tau1)) + ambient

    m2 = (t >= t_mid) & (t < t_mid + dur2)
    t2 = t[m2] - t_mid
    temp[m2] = temp_at_mid + (target2 - temp_at_mid) * (1 - np.exp(-t2 / tau2))
    temp_at_end2 = temp_at_mid + (target2 - temp_at_mid) * (1 - np.exp(-dur2 / tau2))

    m3 = t >= t_mid + dur2
    t3 = t[m3] - (t_mid + dur2)
    temp[m3] = ambient + (temp_at_end2 - ambient) * np.exp(-t3 / decay_tau)

    temp += rng.normal(0, noise, len(t))
    return t, temp


def linear_forecast(w):
    x = np.arange(len(w))
    slope, intercept = np.polyfit(x, w, 1)
    return slope * (len(w) + HORIZON) + intercept

def ar1_forecast(w):
    try:
        m = AutoReg(w, lags=1, old_names=False).fit()
        return m.predict(start=len(w), end=len(w) + HORIZON - 1)[-1]
    except Exception:
        return np.nan

def holt_forecast(w):
    try:
        m = Holt(w).fit()
        return m.forecast(HORIZON)[-1]
    except Exception:
        return np.nan

def arima_forecast(w):
    try:
        m = ARIMA(w, order=(1, 1, 0)).fit()
        return m.forecast(HORIZON)[-1]
    except Exception:
        return np.nan

def naive_dtdt_forecast(w):
    # Reviewer's literal ask: the simplest possible T/dT/dt approach —
    # single instantaneous derivative (last 2 samples) extrapolated
    # linearly forward, vs. the least-squares fit over the full 30s
    # window used by the paper's actual method.
    dTdt_inst = w[-1] - w[-2]
    return w[-1] + dTdt_inst * HORIZON

METHODS = {'Linear (current)': linear_forecast, 'Naive dT/dt': naive_dtdt_forecast,
           'AR(1)': ar1_forecast, 'Holt': holt_forecast, 'ARIMA(1,1,0)': arima_forecast}

print("="*60)
print("  Layer 3 — Multi-Trial Forecasting Method Comparison")
print(f"  ({N_TRIALS} independent trials, step={STEP}s)")
print("="*60)

results = {name: {'abs_err': [], 'sq_err': [], 'lead_times': []} for name in METHODS}
t0 = time.time()
rng_master = np.random.default_rng(42)

for trial in range(N_TRIALS):
    rng = np.random.default_rng(1000 + trial)
    t, temp = gen_layer3_trial(rng)
    cross_mask = temp >= OVERFLOW_THRESH
    actual_cross_t = t[np.argmax(cross_mask)] if cross_mask.any() else None

    pred_cross_t = {name: None for name in METHODS}
    for i in range(PRED_WINDOW, len(t) - HORIZON, STEP):
        w = temp[i - PRED_WINDOW:i]
        future_actual = temp[i + HORIZON]
        for name, fn in METHODS.items():
            pred = fn(w)
            if np.isnan(pred):
                continue
            results[name]['abs_err'].append(abs(pred - future_actual))
            results[name]['sq_err'].append((pred - future_actual) ** 2)
            if pred >= OVERFLOW_THRESH and pred_cross_t[name] is None:
                pred_cross_t[name] = t[i]

    for name in METHODS:
        if pred_cross_t[name] is not None and actual_cross_t is not None:
            results[name]['lead_times'].append(actual_cross_t - pred_cross_t[name])
    print(f"  trial {trial+1}/{N_TRIALS} done (actual crossing t={actual_cross_t})")

print(f"\nTotal runtime: {time.time()-t0:.1f}s\n")

summary_rows = []
print("="*80)
print(f"{'Method':<18}{'MAE (C)':>10}{'RMSE (C)':>10}{'Mean lead (s)':>16}{'Median lead':>14}{'Detected':>12}")
print("="*80)
for name in METHODS:
    mae = np.mean(results[name]['abs_err'])
    rmse = np.sqrt(np.mean(results[name]['sq_err']))
    leads = results[name]['lead_times']
    mean_lead = np.mean(leads) if leads else np.nan
    median_lead = np.median(leads) if leads else np.nan
    std_lead = np.std(leads) if leads else np.nan
    print(f"{name:<18}{mae:>10.2f}{rmse:>10.2f}{mean_lead:>16.1f}{median_lead:>14.1f}{f'{len(leads)}/{N_TRIALS}':>12}")
    summary_rows.append(dict(Method=name, MAE_C=round(mae,2), RMSE_C=round(rmse,2),
                              Mean_Lead_s=round(mean_lead,1) if leads else None,
                              Median_Lead_s=round(median_lead,1) if leads else None,
                              Std_Lead_s=round(std_lead,1) if leads else None,
                              Detected=f"{len(leads)}/{N_TRIALS}"))

df = pd.DataFrame(summary_rows)
df.to_csv(f'{OUT_DIR}/forecast_method_comparison.csv', index=False)
print(f"\n✅ Saved: outputs/forecast_method_comparison.csv")

# ── Figure: lead-time distributions ────────────────────────────
fig, ax = plt.subplots(figsize=(8, 5))
plot_data = [results[name]['lead_times'] for name in METHODS if results[name]['lead_times']]
plot_labels = [name for name in METHODS if results[name]['lead_times']]
ax.boxplot(plot_data, labels=plot_labels)
ax.axhline(0, color='gray', linestyle='--', linewidth=1)
ax.set_ylabel("Lead time (s) — positive = warns before actual crossing")
ax.set_title("Figure — Forecasting Method Lead-Time Distributions", fontweight='bold')
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig(f'{OUT_DIR}/forecast_method_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"✅ Saved: outputs/forecast_method_comparison.png")
