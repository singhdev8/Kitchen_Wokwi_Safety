"""
evaluate_gas_leak_leadtimes.py

Computes ML-vs-rule-engine lead time for the Gas Leak scenario, averaged
over many independent trials, replacing the single cherry-picked
serial_output.txt demo number.

=== WHY THIS ISN'T JUST "LOOP OVER wokwi_sim/serial_gasleak_*.txt" ===
That was the first version of this script, and it gave Mean Lead Time =
152.1s +/- 55.4s -- wildly different from the single-file demo's 17s.
Investigated why before trusting either number:

  1. First bug found: bridge.py's deployment code started predicting
     after only 5 sensor readings, but train.py's extract_features()
     ONLY EVER builds full W=30-sample windows during training
     (`for i in range(W, len(t))`). Predicting on a 5-29 sample window
     is out-of-distribution input the model never saw -- this alone was
     causing near-instant, spurious "detections" in most files. Fixed
     (both here and in bridge.py) to require a full W=30 window before
     predicting. This brought the mean down to 152.1s +/- 55.4s but the
     gap to 17s was still enormous.

  2. Root cause: there are THREE inconsistent Gas Leak data generators
     in this repo, and the bulk wokwi_sim/serial_gasleak*.txt files
     don't match the distribution the classifier was actually trained
     on:
       - train.py's gen_gas_leak() (ACTUAL ML training data):
         ambient temp ~40-50C, presence ~85% YES
       - generate_wokwi_logs.py's serial_gasleak.txt:
         ambient temp ~28C, presence ~40-70%
       - GENERATE_AUG_SIM_RESULTS's serial_gasleak_001..025.txt:
         ambient temp ~22-35C, presence 20-90% (randomised per file)
     serial_output.txt (the original demo file) happens to have ambient
     ~44-45C / presence 100% YES -- i.e. it closely matches what the
     model actually trained on. The 25 bulk files use a substantially
     cooler, more "no-flame-at-all" ambient regime the model never saw
     for this class, which combined with a steadily rising gas signal
     is a much EASIER pattern to separate from the other (all warm,
     actively-cooking) classes -- explaining why the classifier fires
     almost the instant a full window is available on nearly all of
     them. That's a real result about generalisation to an easier,
     out-of-distribution case -- it is NOT a valid replacement for "how
     long does the model take to recognise gas leaks it was trained to
     recognise."

=== WHAT THIS SCRIPT ACTUALLY DOES ===
To get a statistically honest many-trial number that's still measuring
the SAME thing the original 25s/17s demo measured, this regenerates N
independent trials using train.py's own gen_gas_leak() (copied verbatim,
same formula/parameter ranges -- i.e. literally the distribution the
classifier was fit on), and computes lead time on each trial directly
from the raw arrays (no serial-text round trip needed). This mirrors
the exact same "reuse the training generator, randomise parameters,
run many independent trials" methodology already used for
layer3_forecast_comparison.py's 30 boil-over trials.
"""
import os
import numpy as np
import pandas as pd
import joblib

BASE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE, 'outputs')
os.makedirs(OUT_DIR, exist_ok=True)

clf = joblib.load(os.path.join(BASE, 'wokwi_sim', 'kitchen_clf.pkl'))
CLASS_NAMES = ["Normal Cooking", "Milk Boilover", "Gas Leak", "Timeout Risk", "Flame-out"]
GAS_LEAK_CLASS_IDX = 2
W = 30
CONF_THRESH = 80   # frozen via validation-set threshold selection — see
                    # threshold_selection.py
GAS_LEAK_THRESH = 400   # matches train.py's run_rule_engine GAS_LEAK_THRESH;
                         # validated against serial_output.txt where gas crosses
                         # 400ppm at t=65s, exactly matching the known-correct
                         # l1_fired_at=65 found via the real status-column text.
dt = 1                  # matches train.py's global dt

N_TRIALS = 30            # same trial count as the forecasting comparison


def gen_gas_leak(rng):
    """Verbatim copy of train.py's gen_gas_leak() -- the actual function
    used to generate ML training data for this class -- but parameterised
    with an explicit seeded Generator so trials are reproducible."""
    ambient = rng.uniform(40, 50)
    gas_start = rng.uniform(50, 200)
    leak_rate = rng.uniform(0.8, 2.5)
    total_t = rng.integers(200, 500)
    t = np.arange(0, total_t, dt)

    temp = ambient + 0.01 * t + 3 * np.sin(t / 50) + rng.standard_normal(len(t)) * 1.5
    gas = gas_start + leak_rate * t + rng.standard_normal(len(t)) * 8
    gas = np.maximum(0, gas)
    presence = rng.choice([0, 1], size=len(t), p=[0.15, 0.85])

    return t, temp, gas, presence


def extract_features(temp_hist, gas_hist, pres_hist, time_s):
    w_temp = np.array(temp_hist[-W:])
    w_gas  = np.array(gas_hist[-W:])
    w_pres = np.array(pres_hist[-W:])
    n = len(w_temp)
    return np.array([[
        np.mean(w_temp), np.mean(w_gas),
        np.polyfit(np.arange(n), w_temp, 1)[0],
        np.polyfit(np.arange(n), w_gas, 1)[0],
        np.max(w_temp), np.mean(w_pres),
        np.std(w_temp), np.std(w_gas),
        min(time_s / 1200.0, 1.0)
    ]])


print(f"Running {N_TRIALS} independent Gas Leak trials, using the SAME")
print("distribution (gen_gas_leak) the classifier was actually trained on...")
print("=" * 70)

rows = []
for trial in range(N_TRIALS):
    rng = np.random.default_rng(2000 + trial)
    t_arr, temp_arr, gas_arr, pres_arr = gen_gas_leak(rng)

    temp_hist, gas_hist, pres_hist = [], [], []
    ml_fired_at, l1_fired_at, ml_fired_conf = None, None, None

    for i in range(len(t_arr)):
        time_s = t_arr[i]
        temp_hist.append(temp_arr[i])
        gas_hist.append(gas_arr[i])
        pres_hist.append(pres_arr[i])

        if l1_fired_at is None and gas_arr[i] >= GAS_LEAK_THRESH:
            l1_fired_at = int(time_s)

        if len(temp_hist) >= W:
            features = extract_features(temp_hist, gas_hist, pres_hist, time_s)
            probs = clf.predict_proba(features)[0]
            pred_idx = int(np.argmax(probs))
            confidence = float(probs[pred_idx] * 100)
            if (ml_fired_at is None and confidence >= CONF_THRESH
                    and pred_idx == GAS_LEAK_CLASS_IDX):
                ml_fired_at = int(time_s)
                ml_fired_conf = confidence

    valid = (ml_fired_at is not None and l1_fired_at is not None
              and l1_fired_at > ml_fired_at)
    lead = (l1_fired_at - ml_fired_at) if valid else None

    rows.append(dict(trial=trial, ml_fired_at=ml_fired_at, l1_fired_at=l1_fired_at,
                      ml_confidence=round(ml_fired_conf, 1) if ml_fired_conf is not None else None,
                      lead_time_s=lead, valid=valid))
    status = f"lead={lead}s" if valid else "NO VALID LEAD"
    print(f"  trial {trial:>2}  ML={str(ml_fired_at):>5}s  L1={str(l1_fired_at):>5}s  {status}")

df = pd.DataFrame(rows)
df.to_csv(os.path.join(OUT_DIR, 'gas_leak_leadtimes_training_distribution.csv'), index=False)

valid_df = df[df['valid'] == True]
lead_times = valid_df['lead_time_s'].values

print("=" * 70)
print(f"Valid lead-time measurements: {len(lead_times)} / {len(df)} trials")
if len(lead_times) > 0:
    print(f"\nMean Lead Time : {lead_times.mean():.1f}s +/- {lead_times.std():.1f}s")
    print(f"Median         : {np.median(lead_times):.1f}s")
    print(f"Range          : {lead_times.min()}s - {lead_times.max()}s")
    rng = np.random.default_rng(42)
    boot_means = [rng.choice(lead_times, size=len(lead_times), replace=True).mean()
                  for _ in range(10000)]
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
    print(f"Bootstrap 95% CI on mean: {ci_lo:.1f}s - {ci_hi:.1f}s")
else:
    print("No valid lead-time measurements were found.")

print(f"\nSaved: outputs/gas_leak_leadtimes_training_distribution.csv")

# ── Figure: lead-time distribution across trials ──────────────
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

if len(lead_times) > 0:
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.boxplot(lead_times, vert=True, widths=0.5,
               patch_artist=True, boxprops=dict(facecolor='#1f77b4', alpha=0.6),
               medianprops=dict(color='black', linewidth=2))
    ax.scatter(np.full(len(lead_times), 1.15), lead_times, alpha=0.5, s=25, color='#1f77b4')
    ax.set_xticks([1]); ax.set_xticklabels(['Gas Leak (n=30 trials)'])
    ax.set_ylabel('ML lead time over Layer-1 rule engine (s)')
    ax.set_title(f'Figure — Gas Leak Early-Warning Lead Time\n'
                 f'(mean {lead_times.mean():.0f}s ± {lead_times.std():.0f}s, '
                 f'95% CI {ci_lo:.0f}-{ci_hi:.0f}s on the mean)',
                 fontweight='bold', fontsize=11)
    ax.grid(alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'gas_leak_leadtime_distribution.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: outputs/gas_leak_leadtime_distribution.png")
