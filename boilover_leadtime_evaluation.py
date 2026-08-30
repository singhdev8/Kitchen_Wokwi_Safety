# ============================================================
# boilover_leadtime_evaluation.py
#
# Companion to evaluate_gas_leak_leadtimes.py: measures Layer 2's
# (Random Forest's) early-warning lead time over the Layer 1 rule
# engine specifically for the Milk Boilover class, across 30
# independent trials generated from the classifier's own training
# distribution (gen_milk_boilover, verbatim from train.py) — not a
# separately-tuned generator, so the classifier is evaluated
# in-distribution.
#
# This is a DIFFERENT measurement from Layer 3's forecast lead time
# (see layer3_forecast_comparison.py, ~97.7s): that script uses a
# dedicated curve generator engineered to always cross 100°C for a
# clean, guaranteed-detection test of the linear forecaster
# specifically. This script instead asks a different question — how
# early does the *classifier* (Layer 2) alone recognize a genuine
# boil-over pattern, before Layer 1's rule fires? The two numbers are
# reported separately in the paper (Table II) for exactly this reason:
# they measure two different mechanisms and are not directly
# interchangeable or combinable into one blended figure.
#
# Uses the frozen CONF_THRESH from bridge.py (selected via
# threshold_selection.py on an independent validation set).
# ============================================================
import os
import numpy as np
import pandas as pd
import joblib

from bridge import CONF_THRESH, extract_features

BASE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE, 'outputs')
os.makedirs(OUT_DIR, exist_ok=True)

clf = joblib.load(os.path.join(BASE, 'wokwi_sim', 'kitchen_clf.pkl'))
BOILOVER_CLASS_IDX = 1   # CLASS_NAMES.index("Milk Boilover")
W = 30
dt = 1

# Rule-engine constants — verbatim from train.py's run_rule_engine()
TEMP_BOILOVER = 88
TEMP_RISE_RATE = 0.25
RULE_WINDOW = 5

N_TRIALS = 30
SEED_BASE = 3000   # disjoint from gas-leak eval (2000s) and threshold
                    # selection validation set (5000s/6000s/7000s)


def gen_milk_boilover(rng):
    # verbatim copy of train.py's gen_milk_boilover() — the classifier's
    # actual training distribution for this class
    ambient = 25 + rng.uniform(-3, 3)
    tau = rng.uniform(30, 55)
    rise = rng.uniform(65, 85)
    noise = rng.uniform(1.0, 4.0)
    gas_base = rng.uniform(300, 320)
    gas_amp = rng.uniform(5, 15)
    t = np.arange(0, rng.integers(400, 700), dt)
    temp = rise*(1 - np.exp(-t/tau)) + ambient + rng.standard_normal(len(t))*noise
    gas = gas_base + gas_amp*np.sin(t/rng.uniform(20, 40))
    return t, temp, gas, np.ones(len(t))


print(f"Running {N_TRIALS} Milk Boilover trials (CONF_THRESH={CONF_THRESH}, frozen "
      f"via threshold_selection.py)")
print("=" * 70)

rows = []
for trial in range(N_TRIALS):
    rng = np.random.default_rng(SEED_BASE + trial)
    t_arr, temp_arr, gas_arr, pres_arr = gen_milk_boilover(rng)

    temp_hist, gas_hist, pres_hist = [], [], []
    rule_fired_at = None
    ml_fired_at = None
    ml_fired_conf = None

    for i in range(len(t_arr)):
        temp_hist.append(temp_arr[i]); gas_hist.append(gas_arr[i]); pres_hist.append(pres_arr[i])

        if rule_fired_at is None:
            w_start = max(0, i - RULE_WINDOW)
            dT_avg = (temp_arr[i] - temp_arr[w_start]) / max((i - w_start)*dt, 1)
            if temp_arr[i] >= TEMP_BOILOVER and dT_avg >= TEMP_RISE_RATE and gas_arr[i] > 200:
                rule_fired_at = int(t_arr[i])

        if len(temp_hist) >= W and ml_fired_at is None:
            feats = extract_features(temp_hist, gas_hist, pres_hist, t_arr[i])
            probs = clf.predict_proba(feats)[0]
            pred_idx = int(np.argmax(probs))
            conf = float(probs[pred_idx]*100)
            if conf >= CONF_THRESH and pred_idx == BOILOVER_CLASS_IDX:
                ml_fired_at = int(t_arr[i])
                ml_fired_conf = conf

    if ml_fired_at is not None and rule_fired_at is not None and rule_fired_at > ml_fired_at:
        lead = rule_fired_at - ml_fired_at
    else:
        lead = None

    rows.append(dict(trial=trial, ml_fired_at=ml_fired_at,
                      ml_confidence=round(ml_fired_conf, 1) if ml_fired_conf is not None else None,
                      rule_fired_at=rule_fired_at, lead_time_s=lead))
    status = f"lead={lead:>4d}s" if lead is not None else "no valid lead"
    print(f"  trial {trial:>2d}  ML={str(ml_fired_at):>5}  rule={str(rule_fired_at):>5}  {status}")

df = pd.DataFrame(rows)
df.to_csv(os.path.join(OUT_DIR, 'boilover_leadtime_all_trials.csv'), index=False)

valid = df['lead_time_s'].dropna()
print("=" * 70)
print(f"\nValid lead-time measurements: {len(valid)}/{N_TRIALS} trials")
if len(valid):
    print(f"Mean lead time : {valid.mean():.1f}s +/- {valid.std(ddof=0):.1f}s")
    print(f"Median         : {valid.median():.1f}s")
    print(f"Range          : {valid.min()}s - {valid.max()}s")
print(f"\n✅ Saved: outputs/boilover_leadtime_all_trials.csv")
