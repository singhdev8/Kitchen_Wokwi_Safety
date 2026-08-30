# ============================================================
# threshold_selection.py
#
# Selects CONF_THRESH (the early-alert confidence cutoff used by
# bridge.py and evaluate_gas_leak_leadtimes.py) via a proper
# validation-set procedure, kept fully separate from both:
#   - the classifier's own train/test split (StratifiedGroupKFold,
#     see train.py) — this validation set touches none of that data
#   - the 30-trial final evaluations (evaluate_gas_leak_leadtimes.py,
#     boilover_leadtime_evaluation.py) — those use seed bases 2000
#     and 3000; this script uses 5000/6000/7000, so nothing here was
#     seen during, or informs, the final reported lead-time trials.
#
# Backstory: CONF_THRESH was previously hardcoded to 59, inherited
# from the original project — git history shows it was hand-adjusted
# across commits (75 -> 65 -> 60 -> 59) with no validation procedure
# behind it. This script replaces that with a defensible, reproducible
# selection.
#
# Method: sweep candidate thresholds; for each, compute precision,
# recall, and false-positive rate (on Normal Cooking windows) using
# only this validation set. Select the lowest threshold that achieves
# zero measured false positives without reducing hazard recall. Freeze
# it. The 30-trial evaluation scripts import CONF_THRESH from bridge.py
# and never touch this selection process.
# ============================================================
import os
import numpy as np
import pandas as pd
import joblib

BASE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE, 'outputs')
os.makedirs(OUT_DIR, exist_ok=True)

clf = joblib.load(os.path.join(BASE, 'wokwi_sim', 'kitchen_clf.pkl'))
CLASS_NAMES = ["Normal Cooking", "Milk Boilover", "Gas Leak", "Timeout Risk", "Flame-out"]
GAS_LEAK_IDX = 2
BOILOVER_IDX = 1
W = 30
dt = 1
GAS_LEAK_THRESH = 400
TEMP_BOILOVER = 88
TEMP_RISE_RATE = 0.25
RULE_WINDOW = 5

# ── verbatim generators, matching train.py exactly ──────────────
def gen_gas_leak(rng):
    ambient = rng.uniform(40, 50); gas_start = rng.uniform(50, 200)
    leak_rate = rng.uniform(0.8, 2.5); total_t = rng.integers(200, 500)
    t = np.arange(0, total_t, dt)
    temp = ambient + 0.01*t + 3*np.sin(t/50) + rng.standard_normal(len(t))*1.5
    gas = gas_start + leak_rate*t + rng.standard_normal(len(t))*8
    gas = np.maximum(0, gas)
    presence = rng.choice([0, 1], size=len(t), p=[0.15, 0.85])
    return t, temp, gas, presence

def gen_milk_boilover(rng):
    ambient = 25 + rng.uniform(-3, 3); tau = rng.uniform(30, 55); rise = rng.uniform(65, 85)
    noise = rng.uniform(1.0, 4.0); gas_base = rng.uniform(300, 320); gas_amp = rng.uniform(5, 15)
    t = np.arange(0, rng.integers(400, 700), dt)
    temp = rise*(1-np.exp(-t/tau)) + ambient + rng.standard_normal(len(t))*noise
    gas = gas_base + gas_amp*np.sin(t/rng.uniform(20, 40))
    return t, temp, gas, np.ones(len(t))

def gen_normal_cooking(rng):
    ambient = rng.uniform(20, 30); tau = rng.uniform(250, 550); rise = rng.uniform(45, 70)
    noise = rng.uniform(1.0, 4.0); gas_base = rng.uniform(270, 330); gas_amp = rng.uniform(5, 30)
    t = np.arange(0, rng.integers(800, 1500), dt)
    temp = rise*(1-np.exp(-t/tau)) + ambient + rng.standard_normal(len(t))*noise
    gas = gas_base + gas_amp*np.sin(t/rng.uniform(40, 90)) + rng.standard_normal(len(t))*8
    gas += np.linspace(rng.uniform(-20, 20), rng.uniform(-20, 20), len(t))
    presence = rng.choice([0, 1], size=len(t), p=[0.15, 0.85])
    return t, temp, gas, presence

def extract_features(temp_hist, gas_hist, pres_hist, time_s):
    w_temp = np.array(temp_hist[-W:]); w_gas = np.array(gas_hist[-W:]); w_pres = np.array(pres_hist[-W:])
    n = len(w_temp)
    return np.array([[np.mean(w_temp), np.mean(w_gas), np.polyfit(np.arange(n), w_temp, 1)[0],
                       np.polyfit(np.arange(n), w_gas, 1)[0], np.max(w_temp), np.mean(w_pres),
                       np.std(w_temp), np.std(w_gas), min(time_s / 1200.0, 1.0)]])

# ── Build validation set — seeds 5000s/6000s/7000s (disjoint from
#    training and from the 30-trial evaluation seeds 2000s/3000s) ──
N_VAL = 20
print(f"Building validation set: {N_VAL} trials each of Gas Leak, Milk Boilover, Normal Cooking...")
val_trials = []
for i in range(N_VAL):
    val_trials.append(('GasLeak', *gen_gas_leak(np.random.default_rng(5000 + i))))
for i in range(N_VAL):
    val_trials.append(('Boilover', *gen_milk_boilover(np.random.default_rng(6000 + i))))
for i in range(N_VAL):
    val_trials.append(('Normal', *gen_normal_cooking(np.random.default_rng(7000 + i))))

# ── Precompute per-window predictions once; threshold sweep is then cheap ──
window_records = []
for trial_id, (scenario, t_arr, temp_arr, gas_arr, pres_arr) in enumerate(val_trials):
    temp_hist, gas_hist, pres_hist = [], [], []
    for i in range(len(t_arr)):
        temp_hist.append(temp_arr[i]); gas_hist.append(gas_arr[i]); pres_hist.append(pres_arr[i])
        if len(temp_hist) >= W:
            feats = extract_features(temp_hist, gas_hist, pres_hist, t_arr[i])
            probs = clf.predict_proba(feats)[0]
            pred_idx = int(np.argmax(probs))
            conf = float(probs[pred_idx]*100)
            window_records.append((scenario, trial_id, int(t_arr[i]), pred_idx, conf))

wdf = pd.DataFrame(window_records, columns=['scenario', 'trial_id', 't', 'pred_idx', 'conf'])
print(f"Validation set built: {len(val_trials)} trials, {len(wdf)} total windows\n")

rule_fired = {}
for trial_id, (scenario, t_arr, temp_arr, gas_arr, pres_arr) in enumerate(val_trials):
    if scenario == 'GasLeak':
        idx = np.where(gas_arr >= GAS_LEAK_THRESH)[0]
        rule_fired[trial_id] = int(t_arr[idx[0]]) if len(idx) else None
    elif scenario == 'Boilover':
        fired = None
        for i in range(len(t_arr)):
            w_start = max(0, i - RULE_WINDOW)
            dT_avg = (temp_arr[i] - temp_arr[w_start]) / max((i - w_start)*dt, 1)
            if temp_arr[i] >= TEMP_BOILOVER and dT_avg >= TEMP_RISE_RATE and gas_arr[i] > 200:
                fired = int(t_arr[i]); break
        rule_fired[trial_id] = fired

scenario_of = {tid: val_trials[tid][0] for tid in range(len(val_trials))}
target_idx = {'GasLeak': GAS_LEAK_IDX, 'Boilover': BOILOVER_IDX}

CANDIDATES = [50, 55, 60, 65, 70, 75, 80, 85, 90, 95]
results = []
for thresh in CANDIDATES:
    hazard_pred = wdf[(wdf['conf'] >= thresh) & (wdf['pred_idx'].isin([GAS_LEAK_IDX, BOILOVER_IDX]))]
    tp = 0; fp = 0
    for _, row in hazard_pred.iterrows():
        true_idx = target_idx.get(scenario_of[row['trial_id']], None)
        if true_idx is not None and row['pred_idx'] == true_idx:
            tp += 1
        else:
            fp += 1
    precision = tp/(tp+fp) if (tp+fp) > 0 else np.nan

    leads = []
    n_hazard_trials = 0; n_detected = 0
    for tid in range(len(val_trials)):
        scen = scenario_of[tid]
        if scen not in ('GasLeak', 'Boilover'):
            continue
        n_hazard_trials += 1
        tidx = target_idx[scen]
        sub = wdf[(wdf['trial_id'] == tid) & (wdf['conf'] >= thresh) & (wdf['pred_idx'] == tidx)]
        if len(sub) > 0:
            n_detected += 1
            ml_fired_at = int(sub['t'].min())
            rf = rule_fired.get(tid)
            if rf is not None and rf > ml_fired_at:
                leads.append(rf - ml_fired_at)
    recall = n_detected / n_hazard_trials if n_hazard_trials else np.nan

    normal_windows = wdf[wdf['scenario'] == 'Normal']
    normal_false_alarms = normal_windows[(normal_windows['conf'] >= thresh) &
                                          (normal_windows['pred_idx'].isin([GAS_LEAK_IDX, BOILOVER_IDX]))]
    fpr_normal = len(normal_false_alarms) / len(normal_windows) if len(normal_windows) else np.nan

    mean_lead = np.mean(leads) if leads else np.nan
    f1 = (2*precision*recall/(precision+recall)
          if (precision + recall and not np.isnan(precision) and not np.isnan(recall)) else np.nan)

    results.append(dict(threshold=thresh, precision=round(precision, 4), recall=round(recall, 4),
                         f1=round(f1, 4) if not np.isnan(f1) else None,
                         fpr_normal_windows=round(fpr_normal, 4),
                         mean_lead_s=round(mean_lead, 1) if leads else None,
                         n_hazard_trials_detected=f"{n_detected}/{n_hazard_trials}"))

rdf = pd.DataFrame(results)
print(rdf.to_string(index=False))
rdf.to_csv(os.path.join(OUT_DIR, 'threshold_sweep_results.csv'), index=False)

# ── Selection rule: lowest threshold achieving zero measured false
#    positives on Normal Cooking without sacrificing recall ────────
candidates_ok = rdf[(rdf['fpr_normal_windows'] == 0.0) & (rdf['recall'] == 1.0)]
selected = int(candidates_ok['threshold'].min()) if len(candidates_ok) else None

print(f"\n{'='*60}")
print(f"FROZEN CONF_THRESH = {selected}")
print(f"(lowest threshold with zero measured false positives on Normal")
print(f" Cooking validation windows, without reducing hazard recall)")
print(f"{'='*60}")
print(f"\n✅ Saved: outputs/threshold_sweep_results.csv")
print(f"\nNOTE: bridge.py and evaluate_gas_leak_leadtimes.py hardcode")
print(f"CONF_THRESH={selected} directly — this script documents and")
print(f"reproduces the selection, it does not write the value automatically.")
