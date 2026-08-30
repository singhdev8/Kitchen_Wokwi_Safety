# ============================================================
# robustness_sweep.py
# Reviewer #2, item 6: "robustness to sensor noise, calibration
# drift, false alarms, and varying environmental conditions
# should also be discussed."
#
# Loads the trained model from train.py (wokwi_sim/kitchen_clf.pkl),
# generates fresh evaluation trials at increasing perturbation
# severity, and reports accuracy/F1 degradation + false-alarm rate.
# ============================================================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import os, warnings
warnings.filterwarnings('ignore')
from sklearn.metrics import accuracy_score, f1_score

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = f'{BASE}/data'
OUT_DIR = f'{BASE}/outputs'
MODEL = f'{BASE}/wokwi_sim/kitchen_clf.pkl'

FEATURE_COLS = ['mean_temp','mean_gas','dT_dt','dG_dt','max_temp','presence','temp_std','gas_std','time_norm']
CLASS_NAMES = ["Normal Cooking", "Milk Boilover", "Gas Leak", "Timeout Risk", "Flame-out"]
W, dt = 30, 1

# ── Same generators as train.py (kept in sync manually — see train.py Part 2) ──
def gen_normal_cooking():
    ambient = np.random.uniform(20, 30); tau = np.random.uniform(250, 550)
    rise = np.random.uniform(45, 70); noise = np.random.uniform(1.0, 4.0)
    gas_base = np.random.uniform(270, 330); gas_amp = np.random.uniform(5, 30)
    t = np.arange(0, np.random.randint(800, 1500), dt)
    temp = rise*(1-np.exp(-t/tau)) + ambient + np.random.randn(len(t))*noise
    gas = gas_base + gas_amp*np.sin(t/np.random.uniform(40,90)) + np.random.randn(len(t))*8
    gas += np.linspace(np.random.uniform(-20,20), np.random.uniform(-20,20), len(t))
    presence = np.random.choice([0,1], size=len(t), p=[0.15,0.85])
    return t,temp,gas,presence

def gen_milk_boilover():
    ambient  = 25 + np.random.uniform(-3, 3); tau = np.random.uniform(30, 55)
    rise = np.random.uniform(65, 85); noise = np.random.uniform(1.0, 4.0)
    gas_base = np.random.uniform(300, 320); gas_amp = np.random.uniform(5, 15)
    t = np.arange(0, np.random.randint(400, 700), dt)
    temp = rise*(1-np.exp(-t/tau)) + ambient + np.random.randn(len(t))*noise
    gas  = gas_base + gas_amp*np.sin(t/np.random.uniform(20, 40))
    return t, temp, gas, np.ones(len(t))

def gen_gas_leak():
    ambient = np.random.uniform(40, 50); gas_start = np.random.uniform(50, 200)
    leak_rate = np.random.uniform(0.8, 2.5); total_t = np.random.randint(200, 500)
    t = np.arange(0, total_t, dt)
    temp = ambient + 0.01*t + 3*np.sin(t/50) + np.random.randn(len(t))*1.5
    gas = np.maximum(0, gas_start + leak_rate*t + np.random.randn(len(t))*8)
    presence = np.random.choice([0,1], size=len(t), p=[0.15,0.85])
    return t, temp, gas, presence

def gen_timeout():
    ambient = np.random.uniform(24,28); tau = np.random.uniform(250,400)
    rise = np.random.uniform(40,60); noise = np.random.uniform(1.0,4.0)
    gas_base = np.random.uniform(300,320); gas_amp = np.random.uniform(8,20)
    leave_t = np.random.randint(400,800); total_t = np.random.randint(1200,2200)
    t = np.arange(0, total_t, dt)
    temp = rise*(1-np.exp(-t/tau)) + ambient + np.random.randn(len(t))*noise
    gas = np.maximum(200, gas_base + gas_amp*np.sin(t/np.random.uniform(50,70)) + np.random.randn(len(t))*10)
    presence = np.where(t < leave_t, 1, 0)
    for _ in range(20):
        idx = np.random.randint(0, len(t)); presence[idx] = 1 - presence[idx]
    return t, temp, gas, presence

def gen_flame_out():
    ambient = np.random.uniform(25,30); rise = np.random.uniform(50,70)
    rise_tau = np.random.uniform(120,180); drop_tau = np.random.uniform(70,130)
    noise = np.random.uniform(1.0,4.0); gas_base = np.random.uniform(290,310)
    gas_rate = np.random.uniform(1.0,2.0); switch_t = np.random.randint(250,350)
    total_t = np.random.randint(500,700); t = np.arange(0, total_t, dt)
    temp = np.where(t < switch_t, ambient + rise*(1-np.exp(-t/rise_tau)),
                    (ambient+rise)*np.exp(-(t-switch_t)/drop_tau) + ambient - 3)
    temp += np.random.randn(len(t))*noise; temp = np.maximum(ambient, temp)
    gas = np.where(t < switch_t, gas_base + np.random.randn(len(t))*5,
                   gas_base + gas_rate*(t-switch_t) + np.random.randn(len(t))*8)
    gas = np.maximum(0, gas); presence = np.ones(len(t))
    return t, temp, gas, presence

GENERATORS = [(gen_normal_cooking,0),(gen_milk_boilover,1),(gen_gas_leak,2),(gen_timeout,3),(gen_flame_out,4)]

def extract_features(t, temp, gas, presence, W):
    X = []
    for i in range(W, len(t)):
        wt = temp[i-W:i]; wg = gas[i-W:i]; wp = presence[i-W:i]
        X.append([np.mean(wt), np.mean(wg), np.polyfit(np.arange(W), wt, 1)[0],
                  np.polyfit(np.arange(W), wg, 1)[0], np.max(wt), np.mean(wp),
                  np.std(wt), np.std(wg), min(t[i]/1200.0, 1.0)])
    return np.array(X)

def perturb(temp, gas, presence, temp_noise_std, gas_noise_std, drift_frac, dropout_frac, rng):
    temp_p = temp + rng.normal(0, temp_noise_std, len(temp))
    gas_p  = gas  + rng.normal(0, gas_noise_std, len(gas))
    if drift_frac > 0:
        temp_p = temp_p + drift_frac * np.mean(np.abs(temp)) * np.linspace(0, 1, len(temp))
        gas_p  = gas_p  + drift_frac * np.mean(np.abs(gas))  * np.linspace(0, 1, len(gas))
    if dropout_frac > 0:
        drop_mask = rng.random(len(temp_p)) < dropout_frac
        for arr in (temp_p, gas_p):
            last = arr[0]
            for i in range(len(arr)):
                if drop_mask[i]:
                    arr[i] = last
                else:
                    last = arr[i]
    return temp_p, gas_p, presence

if not os.path.exists(MODEL):
    raise SystemExit("kitchen_clf.pkl not found — run train.py first.")
clf = joblib.load(MODEL)
print(f"Loaded trained model: {MODEL}")

LEVELS = {
    'Baseline (0%)':   dict(temp_noise=0.0, gas_noise=0.0,  drift=0.0,  dropout=0.0),
    'Mild (~5%)':      dict(temp_noise=1.0, gas_noise=5.0,  drift=0.01, dropout=0.01),
    'Moderate (~10%)': dict(temp_noise=3.0, gas_noise=15.0, drift=0.03, dropout=0.05),
    'Severe (~20%)':   dict(temp_noise=6.0, gas_noise=30.0, drift=0.07, dropout=0.10),
}
N_RUNS_PER_CLASS = 10
N_REPEATS = 10   # independent repeats per level, each with fresh random trajectories
                 # — a single draw of 50 runs/level is too noisy to trust as a point
                 # estimate (verified: two unseeded runs gave 95.76/92.70/77.32/62.36%
                 # vs 94.60/93.04/80.25/64.08% for the *same* nominal config), so we
                 # report mean ± std over independent repeats instead of one sample.
SEEDS = [7, 17, 27, 37, 47, 57, 67, 77, 87, 97]
assert len(SEEDS) == N_REPEATS

print("="*60)
print("  Robustness Sweep — sensor noise / drift / missing readings")
print(f"  ({N_REPEATS} independent repeats per level, {N_RUNS_PER_CLASS} runs/class/repeat)")
print("="*60)

per_repeat_rows = []
for level_name, params in LEVELS.items():
    accs, f1s, fars = [], [], []
    for rep, seed in enumerate(SEEDS):
        np.random.seed(seed)          # base-signal generators use the global state
        rng = np.random.default_rng(seed + 100000)   # perturbation noise, independent stream
        X_eval, y_eval = [], []
        for gen_fn, label in GENERATORS:
            for _ in range(N_RUNS_PER_CLASS):
                t, temp, gas, presence = gen_fn()
                temp_p, gas_p, pres_p = perturb(temp, gas, presence, params['temp_noise'],
                                                 params['gas_noise'], params['drift'],
                                                 params['dropout'], rng)
                Xr = extract_features(t, temp_p, gas_p, pres_p, W)
                X_eval.append(Xr); y_eval.append(np.full(len(Xr), label))
        X_eval = np.vstack(X_eval); y_eval = np.concatenate(y_eval)
        pred = clf.predict(X_eval)
        acc = accuracy_score(y_eval, pred) * 100
        f1 = f1_score(y_eval, pred, average='macro', zero_division=0) * 100
        normal_mask = y_eval == 0
        far = (pred[normal_mask] != 0).mean() * 100 if normal_mask.any() else np.nan
        accs.append(acc); f1s.append(f1); fars.append(far)
        per_repeat_rows.append(dict(Level=level_name, Repeat=rep, Seed=seed,
                                     Accuracy=round(acc,2), Macro_F1=round(f1,2),
                                     False_Alarm_Rate_pct=round(far,2)))
    accs, f1s, fars = np.array(accs), np.array(f1s), np.array(fars)
    print(f"  {level_name:<18} accuracy={accs.mean():.2f}%±{accs.std():.2f}  "
          f"macro-F1={f1s.mean():.2f}%±{f1s.std():.2f}  "
          f"false-alarm={fars.mean():.2f}%±{fars.std():.2f}  "
          f"[acc range {accs.min():.2f}-{accs.max():.2f}%]")
    LEVELS[level_name]['_acc_mean']=accs.mean(); LEVELS[level_name]['_acc_std']=accs.std()
    LEVELS[level_name]['_f1_mean']=f1s.mean(); LEVELS[level_name]['_f1_std']=f1s.std()
    LEVELS[level_name]['_far_mean']=fars.mean(); LEVELS[level_name]['_far_std']=fars.std()

pd.DataFrame(per_repeat_rows).to_csv(f'{OUT_DIR}/robustness_sweep_per_repeat.csv', index=False)
print(f"✅ Saved: outputs/robustness_sweep_per_repeat.csv (raw per-repeat data)")

rows = [dict(Level=name, Accuracy=round(p['_acc_mean'],2), Accuracy_std=round(p['_acc_std'],2),
             Macro_F1=round(p['_f1_mean'],2), Macro_F1_std=round(p['_f1_std'],2),
             False_Alarm_Rate_pct=round(p['_far_mean'],2), False_Alarm_Rate_std=round(p['_far_std'],2))
        for name, p in LEVELS.items()]
df = pd.DataFrame(rows)
df.to_csv(f'{OUT_DIR}/robustness_sweep.csv', index=False)
print(f"\n✅ Saved: outputs/robustness_sweep.csv")

fig, ax = plt.subplots(figsize=(8,5))
x = np.arange(len(df))
ax.errorbar(x, df['Accuracy'], yerr=df['Accuracy_std'], marker='o', label='Accuracy', capsize=4)
ax.errorbar(x, df['Macro_F1'], yerr=df['Macro_F1_std'], marker='s', label='Macro-F1', capsize=4)
ax.errorbar(x, df['False_Alarm_Rate_pct'], yerr=df['False_Alarm_Rate_std'], marker='^',
            label='False-alarm rate', color='red', capsize=4)
ax.set_xticks(x); ax.set_xticklabels(df['Level'], rotation=15)
ax.set_ylabel('%'); ax.set_title(f'Figure — Robustness to Sensor Noise/Drift/Dropout\n(mean ± std over {N_REPEATS} independent repeats)', fontweight='bold')
ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f'{OUT_DIR}/robustness_sweep.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"✅ Saved: outputs/robustness_sweep.png")
