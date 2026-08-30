# ============================================================
# train.py — Smart Kitchen Safety System
# Runs Part 1 (simulation) + Part 2 (ML) + Part 3 (prediction)
# Run once to generate all figures + kitchen_clf.pkl
# ============================================================

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import pandas as pd
import joblib
import os
import warnings
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import (train_test_split, cross_val_score,
                                      GroupShuffleSplit, GroupKFold,
                                      StratifiedGroupKFold)
from sklearn.metrics import (confusion_matrix, ConfusionMatrixDisplay,
                              classification_report, roc_auc_score)
from sklearn.preprocessing import label_binarize

warnings.filterwarnings('ignore')
np.random.seed(42)

# ── PATHS ─────────────────────────────────────────────────────
BASE     = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = f'{BASE}/data'
OUT_DIR  = f'{BASE}/outputs'
MODEL    = f'{BASE}/wokwi_sim/kitchen_clf.pkl'

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(OUT_DIR,  exist_ok=True)

dt = 1
W  = 30

CLASS_NAMES = ["Normal Cooking", "Milk Boilover",
               "Gas Leak", "Timeout Risk", "Flame-out"]

FEATURE_COLS = ['mean_temp',
 'mean_gas',
 'dT_dt',
 'dG_dt',
 'max_temp',
 'presence',
 'temp_std',
 'gas_std',
 'time_norm']

# ════════════════════════════════════════════════════════════════
# PART 1 — LAYER 1 SIMULATION
# ════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  PART 1 — Layer 1 Rule Engine Simulation")
print("="*60)

# ── Scenario data ─────────────────────────────────────────────
t1 = np.arange(0, 1200, dt)
temp1 = 82 * (1 - np.exp(-t1 / 400)) + 25
gas1  = 300 + 20 * np.sin(t1 / 60)
presence1 = np.ones(len(t1))

t2 = np.arange(0, 600, dt)
temp2 = 30 + 75 * (1 - np.exp(-t2 / 40))
gas2  = 310 + 10 * np.sin(t2 / 30)
presence2 = np.ones(len(t2))

t3 = np.arange(0, 900, dt)
temp3 = 30 + 2 * np.random.randn(len(t3))
gas3  = 200 + 0.3 * t3
presence3 = np.zeros(len(t3))

t4 = np.arange(0, 4000, dt)
temp4 = 50 * (1 - np.exp(-t4 / 300)) + 25
gas4  = 310 + 15 * np.sin(t4 / 60)
presence4 = np.where(t4 < 600, 1, 0)

t5 = np.arange(0, 600, dt)

temp5 = np.where(
    t5 < 160,
    30 + 40 * (1 - np.exp(-t5 / 120)),
    70 * np.exp(-(t5 - 160) / 40) + 20
)
temp5 += np.random.normal(0, 0.8, len(t5))

gas5 = np.where(
    t5 < 220,
    300 + np.random.normal(0, 3, len(t5)),
    300 + 2.2 * (t5 - 220) + np.random.normal(0, 5, len(t5))
)

presence5 = np.ones(len(t5))

print("✅ All 5 scenarios generated!")

# ── Rule engine ───────────────────────────────────────────────
TEMP_BOILOVER  = 88
TEMP_RISE_RATE = 0.25
GAS_LEAK_THRESH= 400
TIMEOUT_LIMIT  = 2700
TEMP_DROP_RATE = -0.5
RULE_WINDOW    = 5

def run_rule_engine(t, temp, gas, presence, scenario_name):
    events = []
    state  = np.zeros(len(t))
    no_presence_timer = 0
    triggered = False

    for i in range(1, len(t)):
        if triggered:
            state[i] = 1
            continue
        w_start = max(0, i - RULE_WINDOW)
        dT_avg  = (temp[i] - temp[w_start]) / ((i - w_start) * dt)
        dG      = (gas[i]  - gas[i-1]) / dt

        if dT_avg < TEMP_DROP_RATE and dG > 0.5 and gas[i] > 300:
            events.append((t[i], "FLAME-OUT — Emergency Shutoff"))
            state[i] = 1
            triggered = True
            continue
        if temp[i] >= TEMP_BOILOVER and dT_avg >= TEMP_RISE_RATE and gas[i] > 200:
            events.append((t[i], "OVERFLOW RISK — Shutoff"))
            state[i] = 1
            triggered = True
            continue
        if gas[i] >= GAS_LEAK_THRESH and temp[i] < 40:
            events.append((t[i], "GAS LEAK (no flame) — Shutoff"))
            state[i] = 1
            triggered = True
            continue
        if presence[i] == 0 and gas[i] > 200:
            no_presence_timer += dt
        else:
            no_presence_timer = 0

        if no_presence_timer >= TIMEOUT_LIMIT:
            events.append((t[i], "TIMEOUT 45min — Shutoff"))
            state[i] = 1
            triggered = True
            continue   

    if not events:
        events.append((t[-1], "NO TRIGGER — System Safe ✓"))

    print(f"  {scenario_name:<22} → {events[0][1]} at t={events[0][0]:.0f}s")
    return state, events

print("\nRunning rule engine...")
print("─" * 60)
state1, ev1 = run_rule_engine(t1, temp1, gas1, presence1, "Normal Cooking")
state2, ev2 = run_rule_engine(t2, temp2, gas2, presence2, "Milk Boilover")
state3, ev3 = run_rule_engine(t3, temp3, gas3, presence3, "Gas Leak")
state4, ev4 = run_rule_engine(t4, temp4, gas4, presence4, "Timeout")
state5, ev5 = run_rule_engine(t5, temp5, gas5, presence5, "Flame-out")
print("─" * 60)

# ── Figure 1: Simulation dashboard ───────────────────────────
fig, axes = plt.subplots(5, 1, figsize=(14, 22))
fig.suptitle("Smart Kitchen Safety System — Simulation Results",
             fontsize=16, fontweight='bold', y=0.98)

scenarios_plot = [
    (t1,temp1,gas1,state1,ev1,"Scenario 1: Normal Cooking"),
    (t2,temp2,gas2,state2,ev2,"Scenario 2: Milk Boilover"),
    (t3,temp3,gas3,state3,ev3,"Scenario 3: Gas Leak / No Flame"),
    (t4,temp4,gas4,state4,ev4,"Scenario 4: Timeout (Person Leaves)"),
    (t5,temp5,gas5,state5,ev5,"Scenario 5: Flame-out with Gas Flowing"),
]

for ax, (t,temp,gas,state,events,title) in zip(axes, scenarios_plot):
    ax2 = ax.twinx()
    ax.plot(t, temp,        'r-',  linewidth=1.5, label='Temperature (°C)')
    ax2.plot(t, gas,        'b--', linewidth=1.5, label='Gas (ppm)', alpha=0.8)
    ax.plot(t, state * 100, 'g-',  linewidth=2.5, label='System State (×100)')
    for (trigger_t, label) in events:
        if "Safe" not in label:
            ax.axvline(x=trigger_t, color='orange', linestyle='--', linewidth=2)
            ax.text(trigger_t + max(t)*0.01, 15, label,
                    fontsize=7, color='darkorange', rotation=90, va='bottom')
    ax.set_title(title, fontweight='bold', fontsize=10)
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Temperature (°C) / State", color='red')
    ax2.set_ylabel("Gas Concentration (ppm)", color='blue')
    ax.set_ylim(0, 120)
    ax2.set_ylim(0, max(gas) * 1.3)
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1+lines2, labels1+labels2, loc='upper left', fontsize=8)
    ax.grid(True, alpha=0.3)

plt.tight_layout()
out = f'{OUT_DIR}/kitchen_safety_simulation.png'
plt.savefig(out, dpi=150, bbox_inches='tight')
plt.close()
print(f"✅ Saved: {out}")

# ════════════════════════════════════════════════════════════════
# PART 2 — LAYER 2 ML CLASSIFIER
# ════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  PART 2 — Layer 2 ML Classifier")
print("="*60)

# ── Generators ────────────────────────────────────────────────
def gen_normal_cooking():

    ambient = np.random.uniform(20, 30)

    tau = np.random.uniform(250, 550)

    rise = np.random.uniform(45, 70)

    noise = np.random.uniform(1.0, 4.0)

    gas_base = np.random.uniform(270, 330)

    gas_amp = np.random.uniform(5, 30)

    t = np.arange(0, np.random.randint(800, 1500), dt)

    temp = rise*(1-np.exp(-t/tau)) + ambient

    temp += np.random.randn(len(t))*noise

    gas = gas_base + gas_amp*np.sin(t/np.random.uniform(40,90))

    gas += np.random.randn(len(t))*8
    gas += np.linspace(
    np.random.uniform(-20,20),
    np.random.uniform(-20,20),
    len(t)
    )

    presence = np.random.choice(
        [0,1],
        size=len(t),
        p=[0.15,0.85]
    )

    return t,temp,gas,presence

def gen_milk_boilover():
    ambient  = 25 + np.random.uniform(-3, 3)
    tau      = np.random.uniform(30, 55)
    rise     = np.random.uniform(65, 85)
    noise    = np.random.uniform(1.0, 4.0)
    gas_base = np.random.uniform(300, 320)
    gas_amp  = np.random.uniform(5, 15)
    t = np.arange(0, np.random.randint(400, 700), dt)
    temp = rise*(1-np.exp(-t/tau)) + ambient + np.random.randn(len(t))*noise
    gas  = gas_base + gas_amp*np.sin(t/np.random.uniform(20, 40))
    return t, temp, gas, np.ones(len(t))

def gen_gas_leak():
    # Match real log: temperature around 40-50°C, not ambient
    ambient = np.random.uniform(40, 50)
    gas_start = np.random.uniform(50, 200)
    leak_rate = np.random.uniform(0.8, 2.5)
    total_t = np.random.randint(200, 500)
    t = np.arange(0, total_t, dt)

    # Temperature: slightly above ambient with small drift and noise
    temp = ambient + 0.01 * t + 3 * np.sin(t / 50) + np.random.randn(len(t)) * 1.5

    # Gas: linear rise with moderate noise
    gas = gas_start + leak_rate * t + np.random.randn(len(t)) * 8
    gas = np.maximum(0, gas)

    # Presence: usually YES (like real log)
    presence = np.random.choice([0, 1], size=len(t), p=[0.15, 0.85])

    return t, temp, gas, presence

def gen_timeout():
    ambient = np.random.uniform(24, 28)
    tau = np.random.uniform(250, 400)
    rise = np.random.uniform(40, 60)
    noise = np.random.uniform(1.0, 4.0)
    gas_base = np.random.uniform(300, 320)
    gas_amp = np.random.uniform(8, 20)
    
    # Person leaves AFTER temperature has risen
    leave_t = np.random.randint(400, 800)
    total_t = np.random.randint(1200, 2200)
    t = np.arange(0, total_t, dt)
    
    # Temperature rises and then stabilises
    temp = rise * (1 - np.exp(-t / tau)) + ambient
    temp += np.random.randn(len(t)) * noise
    
    # Gas is always > 200 ppm (stove is on) and add noise to make it realistic
    gas = gas_base + gas_amp * np.sin(t / np.random.uniform(50, 70))
    gas += np.random.randn(len(t)) * 10   # added noise
    gas = np.maximum(200, gas)            # ensure gas is always above 200 when cooking
    
    # Presence: YES while cooking, then NO after leave_t
    presence = np.where(t < leave_t, 1, 0)
    
    # Add some brief re-detections (sensor noise)
    for _ in range(20):
        idx = np.random.randint(0, len(t))
        presence[idx] = 1 - presence[idx]
    
    return t, temp, gas, presence

def gen_flame_out():
    ambient = np.random.uniform(25, 30)
    rise     = np.random.uniform(50, 70)
    rise_tau = np.random.uniform(120, 180)
    drop_tau = np.random.uniform(70, 130)
    noise    = np.random.uniform(1.0, 4.0)
    gas_base = np.random.uniform(290, 310)
    gas_rate = np.random.uniform(1.0, 2.0)
    switch_t = np.random.randint(250, 350)
    total_t  = np.random.randint(500, 700)
    t = np.arange(0, total_t, dt)
    
    # Temperature: rises then drops
    temp = np.where(t < switch_t,
                    ambient + rise * (1 - np.exp(-t / rise_tau)),
                    (ambient + rise) * np.exp(-(t - switch_t) / drop_tau) + ambient - 3)
    temp += np.random.randn(len(t)) * noise
    temp = np.maximum(ambient, temp)   # never below ambient
    
    # Gas: steady during heating, then rises after flame out
    gas = np.where(t < switch_t,
                   gas_base + np.random.randn(len(t)) * 5,
                   gas_base + gas_rate * (t - switch_t) + np.random.randn(len(t)) * 8)
    gas = np.maximum(0, gas)
    
    presence = np.ones(len(t))
    return t, temp, gas, presence

GENERATORS = [
    (gen_normal_cooking, 0, "Normal Cooking"),
    (gen_milk_boilover,  1, "Milk Boilover"),
    (gen_gas_leak,       2, "Gas Leak"),
    (gen_timeout,        3, "Timeout Risk"),
    (gen_flame_out,      4, "Flame-out"),
]

# ── Feature extraction ────────────────────────────────────────
def extract_features(t, temp, gas, presence, W):
    X = []
    for i in range(W, len(t)):
        wt = temp[i-W:i]; wg = gas[i-W:i]; wp = presence[i-W:i]
        X.append([
        np.mean(wt),np.mean(wg),np.polyfit(np.arange(W), wt, 1)[0],np.polyfit(np.arange(W), wg, 1)[0],np.max(wt),np.mean(wp),np.std(wt),np.std(wg),min(t[i]/1200.0, 1.0)])  # <-- FIX: use fixed 1200s instead of t[-1]
    return np.array(X)

# ── Build dataset with per‑class runs ─────────────────────────
# Thin classes (Normal/Boilover/Timeout/Flame-out) boosted from 6→30 runs.
# Root cause this fixes: with only 6 synthetic + a handful of Wokwi runs,
# a single random GroupShuffleSplit(20%) draw could allocate as few as
# 2 test-set trajectories to a class (confirmed: Normal Cooking got only
# 2 in the original split) -- bootstrap-resampling 2 groups is inherently
# unstable, which is why the macro-F1 95% CI was 69.68-96.10%. More runs
# per class gives StratifiedGroupKFold (below) enough groups per class to
# guarantee proportional representation in every fold.
RUNS_PER_CLASS = {
    0: 30,  # Normal Cooking (was 6)
    1: 30,  # Milk Boilover (was 6)
    2: 20,  # Gas Leak (already boosted, unchanged)
    3: 30,  # Timeout Risk (was 6)
    4: 30,  # Flame-out (was 6)
}

X_all, y_all, src_all = [], [], []
print("Generating synthetic dataset...")

for (gen_fn, label, name) in GENERATORS:
    total = 0
    runs = RUNS_PER_CLASS[label]
    for run_i in range(runs):
        t, temp, gas, presence = gen_fn()
        Xsc = extract_features(t, temp, gas, presence, W)
        run_id = f"synthetic_{name.replace(' ','')}_{run_i:03d}"
        X_all.append(Xsc)
        y_all.append(np.full(len(Xsc), label))
        src_all.append(np.full(len(Xsc), run_id, dtype=object))
        total += len(Xsc)
    print(f"  {name:<20} → {runs} runs, {total} samples")

X = np.vstack(X_all)
y = np.concatenate(y_all)
src = np.concatenate(src_all)
print(f"\n✅ Synthetic dataset: {X.shape[0]} samples × {X.shape[1]} features")

# ── Save synthetic.csv ────────────────────────────────────────
# NOTE: 'source' now holds a unique per-run id (not the constant string
# 'synthetic') so that train/test splitting can be done at the trajectory
# level and avoid leaking adjacent sliding-window samples across the split.
syn_df = pd.DataFrame(X, columns=FEATURE_COLS)
syn_df['label']      = y
syn_df['class_name'] = syn_df['label'].map({i:n for i,n in enumerate(CLASS_NAMES)})
syn_df['source']     = src
syn_df.to_csv(f'{DATA_DIR}/synthetic.csv', index=False)
print(f"✅ Saved: data/synthetic.csv")

# ── Check for Wokwi data and merge ───────────────────────────
wokwi_csv = f'{BASE}/wokwi_sim/wokwi_logs.csv'
if os.path.exists(wokwi_csv):
    wok_df   = pd.read_csv(wokwi_csv)          # 'source' = originating log file = its group id
    combined = pd.concat([syn_df, wok_df], ignore_index=True)
    combined.to_csv(f'{DATA_DIR}/combined_dataset.csv', index=False)
    X_train_data = combined[FEATURE_COLS].values
    y_train_data = combined['label'].values
    groups_data  = combined['source'].values    # one group per independent trajectory
    print(f"✅ Merged with Wokwi data → {len(combined)} total samples across "
          f"{combined['source'].nunique()} independent runs")
else:
    X_train_data = X
    y_train_data = y
    groups_data  = src
    print("ℹ  No wokwi_logs.csv found — training on synthetic only")

# ── Train — STRATIFIED grouped split: no trajectory's sliding-window
# samples leak across train/test (Reviewer #2's leakage concern), AND
# each class gets proportional representation in the test set (fixes
# the "Normal Cooking got only 2 test runs" small-group instability
# that was driving the 69.68-96.10% bootstrap CI width).
sgkf_split = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
train_idx, test_idx = next(sgkf_split.split(X_train_data, y_train_data, groups_data))
X_tr, X_te = X_train_data[train_idx], X_train_data[test_idx]
y_tr, y_te = y_train_data[train_idx], y_train_data[test_idx]
groups_te  = groups_data[test_idx]
print(f"  Stratified grouped split: {len(train_idx)} train rows / {len(test_idx)} test rows "
      f"({len(set(groups_data[train_idx]))} train runs / {len(set(groups_te))} test runs)")
# Report per-class test-run counts so any remaining thin class is visible,
# not silently hidden the way the old GroupShuffleSplit's imbalance was.
test_class_counts = pd.Series(y_train_data[test_idx]).map(
    {i: n for i, n in enumerate(CLASS_NAMES)}).value_counts()
test_run_counts = (pd.DataFrame({'source': groups_data[test_idx], 'label': y_train_data[test_idx]})
                    .assign(class_name=lambda d: d['label'].map({i: n for i, n in enumerate(CLASS_NAMES)}))
                    .groupby('class_name')['source'].nunique())
print(f"  Test-set independent runs per class:\n{test_run_counts.to_string()}")

clf = RandomForestClassifier(
    n_estimators=100,
    max_depth=6,
    min_samples_leaf=10,
    class_weight='balanced',
    random_state=42
)
clf.fit(X_tr, y_tr)

train_acc = clf.score(X_tr, y_tr) * 100
test_acc  = clf.score(X_te, y_te) * 100

# Stratified grouped 5-fold CV -- no run's windows split across folds,
# AND each class kept proportionally represented in every fold.
sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = []
for tr_i, te_i in sgkf.split(X_train_data, y_train_data, groups_data):
    m = RandomForestClassifier(n_estimators=100, max_depth=6, min_samples_leaf=10,
                                class_weight='balanced', random_state=42)
    m.fit(X_train_data[tr_i], y_train_data[tr_i])
    cv_scores.append(m.score(X_train_data[te_i], y_train_data[te_i]))
cv = np.array(cv_scores) * 100

print(f"\n{'─'*45}")
print(f"  Training accuracy   : {train_acc:.2f}%")
print(f"  Test accuracy       : {test_acc:.2f}%")
print(f"  CV accuracy (5-fold): {cv.mean():.2f}% ± {cv.std():.2f}%")
print(f"{'─'*45}")

# ── Confusion matrix ──────────────────────────────────────────
y_pred = clf.predict(X_te)
cm = confusion_matrix(y_te, y_pred)
fig, ax = plt.subplots(figsize=(8, 6))
ConfusionMatrixDisplay(cm, display_labels=CLASS_NAMES).plot(
    ax=ax, colorbar=True, cmap='Blues')
ax.set_title("Figure 2 — Confusion Matrix", fontweight='bold', fontsize=12)
plt.xticks(rotation=30, ha='right')
plt.tight_layout()
plt.savefig(f'{OUT_DIR}/confusion_matrix.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"✅ Saved: outputs/confusion_matrix.png")

# ── Per-class precision/recall/F1 + ROC-AUC (Reviewer #2, item 5) ────
report_txt = classification_report(y_te, y_pred, labels=list(range(5)),
                                    target_names=CLASS_NAMES, zero_division=0)
print("\nPer-class classification report (RF, grouped test split):")
print(report_txt)
with open(f'{OUT_DIR}/classification_report.txt', 'w') as f:
    f.write(report_txt)

y_proba = clf.predict_proba(X_te)
y_te_bin = label_binarize(y_te, classes=list(range(5)))
try:
    macro_auc = roc_auc_score(y_te_bin, y_proba, average='macro', multi_class='ovr')
    per_class_auc = roc_auc_score(y_te_bin, y_proba, average=None, multi_class='ovr')
    print(f"Macro AUC (one-vs-rest): {macro_auc:.4f}")
    for cname, a in zip(CLASS_NAMES, per_class_auc):
        print(f"  {cname:<16}: AUC = {a:.4f}")
except ValueError as e:
    macro_auc = np.nan
    print(f"ROC-AUC could not be computed: {e}")

# ── Bootstrap 95% CI at the RUN level (not per-window) ────────────
# Resampling individual sliding-window rows would treat correlated
# windows from the same run as independent, understating uncertainty.
from sklearn.metrics import accuracy_score, f1_score as f1_metric
rng_boot = np.random.default_rng(42)
unique_test_groups = np.unique(groups_te)
group_to_rows = {g: np.where(groups_te == g)[0] for g in unique_test_groups}
B = 1000
boot_acc, boot_f1 = [], []
for _ in range(B):
    sampled_groups = rng_boot.choice(unique_test_groups, size=len(unique_test_groups), replace=True)
    idxs = np.concatenate([group_to_rows[g] for g in sampled_groups])
    boot_acc.append(accuracy_score(y_te[idxs], y_pred[idxs]) * 100)
    boot_f1.append(f1_metric(y_te[idxs], y_pred[idxs], average='macro', zero_division=0) * 100)
boot_acc, boot_f1 = np.array(boot_acc), np.array(boot_f1)
acc_ci = np.percentile(boot_acc, [2.5, 97.5])
f1_ci  = np.percentile(boot_f1,  [2.5, 97.5])
print(f"\nBootstrap (run-level, B={B}) 95% CI:")
print(f"  Accuracy  = {test_acc:.2f}% (95% CI: {acc_ci[0]:.2f}-{acc_ci[1]:.2f}%)")
print(f"  Macro-F1  = {boot_f1.mean():.2f}% (95% CI: {f1_ci[0]:.2f}-{f1_ci[1]:.2f}%)")

with open(f'{OUT_DIR}/rf_stats_summary.txt', 'w') as f:
    f.write(f"Training accuracy: {train_acc:.2f}%\n")
    f.write(f"Test accuracy (grouped split): {test_acc:.2f}%\n")
    f.write(f"Grouped 5-fold CV accuracy: {cv.mean():.2f}% +/- {cv.std():.2f}%\n")
    f.write(f"Macro AUC (OvR): {macro_auc:.4f}\n")
    f.write(f"Bootstrap 95% CI accuracy: {acc_ci[0]:.2f}-{acc_ci[1]:.2f}%\n")
    f.write(f"Bootstrap 95% CI macro-F1: {f1_ci[0]:.2f}-{f1_ci[1]:.2f}%\n")
print(f"✅ Saved: outputs/classification_report.txt, outputs/rf_stats_summary.txt")

# ── Feature importance ────────────────────────────────────────
FEATURE_NAMES = ["Mean Temp","Mean Gas","dT/dt","dG/dt",
                 "Max Temp","Presence","Temp Std","Gas Std","Time (norm)"]
importances = clf.feature_importances_
order = np.argsort(importances)[::-1]
fig, ax = plt.subplots(figsize=(9, 5))
colors = ['#d62728' if i==order[0] else '#1f77b4' for i in range(9)]
bars = ax.bar([FEATURE_NAMES[i] for i in order], importances[order]*100,
              color=[colors[r] for r,_ in enumerate(order)])
ax.set_ylabel("Feature Importance (%)")
ax.set_title("Figure 3 — Feature Importance", fontweight='bold', fontsize=12)
ax.set_ylim(0, max(importances)*110)
for bar, imp in zip(bars, importances[order]):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.5,
            f"{imp*100:.1f}%", ha='center', va='bottom', fontsize=9)
plt.xticks(rotation=25, ha='right')
plt.tight_layout()
plt.savefig(f'{OUT_DIR}/feature_importance.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"✅ Saved: outputs/feature_importance.png")

# ── Save model ────────────────────────────────────────────────
joblib.dump(clf, MODEL)
print(f"✅ Saved: wokwi_sim/kitchen_clf.pkl")

# ════════════════════════════════════════════════════════════════
# PART 2b — ALTERNATIVE CLASSIFIER COMPARISON (Reviewer #2, item 3)
# Same dataset, same grouped split, same evaluation protocol as the RF above.
# ════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  PART 2b — RF vs SVM vs XGBoost vs MLP")
print("="*60)

from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print("  ⚠ xgboost not installed — skipping XGBoost (pip install xgboost)")
try:
    from lightgbm import LGBMClassifier
    HAS_LGBM = True
except ImportError:
    HAS_LGBM = False
    print("  ⚠ lightgbm not installed — skipping LightGBM (pip install lightgbm)")

scaler = StandardScaler()
X_tr_s = scaler.fit_transform(X_tr)
X_te_s = scaler.transform(X_te)

alt_models = {
    'Random Forest': (clf, X_tr, X_te),   # reuse the already-trained model above
    'SVM (RBF)': (SVC(kernel='rbf', C=10, gamma='scale', probability=True,
                       class_weight='balanced', random_state=42), X_tr_s, X_te_s),
    'MLP': (MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500,
                           early_stopping=True, random_state=42), X_tr_s, X_te_s),
}
if HAS_XGB:
    alt_models['XGBoost'] = (XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1,
                                            objective='multi:softprob', num_class=5,
                                            eval_metric='mlogloss', random_state=42, verbosity=0),
                              X_tr, X_te)
if HAS_LGBM:
    alt_models['LightGBM'] = (LGBMClassifier(n_estimators=200, max_depth=6, learning_rate=0.1,
                                              class_weight='balanced', random_state=42, verbosity=-1),
                               X_tr, X_te)

comparison_rows = []
for name, (model, Xtr_m, Xte_m) in alt_models.items():
    if name != 'Random Forest':
        model.fit(Xtr_m, y_tr)
    pred = model.predict(Xte_m)
    proba = model.predict_proba(Xte_m)
    acc = accuracy_score(y_te, pred) * 100
    from sklearn.metrics import precision_recall_fscore_support
    prec, rec, f1m, _ = precision_recall_fscore_support(y_te, pred, average='macro', zero_division=0)
    wf1 = f1_metric(y_te, pred, average='weighted', zero_division=0) * 100
    try:
        auc = roc_auc_score(y_te_bin, proba, average='macro', multi_class='ovr')
    except ValueError:
        auc = np.nan
    comparison_rows.append(dict(Model=name, Accuracy=round(acc,2), Precision=round(prec*100,2),
                                 Recall=round(rec*100,2), Macro_F1=round(f1m*100,2),
                                 Weighted_F1=round(wf1,2), AUC=round(auc,4) if not np.isnan(auc) else 'n/a'))
    print(f"  {name:<15} Acc={acc:.2f}%  Macro-F1={f1m*100:.2f}%  Weighted-F1={wf1:.2f}%  AUC={auc:.4f}")

comparison_df = pd.DataFrame(comparison_rows)
comparison_df.to_csv(f'{OUT_DIR}/model_comparison.csv', index=False)
print(f"✅ Saved: outputs/model_comparison.csv")

# ════════════════════════════════════════════════════════════════
# PART 3 — LAYER 3 PREDICTION ENGINE
# ════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  PART 3 — Layer 3 Prediction Engine")
print("="*60)

t = np.arange(0, 3000, dt)
temp     = np.zeros(len(t))
gas      = np.zeros(len(t))
presence = np.zeros(len(t))

# Anchor values at phase boundaries so the curve is continuous —
# previously Phase 3 hardcoded a start value (95) that didn't match
# where Phase 2 actually ended, causing a ~19°C jump at t=900s.
temp_at_500 = 82*(1-np.exp(-500/400)) + 25
temp_at_900 = temp_at_500 + (105 - temp_at_500) * (1 - np.exp(-400/120))
gas_at_900  = 310 + 10*np.sin(900/60)

for i, ti in enumerate(t):
    if ti < 500:
        temp[i]     = 82*(1-np.exp(-ti/400)) + 25 + np.random.randn()*0.3
        gas[i]      = 300 + 15*np.sin(ti/60)
        presence[i] = 1
    elif ti < 900:
        elapsed     = ti - 500
        temp[i]     = temp_at_500 + (105-temp_at_500)*(1-np.exp(-elapsed/120)) + np.random.randn()*0.3
        gas[i]      = 310 + 10*np.sin(ti/60)
        presence[i] = 1
    else:
        elapsed     = ti - 900
        # Decay starts from temp_at_900/gas_at_900, not a hardcoded value,
        # so the curve is continuous across the t=900s boundary.
        temp[i]     = 28 + (temp_at_900 - 28)*np.exp(-elapsed/800) + np.random.randn()*0.3
        gas[i]      = gas_at_900 + 0.05*elapsed
        presence[i] = 0

PRED_WINDOW=30; HORIZON=60; OVERFLOW_THRESH=100; BURN_THRESH=95
BURN_LIMIT=300; K_FORGET=0.0012

T_pred_60    = np.full(len(t), np.nan)
burn_counter = np.zeros(len(t))
p_forget     = np.zeros(len(t))
no_pres_timer= 0; burn_cnt=0
overflow_pred_t=None; overflow_actual_t=None

for i in range(PRED_WINDOW, len(t)):
    w_t   = np.arange(PRED_WINDOW)
    w_temp= temp[i-PRED_WINDOW:i]
    slope, intercept = np.polyfit(w_t, w_temp, 1)
    T_pred_60[i] = slope*(PRED_WINDOW+HORIZON) + intercept
    if T_pred_60[i] > OVERFLOW_THRESH and overflow_pred_t is None:
        overflow_pred_t = t[i]
    if temp[i] >= OVERFLOW_THRESH and overflow_actual_t is None:
        overflow_actual_t = t[i]
    burn_cnt = burn_cnt + dt if temp[i] > BURN_THRESH else 0
    burn_counter[i] = burn_cnt
    if presence[i]==0 and gas[i]>200 and temp[i]<98:
        no_pres_timer += dt
    else:
        no_pres_timer = 0
    p_forget[i] = 1 - np.exp(-K_FORGET*no_pres_timer)

# Fixed: was "if (overflow_pred_t and overflow_actual_t)" which is a
# truthiness check — silently fails if either value is ever 0.0.
# Should explicitly check for None.
lead_time = (overflow_actual_t - overflow_pred_t) \
            if (overflow_pred_t is not None and overflow_actual_t is not None) else None

print(f"  Overflow predicted at : t = {overflow_pred_t}s")
print(f"  Overflow actual at    : t = {overflow_actual_t}s")
print(f"  ⏱ Lead time           : {lead_time}s")

# ── Figure 5: Prediction dashboard ───────────────────────────
fig,(ax1,ax2,ax3) = plt.subplots(3,1,figsize=(16,13), sharex=True,
                                  gridspec_kw={'height_ratios':[3,2,2]})
fig.suptitle("Figure 5 — Layer 3 Prediction Dashboard",
             fontsize=13, fontweight='bold')

ax1.plot(t, temp,      'r-',  linewidth=1.5, label='Actual Temp (°C)')
ax1.plot(t, T_pred_60, '--',  color='darkorange', linewidth=1.5,
         label='Predicted Temp at t+60s')
ax1.axhline(OVERFLOW_THRESH, color='black',  linestyle=':', linewidth=1,
            label='Overflow threshold (100°C)')
ax1.axhline(BURN_THRESH,     color='purple', linestyle=':', linewidth=1,
            label='Burn threshold (95°C)')
for xpos, lbl in [(250,'Normal\nCooking'),(700,'Boilover\nPhase'),(1950,'Person Left\n— Gas On')]:
    ax1.text(xpos, 5, lbl, ha='center', fontsize=8, color='gray',
             bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.6))
ax1.axvline(500, color='gray', linestyle=':', alpha=0.5)
ax1.axvline(900, color='gray', linestyle=':', alpha=0.5)
if overflow_pred_t:
    ax1.axvline(overflow_pred_t, color='green', linestyle='--', linewidth=2)
    ax1.text(overflow_pred_t+15, 32,
             f'⚠ Predicted\nt={overflow_pred_t:.0f}s', color='green', fontsize=8)
if overflow_actual_t:
    ax1.axvline(overflow_actual_t, color='red', linestyle='--', linewidth=2)
    ax1.text(overflow_actual_t+15, 52,
             f'✖ Actual\nt={overflow_actual_t:.0f}s', color='red', fontsize=8)
if lead_time:
    mid = (overflow_pred_t+overflow_actual_t)/2
    ax1.annotate('', xy=(overflow_actual_t,118), xytext=(overflow_pred_t,118),
                 arrowprops=dict(arrowstyle='<->', color='green', lw=2))
    ax1.text(mid, 120, f'Lead time: {lead_time:.0f}s',
             ha='center', fontsize=9, color='green', fontweight='bold')
ax1.set_ylabel("Temperature (°C)"); ax1.set_ylim(0,130)
ax1.legend(loc='upper right', fontsize=8); ax1.grid(True, alpha=0.3)
ax1.set_title("Overflow Prediction via 30s Rolling Linear Extrapolation")

burn_trigger = np.where(burn_counter >= BURN_LIMIT)[0]
ax2.plot(t, burn_counter, color='purple', linewidth=1.5, label='Burn counter (s)')
ax2.axhline(BURN_LIMIT, color='red', linestyle='--', linewidth=1.5,
            label=f'Burn threshold ({BURN_LIMIT}s)')
if len(burn_trigger):
    bt = t[burn_trigger[0]]
    ax2.axvline(bt, color='darkred', linestyle='--', linewidth=2)
    ax2.text(bt+20, BURN_LIMIT*0.45,
             f'⚠ Burn risk\nt={bt:.0f}s', color='darkred', fontsize=8)
ax2.set_ylabel("Seconds above 95°C"); ax2.set_ylim(0, BURN_LIMIT*1.4)
ax2.legend(loc='upper right', fontsize=8); ax2.grid(True, alpha=0.3)
ax2.set_title("Burn Risk Counter")

amber_i = np.where(p_forget >= 0.75)[0]
red_i   = np.where(p_forget >= 0.95)[0]
ax3.plot(t, p_forget, 'b-', linewidth=1.5, label='P(forgetfulness)')
ax3.axhline(0.75, color='orange', linestyle='--', linewidth=1.5, label='Amber (0.75)')
ax3.axhline(0.95, color='red',    linestyle='--', linewidth=1.5, label='Red (0.95)')
if len(amber_i):
    ax3.axvline(t[amber_i[0]], color='orange', linestyle=':', linewidth=2)
    ax3.text(t[amber_i[0]]+30, 0.60,
             f'Amber\nt={t[amber_i[0]]:.0f}s', color='darkorange', fontsize=8)
if len(red_i):
    ax3.axvline(t[red_i[0]], color='red', linestyle=':', linewidth=2)
    ax3.text(t[red_i[0]]-250, 0.78,
             f'Red\nt={t[red_i[0]]:.0f}s', color='red', fontsize=8)
ax3.set_xlabel("Time (seconds)"); ax3.set_ylabel("Probability")
ax3.set_ylim(0,1.1); ax3.legend(loc='upper left', fontsize=8)
ax3.grid(True, alpha=0.3); ax3.set_title("Forgetfulness Probability")

plt.tight_layout()
plt.savefig(f'{OUT_DIR}/layer3_prediction_dashboard.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"✅ Saved: outputs/layer3_prediction_dashboard.png")

# ── Figure 6: Zoom ────────────────────────────────────────────
if overflow_pred_t and overflow_actual_t:
    zs = max(0, int(overflow_pred_t)-120)
    ze = min(len(t), int(overflow_actual_t)+120)
    fig2, ax = plt.subplots(figsize=(10,5))
    ax.plot(t[zs:ze], temp[zs:ze],     'r-',  linewidth=2, label='Actual Temp (°C)')
    ax.plot(t[zs:ze], T_pred_60[zs:ze],'--',  color='darkorange',
            linewidth=2, label='Predicted Temp t+60s')
    ax.axhline(100, color='black', linestyle=':', linewidth=1.5,
               label='100°C threshold')
    ax.axvline(overflow_pred_t,   color='green', linestyle='--', linewidth=2,
               label=f'Prediction fires (t={overflow_pred_t:.0f}s)')
    ax.axvline(overflow_actual_t, color='red',   linestyle='--', linewidth=2,
               label=f'Actual overflow (t={overflow_actual_t:.0f}s)')
    ax.annotate('', xy=(overflow_actual_t,113), xytext=(overflow_pred_t,113),
                arrowprops=dict(arrowstyle='<->', color='green', lw=2.5))
    ax.text((overflow_pred_t+overflow_actual_t)/2, 116,
            f'⏱ {lead_time:.0f}s warning lead time',
            ha='center', fontsize=11, color='green', fontweight='bold')
    ax.set_xlabel("Time (seconds)", fontsize=11)
    ax.set_ylabel("Temperature (°C)", fontsize=11)
    ax.set_title("Figure 6 — Overflow Prediction Lead Time Zoom",
                 fontweight='bold', fontsize=12)
    ax.legend(fontsize=9); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{OUT_DIR}/layer3_overflow_zoom.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✅ Saved: outputs/layer3_overflow_zoom.png")

# ── Table 2 ───────────────────────────────────────────────────
burn_lead  = t[burn_trigger[0]] if len(burn_trigger) else "N/A"
amber_lead = t[amber_i[0]]     if len(amber_i)      else "N/A"
red_lead   = t[red_i[0]]       if len(red_i)        else "N/A"

print("\n" + "="*52)
print("  TABLE 2 — Layer 3 Warning Lead Times")
print("─"*52)
if lead_time:
    print(f"  Milk Overflow : {lead_time:.0f}s warning before breach")
if isinstance(burn_lead, (float, np.floating)):
    print(f"  Burn Risk     : fires at t={burn_lead:.0f}s")
if isinstance(amber_lead, (int,float,np.floating)):
    print(f"  Forget Amber  : fires at t={amber_lead:.0f}s  [P=0.75]")
if isinstance(red_lead, (int,float,np.floating)):
    print(f"  Forget Red    : fires at t={red_lead:.0f}s  [P=0.95]")
print("="*52)

print("\n" + "="*60)
print("  TRAIN.PY COMPLETE")
print(f"  Outputs → {OUT_DIR}/")
print(f"  Model   → {MODEL}")
print("="*60)
