"""Shared code: paths, thresholds, scenario generators, features and log parsing."""
import os
import re

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE, 'data')
OUT_DIR = os.path.join(BASE, 'outputs')
WOKWI_DIR = os.path.join(BASE, 'wokwi_sim')
MODEL_PATH = os.path.join(WOKWI_DIR, 'kitchen_clf.pkl')
WOKWI_CSV = os.path.join(WOKWI_DIR, 'wokwi_logs.csv')
SYNTHETIC_CSV = os.path.join(DATA_DIR, 'synthetic.csv')
COMBINED_CSV = os.path.join(DATA_DIR, 'combined_dataset.csv')

CLASS_NAMES = ["Normal Cooking", "Milk Boilover", "Gas Leak", "Timeout Risk", "Flame-out"]
NORMAL, BOILOVER, GAS_LEAK, TIMEOUT, FLAME_OUT = range(5)

FEATURE_COLS = ['mean_temp', 'mean_gas', 'dT_dt', 'dG_dt', 'max_temp',
                'presence', 'temp_std', 'gas_std', 'time_norm']

WINDOW = 30         # samples per feature window, one sample per second
CONF_THRESH = 80    # minimum confidence (%) for an alert, chosen by threshold_selection.py

# Layer 1 limits
TEMP_BOILOVER = 88
TEMP_RISE_RATE = 0.25
GAS_LEAK_THRESH = 400
TIMEOUT_LIMIT = 2700
TEMP_DROP_RATE = -0.5
RULE_WINDOW = 5


# Scenario generators. `rng` is either the np.random module (train.py and
# robustness_sweep.py) or a seeded Generator (the evaluation scripts).
# The order of the random draws matters: changing it changes the dataset.

def _randint(rng, low, high):
    draw = rng.integers if hasattr(rng, 'integers') else rng.randint
    return draw(low, high)


def gen_normal_cooking(rng):
    ambient = rng.uniform(20, 30)
    tau = rng.uniform(250, 550)
    rise = rng.uniform(45, 70)
    noise = rng.uniform(1.0, 4.0)
    gas_base = rng.uniform(270, 330)
    gas_amp = rng.uniform(5, 30)
    t = np.arange(_randint(rng, 800, 1500))

    temp = rise * (1 - np.exp(-t / tau)) + ambient
    temp += rng.standard_normal(len(t)) * noise

    gas = gas_base + gas_amp * np.sin(t / rng.uniform(40, 90))
    gas += rng.standard_normal(len(t)) * 8
    gas += np.linspace(rng.uniform(-20, 20), rng.uniform(-20, 20), len(t))

    presence = rng.choice([0, 1], size=len(t), p=[0.15, 0.85])
    return t, temp, gas, presence


def gen_milk_boilover(rng):
    ambient = 25 + rng.uniform(-3, 3)
    tau = rng.uniform(30, 55)
    rise = rng.uniform(65, 85)
    noise = rng.uniform(1.0, 4.0)
    gas_base = rng.uniform(300, 320)
    gas_amp = rng.uniform(5, 15)
    t = np.arange(_randint(rng, 400, 700))

    temp = rise * (1 - np.exp(-t / tau)) + ambient + rng.standard_normal(len(t)) * noise
    gas = gas_base + gas_amp * np.sin(t / rng.uniform(20, 40))
    return t, temp, gas, np.ones(len(t))


def gen_gas_leak(rng):
    ambient = rng.uniform(40, 50)
    gas_start = rng.uniform(50, 200)
    leak_rate = rng.uniform(0.8, 2.5)
    t = np.arange(_randint(rng, 200, 500))

    temp = ambient + 0.01 * t + 3 * np.sin(t / 50) + rng.standard_normal(len(t)) * 1.5
    gas = gas_start + leak_rate * t + rng.standard_normal(len(t)) * 8
    gas = np.maximum(0, gas)

    presence = rng.choice([0, 1], size=len(t), p=[0.15, 0.85])
    return t, temp, gas, presence


def gen_timeout(rng):
    ambient = rng.uniform(24, 28)
    tau = rng.uniform(250, 400)
    rise = rng.uniform(40, 60)
    noise = rng.uniform(1.0, 4.0)
    gas_base = rng.uniform(300, 320)
    gas_amp = rng.uniform(8, 20)
    leave_t = _randint(rng, 400, 800)
    t = np.arange(_randint(rng, 1200, 2200))

    temp = rise * (1 - np.exp(-t / tau)) + ambient
    temp += rng.standard_normal(len(t)) * noise

    # The stove stays on, so gas never drops below 200 ppm.
    gas = gas_base + gas_amp * np.sin(t / rng.uniform(50, 70))
    gas += rng.standard_normal(len(t)) * 10
    gas = np.maximum(200, gas)

    # The person leaves at leave_t. Flip a few samples to mimic PIR errors.
    presence = np.where(t < leave_t, 1, 0)
    for _ in range(20):
        i = _randint(rng, 0, len(t))
        presence[i] = 1 - presence[i]
    return t, temp, gas, presence


def gen_flame_out(rng):
    ambient = rng.uniform(25, 30)
    rise = rng.uniform(50, 70)
    rise_tau = rng.uniform(120, 180)
    drop_tau = rng.uniform(70, 130)
    noise = rng.uniform(1.0, 4.0)
    gas_base = rng.uniform(290, 310)
    gas_rate = rng.uniform(1.0, 2.0)
    switch_t = _randint(rng, 250, 350)
    t = np.arange(_randint(rng, 500, 700))

    # Heats up, then the flame goes out while gas keeps flowing.
    temp = np.where(t < switch_t,
                    ambient + rise * (1 - np.exp(-t / rise_tau)),
                    (ambient + rise) * np.exp(-(t - switch_t) / drop_tau) + ambient - 3)
    temp += rng.standard_normal(len(t)) * noise
    temp = np.maximum(ambient, temp)

    gas = np.where(t < switch_t,
                   gas_base + rng.standard_normal(len(t)) * 5,
                   gas_base + gas_rate * (t - switch_t) + rng.standard_normal(len(t)) * 8)
    gas = np.maximum(0, gas)
    return t, temp, gas, np.ones(len(t))


# In the same order as CLASS_NAMES
GENERATORS = [gen_normal_cooking, gen_milk_boilover, gen_gas_leak, gen_timeout, gen_flame_out]


def window_features(t, temp, gas, presence, include_current=False):
    """Return one row of FEATURE_COLS for every full window.

    Training uses the WINDOW samples before each time step. Live use sets
    include_current=True, so the window ends with the newest reading.
    """
    shift = 1 if include_current else 0
    x = np.arange(WINDOW)
    rows = []
    for i in range(WINDOW - shift, len(t)):
        window = slice(i - WINDOW + shift, i + shift)
        w_temp, w_gas, w_pres = temp[window], gas[window], presence[window]
        rows.append([
            np.mean(w_temp), np.mean(w_gas),
            np.polyfit(x, w_temp, 1)[0], np.polyfit(x, w_gas, 1)[0],
            np.max(w_temp), np.mean(w_pres),
            np.std(w_temp), np.std(w_gas),
            min(t[i] / 1200.0, 1.0),
        ])
    return np.array(rows)


def classify(clf, t, temp, gas, presence):
    """Classify every live window. Returns (times, class index, confidence %)."""
    probs = clf.predict_proba(window_features(t, temp, gas, presence, include_current=True))
    pred = probs.argmax(axis=1)
    conf = probs[np.arange(len(probs)), pred] * 100
    return np.asarray(t)[WINDOW - 1:], pred, conf


def first_alert(times, pred, conf, target, threshold=CONF_THRESH):
    """Return (time, confidence) of the first confident alert for a class."""
    hits = np.flatnonzero((pred == target) & (conf >= threshold))
    if len(hits) == 0:
        return None, None
    return int(times[hits[0]]), float(conf[hits[0]])


def gas_rule_time(t, gas):
    """First time the Layer 1 gas limit is reached, or None."""
    hits = np.flatnonzero(gas >= GAS_LEAK_THRESH)
    return int(t[hits[0]]) if len(hits) else None


def boilover_rule_time(t, temp, gas):
    """First time the Layer 1 boil-over rule fires, or None."""
    for i in range(1, len(t)):
        start = max(0, i - RULE_WINDOW)
        rate = (temp[i] - temp[start]) / (i - start)
        if temp[i] >= TEMP_BOILOVER and rate >= TEMP_RISE_RATE and gas[i] > 200:
            return int(t[i])
    return None


def lead_time(alert_t, rule_t):
    """Seconds by which the classifier beat the rule, or None if it did not."""
    if alert_t is None or rule_t is None or rule_t <= alert_t:
        return None
    return rule_t - alert_t


SKIP_WORDS = ('Time', '===', '---', '!!', 'Reason', 'Smart', 'Layer', 'Scenario')


def parse_line(line):
    """Parse one serial log line, or return None for headers and boot messages.

    Accepts time|temp|gas|presence|scenario|phase|status and the older form
    with units, such as "1s | 69.8C | 325ppm | YES | SAFE".
    """
    if '|' not in line or any(word in line for word in SKIP_WORDS):
        return None
    parts = [p.strip() for p in line.split('|')]
    if len(parts) < 4:
        return None
    try:
        time_s, temp, gas = (float(re.sub(r'[^0-9.\-]', '', p)) for p in parts[:3])
    except ValueError:
        return None

    scenario, status = 'unknown', 'SAFE'
    if len(parts) >= 7:
        scenario, status = parts[4], parts[6]
    elif len(parts) == 5:
        status = parts[4]
    return {'time': time_s, 'temp': temp, 'gas': gas,
            'presence': 1.0 if 'YES' in parts[3].upper() else 0.0,
            'scenario': scenario, 'status': status}


def read_log(path):
    """Read a serial log into a list of parsed readings."""
    with open(path) as f:
        return [r for r in map(parse_line, f) if r]


def make_forest():
    return RandomForestClassifier(n_estimators=100, max_depth=6, min_samples_leaf=10,
                                  class_weight='balanced', random_state=42)


def grouped_folds(X, y, groups):
    """Five stratified folds that never split one run across train and test."""
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    return list(folds.split(X, y, groups))


def cross_validate(X, y, folds):
    """Accuracy (%) of a fresh forest on each fold."""
    return np.array([make_forest().fit(X[tr], y[tr]).score(X[te], y[te]) * 100
                     for tr, te in folds])
