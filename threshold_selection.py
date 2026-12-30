"""Choose CONF_THRESH, the confidence needed before the classifier raises an alert.

Uses its own validation runs (seeds 5000-7019), separate from the training
data and from the lead-time trials (seeds 2000 and 3000). Picks the lowest
threshold with no false alarms on normal cooking and no missed hazards.

The result is not written back automatically. Copy it into common.py.
"""
import os

import joblib
import numpy as np
import pandas as pd

from common import (BOILOVER, GAS_LEAK, MODEL_PATH, NORMAL, OUT_DIR, boilover_rule_time, classify,
                    first_alert, gas_rule_time, gen_gas_leak, gen_milk_boilover,
                    gen_normal_cooking, lead_time)

RUNS = 20
CANDIDATES = range(50, 100, 5)


def validation_runs(clf):
    """Classify 20 runs each of gas leak, boil-over and normal cooking."""
    runs = []
    for label, generate, seed in ((GAS_LEAK, gen_gas_leak, 5000),
                                  (BOILOVER, gen_milk_boilover, 6000),
                                  (NORMAL, gen_normal_cooking, 7000)):
        for i in range(RUNS):
            t, temp, gas, presence = generate(np.random.default_rng(seed + i))
            rule_t = None
            if label == GAS_LEAK:
                rule_t = gas_rule_time(t, gas)
            elif label == BOILOVER:
                rule_t = boilover_rule_time(t, temp, gas)
            runs.append((label, rule_t, classify(clf, t, temp, gas, presence)))
    return runs


def score(runs, threshold):
    correct = wrong = detected = hazards = 0
    false_alarms = normal_windows = 0
    leads = []
    for label, rule_t, (times, pred, conf) in runs:
        alerts = (conf >= threshold) & np.isin(pred, [GAS_LEAK, BOILOVER])
        right = alerts & (pred == label)
        correct += right.sum()
        wrong += (alerts & ~right).sum()
        if label == NORMAL:
            false_alarms += alerts.sum()
            normal_windows += len(pred)
            continue
        hazards += 1
        ml_t, _ = first_alert(times, pred, conf, label, threshold)
        detected += ml_t is not None
        lead = lead_time(ml_t, rule_t)
        if lead is not None:
            leads.append(lead)

    precision = correct / (correct + wrong) if correct + wrong else np.nan
    recall = detected / hazards
    f1 = 2 * precision * recall / (precision + recall) if precision and recall else np.nan
    return {'threshold': threshold, 'precision': round(precision, 4), 'recall': round(recall, 4),
            'f1': round(f1, 4), 'fpr_normal_windows': round(false_alarms / normal_windows, 4),
            'mean_lead_s': round(np.mean(leads), 1) if leads else None,
            'n_hazard_trials_detected': f"{detected}/{hazards}"}


def main():
    runs = validation_runs(joblib.load(MODEL_PATH))
    results = pd.DataFrame([score(runs, c) for c in CANDIDATES])
    results.to_csv(os.path.join(OUT_DIR, 'threshold_sweep_results.csv'), index=False)
    print(results.to_string(index=False))

    good = results[(results['fpr_normal_windows'] == 0) & (results['recall'] == 1)]
    if len(good):
        print(f"\nSelected threshold: {good['threshold'].min()}")
    else:
        print("\nNo threshold meets both conditions.")


if __name__ == '__main__':
    main()
