"""Lead time of the classifier over the boil-over rule, on 30 simulated runs.

This measures Layer 2 only. The Layer 3 forecast is measured separately in
layer3_forecast_comparison.py, and the two numbers are not interchangeable.
"""
import os

import joblib
import numpy as np
import pandas as pd

from common import (BOILOVER, MODEL_PATH, OUT_DIR, boilover_rule_time, classify, first_alert,
                    gen_milk_boilover, lead_time)

N_TRIALS = 30
SEED = 3000


def main():
    clf = joblib.load(MODEL_PATH)
    rows = []
    for trial in range(N_TRIALS):
        t, temp, gas, presence = gen_milk_boilover(np.random.default_rng(SEED + trial))
        ml_t, conf = first_alert(*classify(clf, t, temp, gas, presence), BOILOVER)
        rule_t = boilover_rule_time(t, temp, gas)
        rows.append({'trial': trial, 'ml_fired_at': ml_t,
                     'ml_confidence': None if conf is None else round(conf, 1),
                     'rule_fired_at': rule_t, 'lead_time_s': lead_time(ml_t, rule_t)})

    results = pd.DataFrame(rows)
    results.to_csv(os.path.join(OUT_DIR, 'boilover_leadtime_all_trials.csv'), index=False)
    print(results.to_string(index=False))

    leads = results['lead_time_s'].dropna()
    print(f"\nTrials with a lead: {len(leads)}/{N_TRIALS}")
    if len(leads):
        print(f"Mean   : {leads.mean():.1f}s +/- {leads.std(ddof=0):.1f}s")
        print(f"Median : {leads.median():.1f}s")
        print(f"Range  : {leads.min():.0f}-{leads.max():.0f}s")


if __name__ == '__main__':
    main()
