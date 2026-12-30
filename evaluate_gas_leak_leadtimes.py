"""Lead time of the classifier over the gas rule, on 30 simulated gas leaks.

The trials come from the same generator as the training data, with new
seeds. They show how early the model spots the kind of leak it was trained
on, not how well it handles leaks that behave differently.
"""
import os

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import (GAS_LEAK, MODEL_PATH, OUT_DIR, classify, first_alert, gas_rule_time,
                    gen_gas_leak, lead_time)

N_TRIALS = 30
SEED = 2000


def run_trials(clf):
    rows = []
    for trial in range(N_TRIALS):
        t, temp, gas, presence = gen_gas_leak(np.random.default_rng(SEED + trial))
        ml_t, conf = first_alert(*classify(clf, t, temp, gas, presence), GAS_LEAK)
        rule_t = gas_rule_time(t, gas)
        lead = lead_time(ml_t, rule_t)
        rows.append({'trial': trial, 'ml_fired_at': ml_t, 'l1_fired_at': rule_t,
                     'ml_confidence': None if conf is None else round(conf, 1),
                     'lead_time_s': lead, 'valid': lead is not None})
    return pd.DataFrame(rows)


def plot(leads, low, high):
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.boxplot(leads, widths=0.5, patch_artist=True,
               boxprops=dict(facecolor='#1f77b4', alpha=0.6),
               medianprops=dict(color='black', linewidth=2))
    ax.scatter(np.full(len(leads), 1.15), leads, alpha=0.5, s=25, color='#1f77b4')
    ax.set_xticks([1])
    ax.set_xticklabels([f'Gas Leak (n={len(leads)} trials)'])
    ax.set_ylabel('Lead time over the gas rule (s)')
    ax.set_title(f'Gas Leak Early-Warning Lead Time\n(mean {leads.mean():.0f}s ± {leads.std():.0f}s, '
                 f'95% CI {low:.0f}-{high:.0f}s on the mean)', fontweight='bold', fontsize=11)
    ax.grid(alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'gas_leak_leadtime_distribution.png'),
                dpi=150, bbox_inches='tight')
    plt.close()


def main():
    results = run_trials(joblib.load(MODEL_PATH))
    results.to_csv(os.path.join(OUT_DIR, 'gas_leak_leadtimes_training_distribution.csv'),
                   index=False)
    print(results.to_string(index=False))

    leads = results['lead_time_s'].dropna().to_numpy(dtype=int)
    print(f"\nTrials with a lead: {len(leads)}/{N_TRIALS}")
    if len(leads) == 0:
        return
    rng = np.random.default_rng(42)
    means = [rng.choice(leads, size=len(leads)).mean() for _ in range(10000)]
    low, high = np.percentile(means, [2.5, 97.5])
    print(f"Mean   : {leads.mean():.1f}s +/- {leads.std():.1f}s (95% CI {low:.1f}-{high:.1f}s)")
    print(f"Median : {np.median(leads):.1f}s")
    print(f"Range  : {leads.min()}-{leads.max()}s")
    plot(leads, low, high)


if __name__ == '__main__':
    main()
