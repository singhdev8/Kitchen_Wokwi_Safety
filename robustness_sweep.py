"""Accuracy of the trained classifier under sensor noise, drift and dropouts."""
import os
import warnings

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from common import GENERATORS, MODEL_PATH, NORMAL, OUT_DIR, window_features

warnings.filterwarnings('ignore')

LEVELS = {
    'Baseline (0%)': dict(temp_noise=0.0, gas_noise=0.0, drift=0.0, dropout=0.0),
    'Mild (~5%)': dict(temp_noise=1.0, gas_noise=5.0, drift=0.01, dropout=0.01),
    'Moderate (~10%)': dict(temp_noise=3.0, gas_noise=15.0, drift=0.03, dropout=0.05),
    'Severe (~20%)': dict(temp_noise=6.0, gas_noise=30.0, drift=0.07, dropout=0.10),
}
RUNS_PER_CLASS = 10
# One draw of 50 runs varies by several points, so each level is repeated.
SEEDS = range(7, 107, 10)


def hold_last(signal, dropped):
    """Replace dropped readings with the last good one."""
    last = signal[0]
    for i, missing in enumerate(dropped):
        if missing:
            signal[i] = last
        else:
            last = signal[i]


def perturb(temp, gas, rng, temp_noise, gas_noise, drift, dropout):
    noisy_temp = temp + rng.normal(0, temp_noise, len(temp))
    noisy_gas = gas + rng.normal(0, gas_noise, len(gas))
    if drift > 0:
        ramp = np.linspace(0, 1, len(temp))
        noisy_temp = noisy_temp + drift * np.mean(np.abs(temp)) * ramp
        noisy_gas = noisy_gas + drift * np.mean(np.abs(gas)) * ramp
    if dropout > 0:
        dropped = rng.random(len(temp)) < dropout
        hold_last(noisy_temp, dropped)
        hold_last(noisy_gas, dropped)
    return noisy_temp, noisy_gas


def evaluate(clf, params, seed):
    """Return accuracy, macro-F1 and false-alarm rate (%) for one repeat."""
    np.random.seed(seed)
    noise_rng = np.random.default_rng(seed + 100000)
    X, y = [], []
    for label, generate in enumerate(GENERATORS):
        for _ in range(RUNS_PER_CLASS):
            t, temp, gas, presence = generate(np.random)
            temp, gas = perturb(temp, gas, noise_rng, **params)
            features = window_features(t, temp, gas, presence)
            X.append(features)
            y.append(np.full(len(features), label))
    y = np.concatenate(y)
    pred = clf.predict(np.vstack(X))
    return (accuracy_score(y, pred) * 100,
            f1_score(y, pred, average='macro', zero_division=0) * 100,
            (pred[y == NORMAL] != NORMAL).mean() * 100)


def plot(table):
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(table))
    for column, std, label, marker, color in (
            ('Accuracy', 'Accuracy_std', 'Accuracy', 'o', None),
            ('Macro_F1', 'Macro_F1_std', 'Macro-F1', 's', None),
            ('False_Alarm_Rate_pct', 'False_Alarm_Rate_std', 'False-alarm rate', '^', 'red')):
        ax.errorbar(x, table[column], yerr=table[std], marker=marker, label=label,
                    color=color, capsize=4)
    ax.set_xticks(x)
    ax.set_xticklabels(table['Level'], rotation=15)
    ax.set_ylabel('%')
    ax.set_title(f'Robustness to Sensor Noise, Drift and Dropout\n'
                 f'(mean ± std over {len(SEEDS)} repeats)', fontweight='bold')
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'robustness_sweep.png'), dpi=150, bbox_inches='tight')
    plt.close()


def main():
    clf = joblib.load(MODEL_PATH)
    repeats, summary = [], []
    for level, params in LEVELS.items():
        scores = np.array([evaluate(clf, params, seed) for seed in SEEDS])
        for i, (seed, (acc, f1, alarms)) in enumerate(zip(SEEDS, scores)):
            repeats.append({'Level': level, 'Repeat': i, 'Seed': seed, 'Accuracy': round(acc, 2),
                            'Macro_F1': round(f1, 2), 'False_Alarm_Rate_pct': round(alarms, 2)})
        mean, std = scores.mean(axis=0).round(2), scores.std(axis=0).round(2)
        summary.append({'Level': level, 'Accuracy': mean[0], 'Accuracy_std': std[0],
                        'Macro_F1': mean[1], 'Macro_F1_std': std[1],
                        'False_Alarm_Rate_pct': mean[2], 'False_Alarm_Rate_std': std[2]})
        print(f"  {level:<16} accuracy {mean[0]:.2f}% +/- {std[0]:.2f}, "
              f"false alarms {mean[2]:.2f}%")

    pd.DataFrame(repeats).to_csv(os.path.join(OUT_DIR, 'robustness_sweep_per_repeat.csv'),
                                 index=False)
    table = pd.DataFrame(summary)
    table.to_csv(os.path.join(OUT_DIR, 'robustness_sweep.csv'), index=False)
    plot(table)


if __name__ == '__main__':
    main()
