"""Train the kitchen safety classifier and draw the main figures.

1. Runs the Layer 1 rules on five simulated scenarios.
2. Builds the dataset, trains the Layer 2 Random Forest and compares it
   with other classifiers.
3. Runs the Layer 3 forecast on one simulated boil-over.
"""
import os
import warnings

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_recall_fscore_support,
                             roc_auc_score)
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.svm import SVC

from common import (CLASS_NAMES, COMBINED_CSV, DATA_DIR, FEATURE_COLS, GAS_LEAK_THRESH,
                    GENERATORS, MODEL_PATH, OUT_DIR, RULE_WINDOW, SYNTHETIC_CSV,
                    TEMP_BOILOVER, TEMP_DROP_RATE, TEMP_RISE_RATE, TIMEOUT_LIMIT,
                    WOKWI_CSV, cross_validate, grouped_folds, make_forest, window_features)

warnings.filterwarnings('ignore')

# Synthetic runs per class, in CLASS_NAMES order. Gas leaks need fewer
# because most of the simulator logs are gas leaks.
RUNS_PER_CLASS = [30, 30, 20, 30, 30]

FEATURE_LABELS = ["Mean Temp", "Mean Gas", "dT/dt", "dG/dt", "Max Temp",
                  "Presence", "Temp Std", "Gas Std", "Time (norm)"]

# Layer 3 settings
HORIZON = 60            # forecast distance in seconds
PRED_WINDOW = 30
OVERFLOW_THRESH = 100
BURN_THRESH = 95
BURN_LIMIT = 300
K_FORGET = 0.0012


def save_figure(name):
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, name), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  saved outputs/{name}")


# Layer 1: rules

def demo_scenarios():
    """The five hand-written scenarios used for the Layer 1 figure."""
    t1 = np.arange(1200)
    normal = (t1, 82 * (1 - np.exp(-t1 / 400)) + 25, 300 + 20 * np.sin(t1 / 60), np.ones(1200))

    t2 = np.arange(600)
    boilover = (t2, 30 + 75 * (1 - np.exp(-t2 / 40)), 310 + 10 * np.sin(t2 / 30), np.ones(600))

    t3 = np.arange(900)
    leak = (t3, 30 + 2 * np.random.randn(900), 200 + 0.3 * t3, np.zeros(900))

    t4 = np.arange(4000)
    timeout = (t4, 50 * (1 - np.exp(-t4 / 300)) + 25, 310 + 15 * np.sin(t4 / 60),
               np.where(t4 < 600, 1, 0))

    t5 = np.arange(600)
    temp5 = np.where(t5 < 160, 30 + 40 * (1 - np.exp(-t5 / 120)),
                     70 * np.exp(-(t5 - 160) / 40) + 20)
    temp5 += np.random.normal(0, 0.8, 600)
    gas5 = np.where(t5 < 220, 300 + np.random.normal(0, 3, 600),
                    300 + 2.2 * (t5 - 220) + np.random.normal(0, 5, 600))
    flameout = (t5, temp5, gas5, np.ones(600))

    return [("Normal Cooking", *normal), ("Milk Boilover", *boilover),
            ("Gas Leak / No Flame", *leak), ("Timeout (Person Leaves)", *timeout),
            ("Flame-out with Gas Flowing", *flameout)]


def run_rules(t, temp, gas, presence):
    """Return (time, reason) for the first rule that fires, or None."""
    absent = 0
    for i in range(1, len(t)):
        start = max(0, i - RULE_WINDOW)
        temp_rate = (temp[i] - temp[start]) / (i - start)
        gas_rate = gas[i] - gas[i - 1]

        if temp_rate < TEMP_DROP_RATE and gas_rate > 0.5 and gas[i] > 300:
            return t[i], "FLAME-OUT, emergency shutoff"
        if temp[i] >= TEMP_BOILOVER and temp_rate >= TEMP_RISE_RATE and gas[i] > 200:
            return t[i], "OVERFLOW RISK, shutoff"
        if gas[i] >= GAS_LEAK_THRESH and temp[i] < 40:
            return t[i], "GAS LEAK (no flame), shutoff"

        absent = absent + 1 if presence[i] == 0 and gas[i] > 200 else 0
        if absent >= TIMEOUT_LIMIT:
            return t[i], "TIMEOUT 45 min, shutoff"
    return None


def layer1():
    print("\nLayer 1: rules")
    fig, axes = plt.subplots(5, 1, figsize=(14, 22))
    fig.suptitle("Smart Kitchen Safety System: Simulation Results",
                 fontsize=16, fontweight='bold', y=0.98)

    for n, (ax, (name, t, temp, gas, presence)) in enumerate(zip(axes, demo_scenarios()), 1):
        event = run_rules(t, temp, gas, presence)
        state = np.zeros(len(t))
        if event:
            state[t >= event[0]] = 1
            print(f"  {name:<28} {event[1]} at t={event[0]}s")
        else:
            print(f"  {name:<28} no rule fired")

        ax2 = ax.twinx()
        ax.plot(t, temp, 'r-', linewidth=1.5, label='Temperature (°C)')
        ax2.plot(t, gas, 'b--', linewidth=1.5, label='Gas (ppm)', alpha=0.8)
        ax.plot(t, state * 100, 'g-', linewidth=2.5, label='System State (×100)')
        if event:
            ax.axvline(event[0], color='orange', linestyle='--', linewidth=2)
            ax.text(event[0] + max(t) * 0.01, 15, event[1], fontsize=7,
                    color='darkorange', rotation=90, va='bottom')
        ax.set_title(f"Scenario {n}: {name}", fontweight='bold', fontsize=10)
        ax.set_xlabel("Time (seconds)")
        ax.set_ylabel("Temperature (°C) / State", color='red')
        ax2.set_ylabel("Gas Concentration (ppm)", color='blue')
        ax.set_ylim(0, 120)
        ax2.set_ylim(0, max(gas) * 1.3)
        handles, labels = ax.get_legend_handles_labels()
        handles2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(handles + handles2, labels + labels2, loc='upper left', fontsize=8)
        ax.grid(True, alpha=0.3)
    save_figure('kitchen_safety_simulation.png')


# Layer 2: classifier

def build_dataset():
    """Generate the synthetic runs and add the simulator logs if present."""
    frames = []
    for label, (generate, runs) in enumerate(zip(GENERATORS, RUNS_PER_CLASS)):
        name = CLASS_NAMES[label]
        total = 0
        for run in range(runs):
            frame = pd.DataFrame(window_features(*generate(np.random)), columns=FEATURE_COLS)
            frame['label'] = label
            frame['class_name'] = name
            # One id per run, so that a run is never split across train and test.
            frame['source'] = f"synthetic_{name.replace(' ', '')}_{run:03d}"
            frames.append(frame)
            total += len(frame)
        print(f"  {name:<15} {runs} runs, {total} samples")

    data = pd.concat(frames, ignore_index=True)
    data.to_csv(SYNTHETIC_CSV, index=False)
    if os.path.exists(WOKWI_CSV):
        data = pd.concat([data, pd.read_csv(WOKWI_CSV)], ignore_index=True)
        data.to_csv(COMBINED_CSV, index=False)
    else:
        print("  wokwi_logs.csv not found, using synthetic data only")
    print(f"  total: {len(data)} samples from {data['source'].nunique()} runs")
    return data


def bootstrap_ci(y_true, y_pred, groups, repeats=1000):
    """95% intervals for accuracy and macro-F1.

    Whole runs are resampled, because windows from one run are correlated.
    """
    rng = np.random.default_rng(42)
    names = np.unique(groups)
    rows_of = {g: np.where(groups == g)[0] for g in names}
    acc, f1 = [], []
    for _ in range(repeats):
        rows = np.concatenate([rows_of[g] for g in rng.choice(names, size=len(names))])
        acc.append(accuracy_score(y_true[rows], y_pred[rows]) * 100)
        f1.append(f1_score(y_true[rows], y_pred[rows], average='macro', zero_division=0) * 100)
    return np.percentile(acc, [2.5, 97.5]), np.percentile(f1, [2.5, 97.5])


def plot_confusion(y_true, y_pred):
    fig, ax = plt.subplots(figsize=(8, 6))
    ConfusionMatrixDisplay(confusion_matrix(y_true, y_pred), display_labels=CLASS_NAMES).plot(
        ax=ax, colorbar=True, cmap='Blues')
    ax.set_title("Confusion Matrix", fontweight='bold', fontsize=12)
    plt.xticks(rotation=30, ha='right')
    save_figure('confusion_matrix.png')


def plot_importance(clf):
    values = clf.feature_importances_ * 100
    order = np.argsort(values)[::-1]
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar([FEATURE_LABELS[i] for i in order], values[order],
                  color=['#d62728'] + ['#1f77b4'] * (len(order) - 1))
    for bar, value in zip(bars, values[order]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{value:.1f}%", ha='center', va='bottom', fontsize=9)
    ax.set_ylabel("Feature Importance (%)")
    ax.set_title("Feature Importance", fontweight='bold', fontsize=12)
    ax.set_ylim(0, max(values) * 1.1)
    plt.xticks(rotation=25, ha='right')
    save_figure('feature_importance.png')


def layer2():
    print("\nLayer 2: classifier")
    data = build_dataset()
    X, y = data[FEATURE_COLS].values, data['label'].values
    groups = data['source'].values

    folds = grouped_folds(X, y, groups)
    train, test = folds[0]
    clf = make_forest().fit(X[train], y[train])
    pred = clf.predict(X[test])
    train_acc = clf.score(X[train], y[train]) * 100
    test_acc = accuracy_score(y[test], pred) * 100
    cv = cross_validate(X, y, folds)
    auc = roc_auc_score(label_binarize(y[test], classes=range(5)), clf.predict_proba(X[test]),
                        average='macro', multi_class='ovr')
    acc_ci, f1_ci = bootstrap_ci(y[test], pred, groups[test])

    summary = (f"Training accuracy: {train_acc:.2f}%\n"
               f"Test accuracy (grouped split): {test_acc:.2f}%\n"
               f"Grouped 5-fold CV accuracy: {cv.mean():.2f}% +/- {cv.std():.2f}%\n"
               f"Macro AUC (OvR): {auc:.4f}\n"
               f"Bootstrap 95% CI accuracy: {acc_ci[0]:.2f}-{acc_ci[1]:.2f}%\n"
               f"Bootstrap 95% CI macro-F1: {f1_ci[0]:.2f}-{f1_ci[1]:.2f}%\n")
    report = classification_report(y[test], pred, labels=range(5),
                                   target_names=CLASS_NAMES, zero_division=0)
    with open(os.path.join(OUT_DIR, 'rf_stats_summary.txt'), 'w') as f:
        f.write(summary)
    with open(os.path.join(OUT_DIR, 'classification_report.txt'), 'w') as f:
        f.write(report)
    print("\n" + summary + "\n" + report)

    plot_confusion(y[test], pred)
    plot_importance(clf)
    joblib.dump(clf, MODEL_PATH)
    compare_models(clf, X[train], y[train], X[test], y[test])


def compare_models(forest, X_train, y_train, X_test, y_test):
    """Score other classifiers on the same split as the Random Forest."""
    print("\nModel comparison")
    scaler = StandardScaler().fit(X_train)
    scaled = scaler.transform(X_train), scaler.transform(X_test)
    raw = X_train, X_test

    models = {
        'Random Forest': (forest, raw),
        'SVM (RBF)': (SVC(kernel='rbf', C=10, gamma='scale', probability=True,
                          class_weight='balanced', random_state=42), scaled),
        'MLP': (MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500,
                              early_stopping=True, random_state=42), scaled),
    }
    try:
        from xgboost import XGBClassifier
        models['XGBoost'] = (XGBClassifier(
            n_estimators=200, max_depth=6, learning_rate=0.1, objective='multi:softprob',
            num_class=5, eval_metric='mlogloss', random_state=42, verbosity=0), raw)
    except ImportError:
        print("  xgboost is not installed, skipping it")
    try:
        from lightgbm import LGBMClassifier
        models['LightGBM'] = (LGBMClassifier(
            n_estimators=200, max_depth=6, learning_rate=0.1, class_weight='balanced',
            random_state=42, verbosity=-1), raw)
    except ImportError:
        print("  lightgbm is not installed, skipping it")

    y_binary = label_binarize(y_test, classes=range(5))
    rows = []
    for name, (model, (train, test)) in models.items():
        if model is not forest:
            model.fit(train, y_train)
        pred = model.predict(test)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_test, pred, average='macro', zero_division=0)
        rows.append({
            'Model': name,
            'Accuracy': round(accuracy_score(y_test, pred) * 100, 2),
            'Precision': round(precision * 100, 2),
            'Recall': round(recall * 100, 2),
            'Macro_F1': round(f1 * 100, 2),
            'Weighted_F1': round(f1_score(y_test, pred, average='weighted',
                                          zero_division=0) * 100, 2),
            'AUC': round(roc_auc_score(y_binary, model.predict_proba(test),
                                       average='macro', multi_class='ovr'), 4),
        })
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(OUT_DIR, 'model_comparison.csv'), index=False)
    print(table.to_string(index=False))


# Layer 3: forecast

def boilover_curve():
    """Normal cooking to 500 s, boil-over to 900 s, then the person leaves."""
    t = np.arange(3000)
    temp, gas, presence = np.zeros(3000), np.zeros(3000), np.zeros(3000)

    # Each phase starts where the previous one ended.
    temp_500 = 82 * (1 - np.exp(-500 / 400)) + 25
    temp_900 = temp_500 + (105 - temp_500) * (1 - np.exp(-400 / 120))
    gas_900 = 310 + 10 * np.sin(900 / 60)

    for i in t:
        noise = np.random.randn() * 0.3
        if i < 500:
            temp[i] = 82 * (1 - np.exp(-i / 400)) + 25 + noise
            gas[i] = 300 + 15 * np.sin(i / 60)
            presence[i] = 1
        elif i < 900:
            temp[i] = temp_500 + (105 - temp_500) * (1 - np.exp(-(i - 500) / 120)) + noise
            gas[i] = 310 + 10 * np.sin(i / 60)
            presence[i] = 1
        else:
            temp[i] = 28 + (temp_900 - 28) * np.exp(-(i - 900) / 800) + noise
            gas[i] = gas_900 + 0.05 * (i - 900)
    return t, temp, gas, presence


def first_index(mask):
    hits = np.flatnonzero(mask)
    return int(hits[0]) if len(hits) else None


def layer3():
    print("\nLayer 3: forecast")
    t, temp, gas, presence = boilover_curve()
    forecast = np.full(len(t), np.nan)
    burn = np.zeros(len(t))
    p_forget = np.zeros(len(t))
    unattended = 0

    for i in range(PRED_WINDOW, len(t)):
        slope, intercept = np.polyfit(np.arange(PRED_WINDOW), temp[i - PRED_WINDOW:i], 1)
        forecast[i] = slope * (PRED_WINDOW + HORIZON) + intercept
        burn[i] = burn[i - 1] + 1 if temp[i] > BURN_THRESH else 0
        alone = presence[i] == 0 and gas[i] > 200 and temp[i] < 98
        unattended = unattended + 1 if alone else 0
        p_forget[i] = 1 - np.exp(-K_FORGET * unattended)

    predicted = first_index(forecast > OVERFLOW_THRESH)
    actual = first_index(temp >= OVERFLOW_THRESH)
    events = {
        'Overflow predicted': predicted,
        'Overflow reached': actual,
        'Burn risk': first_index(burn >= BURN_LIMIT),
        'Forgotten, amber (0.75)': first_index(p_forget >= 0.75),
        'Forgotten, red (0.95)': first_index(p_forget >= 0.95),
    }
    for name, when in events.items():
        print(f"  {name:<24} {'never' if when is None else f't={when}s'}")
    print(f"  {'Overflow lead time':<24} {actual - predicted}s")

    plot_dashboard(t, temp, forecast, burn, p_forget, events)
    plot_overflow_zoom(t, temp, forecast, predicted, actual)


def mark(ax, x, y, text, color, style='--', dx=15):
    ax.axvline(x, color=color, linestyle=style, linewidth=2)
    ax.text(x + dx, y, f'{text}\nt={x}s', color=color, fontsize=8)


def plot_dashboard(t, temp, forecast, burn, p_forget, events):
    predicted, actual, burn_t, amber_t, red_t = events.values()
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(16, 13), sharex=True,
                                        gridspec_kw={'height_ratios': [3, 2, 2]})
    fig.suptitle("Layer 3 Prediction Dashboard", fontsize=13, fontweight='bold')

    ax1.plot(t, temp, 'r-', linewidth=1.5, label='Actual Temp (°C)')
    ax1.plot(t, forecast, '--', color='darkorange', linewidth=1.5,
             label='Predicted Temp at t+60s')
    ax1.axhline(OVERFLOW_THRESH, color='black', linestyle=':', linewidth=1,
                label='Overflow threshold (100°C)')
    ax1.axhline(BURN_THRESH, color='purple', linestyle=':', linewidth=1,
                label='Burn threshold (95°C)')
    for x, text in [(250, 'Normal\nCooking'), (700, 'Boilover\nPhase'),
                    (1950, 'Person Left\nGas On')]:
        ax1.text(x, 5, text, ha='center', fontsize=8, color='gray',
                 bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.6))
    for x in (500, 900):
        ax1.axvline(x, color='gray', linestyle=':', alpha=0.5)
    mark(ax1, predicted, 32, 'Predicted', 'green')
    mark(ax1, actual, 52, 'Actual', 'red')
    ax1.annotate('', xy=(actual, 118), xytext=(predicted, 118),
                 arrowprops=dict(arrowstyle='<->', color='green', lw=2))
    ax1.text((predicted + actual) / 2, 120, f'Lead time: {actual - predicted}s',
             ha='center', fontsize=9, color='green', fontweight='bold')
    ax1.set_ylabel("Temperature (°C)")
    ax1.set_ylim(0, 130)
    ax1.set_title("Overflow Prediction via 30s Rolling Linear Extrapolation")

    ax2.plot(t, burn, color='purple', linewidth=1.5, label='Burn counter (s)')
    ax2.axhline(BURN_LIMIT, color='red', linestyle='--', linewidth=1.5,
                label=f'Burn threshold ({BURN_LIMIT}s)')
    if burn_t is not None:
        mark(ax2, burn_t, BURN_LIMIT * 0.45, 'Burn risk', 'darkred', dx=20)
    ax2.set_ylabel("Seconds above 95°C")
    ax2.set_ylim(0, BURN_LIMIT * 1.4)
    ax2.set_title("Burn Risk Counter")

    ax3.plot(t, p_forget, 'b-', linewidth=1.5, label='P(forgetfulness)')
    ax3.axhline(0.75, color='orange', linestyle='--', linewidth=1.5, label='Amber (0.75)')
    ax3.axhline(0.95, color='red', linestyle='--', linewidth=1.5, label='Red (0.95)')
    if amber_t is not None:
        mark(ax3, amber_t, 0.60, 'Amber', 'darkorange', ':', 30)
    if red_t is not None:
        mark(ax3, red_t, 0.78, 'Red', 'red', ':', -250)
    ax3.set_xlabel("Time (seconds)")
    ax3.set_ylabel("Probability")
    ax3.set_ylim(0, 1.1)
    ax3.set_title("Forgetfulness Probability")

    for ax, corner in ((ax1, 'upper right'), (ax2, 'upper right'), (ax3, 'upper left')):
        ax.legend(loc=corner, fontsize=8)
        ax.grid(True, alpha=0.3)
    save_figure('layer3_prediction_dashboard.png')


def plot_overflow_zoom(t, temp, forecast, predicted, actual):
    view = slice(max(0, predicted - 120), min(len(t), actual + 120))
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(t[view], temp[view], 'r-', linewidth=2, label='Actual Temp (°C)')
    ax.plot(t[view], forecast[view], '--', color='darkorange', linewidth=2,
            label='Predicted Temp t+60s')
    ax.axhline(OVERFLOW_THRESH, color='black', linestyle=':', linewidth=1.5,
               label='100°C threshold')
    ax.axvline(predicted, color='green', linestyle='--', linewidth=2,
               label=f'Prediction fires (t={predicted}s)')
    ax.axvline(actual, color='red', linestyle='--', linewidth=2,
               label=f'Actual overflow (t={actual}s)')
    ax.annotate('', xy=(actual, 113), xytext=(predicted, 113),
                arrowprops=dict(arrowstyle='<->', color='green', lw=2.5))
    ax.text((predicted + actual) / 2, 116, f'{actual - predicted}s warning lead time',
            ha='center', fontsize=11, color='green', fontweight='bold')
    ax.set_ylim(top=120)
    ax.set_xlabel("Time (seconds)", fontsize=11)
    ax.set_ylabel("Temperature (°C)", fontsize=11)
    ax.set_title("Overflow Prediction Lead Time", fontweight='bold', fontsize=12)
    ax.legend(fontsize=9, loc='lower right')
    ax.grid(True, alpha=0.3)
    save_figure('layer3_overflow_zoom.png')


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    # All three parts draw from this one stream, so their order matters.
    np.random.seed(42)
    layer1()
    layer2()
    layer3()


if __name__ == '__main__':
    main()
