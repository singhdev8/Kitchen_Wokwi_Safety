"""Add new simulator logs to the dataset and retrain the classifier.

Put new serial_*.txt files in wokwi_sim/ and run this script. Files that
are already in wokwi_logs.csv are skipped.
"""
import os
import sys

import joblib
import numpy as np
import pandas as pd

import bridge
from common import (BOILOVER, CLASS_NAMES, COMBINED_CSV, FEATURE_COLS, FLAME_OUT, GAS_LEAK,
                    MODEL_PATH, NORMAL, SYNTHETIC_CSV, TIMEOUT, WINDOW, WOKWI_CSV, WOKWI_DIR,
                    cross_validate, grouped_folds, make_forest, read_log, window_features)

# Log file name prefix and the class it belongs to
LABELS = {
    'serial_normal': NORMAL,
    'serial_nearboil': NORMAL,
    'serial_hotbutsafe': NORMAL,
    'serial_falsealarm': NORMAL,
    'serial_sensornoise': NORMAL,
    'serial_mixed1': NORMAL,
    'serial_boilover': BOILOVER,
    'serial_output': GAS_LEAK,
    'serial_gasleak': GAS_LEAK,
    'serial_slowgas': GAS_LEAK,
    'serial_chaotic': GAS_LEAK,
    'serial_timeout': TIMEOUT,
    'serial_returnuser': TIMEOUT,
    'serial_flameout': FLAME_OUT,
    'serial_partialflameout': FLAME_OUT,
}


def load_log(name, label):
    readings = read_log(os.path.join(WOKWI_DIR, name))
    if len(readings) <= WINDOW:
        return None
    columns = [np.array([r[key] for r in readings])
               for key in ('time', 'temp', 'gas', 'presence')]
    frame = pd.DataFrame(window_features(*columns), columns=FEATURE_COLS)
    frame['label'] = label
    frame['class_name'] = CLASS_NAMES[label]
    frame['source'] = name
    return frame


def add_new_logs():
    logs = pd.read_csv(WOKWI_CSV) if os.path.exists(WOKWI_CSV) else pd.DataFrame()
    known = set(logs['source']) if len(logs) else set()
    added = []
    for name in sorted(os.listdir(WOKWI_DIR)):
        if not (name.startswith('serial_') and name.endswith('.txt')) or name in known:
            continue
        label = next((v for prefix, v in LABELS.items() if name.startswith(prefix)), None)
        if label is None:
            print(f"  {name}: unknown scenario, add it to LABELS")
            continue
        frame = load_log(name, label)
        if frame is None:
            print(f"  {name}: needs more than {WINDOW} readings, skipped")
            continue
        print(f"  {name}: {len(frame)} samples, {CLASS_NAMES[label]}")
        added.append(frame)

    if added:
        logs = pd.concat([logs, *added], ignore_index=True)
        logs.to_csv(WOKWI_CSV, index=False)
    print(f"  {len(added)} new files, {len(logs)} simulator samples in total")
    return logs


def main():
    if not os.path.exists(SYNTHETIC_CSV):
        sys.exit("data/synthetic.csv not found. Run train.py first.")

    print("Reading simulator logs")
    logs = add_new_logs()
    synthetic = pd.read_csv(SYNTHETIC_CSV, float_precision='round_trip')
    data = pd.concat([synthetic, logs], ignore_index=True)
    data.to_csv(COMBINED_CSV, index=False)

    print("\nRetraining")
    X, y = data[FEATURE_COLS].values, data['label'].values
    folds = grouped_folds(X, y, data['source'].values)
    train, test = folds[0]
    clf = make_forest().fit(X[train], y[train])
    cv = cross_validate(X, y, folds)
    print(f"  samples             : {len(data)}")
    print(f"  training accuracy   : {clf.score(X[train], y[train]) * 100:.2f}%")
    print(f"  test accuracy       : {clf.score(X[test], y[test]) * 100:.2f}%")
    print(f"  5-fold CV accuracy  : {cv.mean():.2f}% +/- {cv.std():.2f}%")
    joblib.dump(clf, MODEL_PATH)

    print()
    bridge.main()


if __name__ == '__main__':
    main()
