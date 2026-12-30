"""Export the trained Random Forest for the web demo.

Writes web/model.json, which the browser reads, and web/parity.json, which
engine.test.js uses to check that the JavaScript gives the same answers as
scikit-learn. Run it again after retraining:

    python web/export_model.py
"""
import json
import os
import sys

import joblib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from common import (CLASS_NAMES, FEATURE_COLS, GENERATORS, MODEL_PATH, WINDOW,  # noqa: E402
                    window_features)


def export_tree(tree):
    """One tree as flat lists. A leaf has feature -1 and points to its row in `leaf`."""
    leaves, left = [], []
    for node in range(tree.node_count):
        if tree.feature[node] < 0:
            share = tree.value[node][0]
            left.append(len(leaves))
            leaves.append([round(float(p), 6) for p in share / share.sum()])
        else:
            left.append(int(tree.children_left[node]))
    return {'feature': [max(-1, int(f)) for f in tree.feature],
            'limit': [float(v) if f >= 0 else 0 for f, v in zip(tree.feature, tree.threshold)],
            'left': left,
            'right': [max(0, int(n)) for n in tree.children_right],
            'leaf': leaves}


def parity_cases(clf, seconds=120):
    """Short runs with the features and probabilities scikit-learn gives for them."""
    cases = []
    for label, generate in enumerate(GENERATORS):
        t, temp, gas, presence = generate(np.random.default_rng(42 + label))
        temp, gas = np.round(temp[:seconds], 3), np.round(gas[:seconds], 3)
        presence = np.asarray(presence[:seconds], dtype=float)
        rows = window_features(t[:seconds], temp, gas, presence, include_current=True)
        cases.append({'name': CLASS_NAMES[label],
                      'temp': temp.tolist(), 'gas': gas.tolist(),
                      'presence': presence.astype(int).tolist(),
                      'features': rows[::10].round(6).tolist(),
                      'probabilities': clf.predict_proba(rows)[::10].round(6).tolist()})
    return cases


def write(name, data):
    path = os.path.join(HERE, name)
    with open(path, 'w') as f:
        json.dump(data, f, separators=(',', ':'))
    print(f"{name}: {os.path.getsize(path) / 1024:.0f} KB")


def main():
    clf = joblib.load(MODEL_PATH)
    write('model.json', {'classes': CLASS_NAMES, 'features': FEATURE_COLS, 'window': WINDOW,
                         'importance': clf.feature_importances_.round(4).tolist(),
                         'trees': [export_tree(e.tree_) for e in clf.estimators_]})
    write('parity.json', {'step': 10, 'cases': parity_cases(clf)})


if __name__ == '__main__':
    main()
