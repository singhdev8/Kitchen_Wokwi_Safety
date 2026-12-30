"""Compare Layer 1 (rules) and Layer 2 (classifier) on one simulator log."""
import os
import sys

import joblib
import numpy as np

from common import (CLASS_NAMES, CONF_THRESH, MODEL_PATH, NORMAL, WINDOW, WOKWI_DIR,
                    classify, first_alert, read_log)

RULE_ALERTS = ('FIRED', 'LEAK', 'SHUTOFF', 'TIMEOUT', 'FLAME')

# Scenario names printed by the firmware and by the log generator
SCENARIO_CLASS = {
    'NORMAL': 0, 'NORMAL_COOKING': 0,
    'BOILOVER': 1, 'MILK_BOILOVER': 1,
    'GAS_LEAK': 2,
    'TIMEOUT': 3, 'TIMEOUT_RISK': 3,
    'FLAME_OUT': 4,
}


def main(path=os.path.join(WOKWI_DIR, 'serial_output.txt')):
    readings = read_log(path)
    if len(readings) < WINDOW:
        sys.exit(f"{path} has fewer than {WINDOW} readings.")

    columns = [np.array([r[key] for r in readings])
               for key in ('time', 'temp', 'gas', 'presence')]
    times, pred, conf = classify(joblib.load(MODEL_PATH), *columns)

    print(f"{os.path.basename(path)}: rules and classifier")
    print(f"{'Time':>6} {'Temp':>7} {'Gas':>7}  {'PIR':<3}  {'Rules':<14} {'Classifier':<15} {'Conf':>5}")
    agree = 0
    for r, p, c in zip(readings[WINDOW - 1:], pred, conf):
        rule_alert = any(word in r['status'] for word in RULE_ALERTS)
        sure = c >= CONF_THRESH
        agree += rule_alert == (sure and p != NORMAL)
        print(f"{int(r['time']):>5}s {r['temp']:>6.1f}C {r['gas']:>7.0f}  "
              f"{'yes' if r['presence'] else 'no':<3}  {r['status']:<14} "
              f"{CLASS_NAMES[p] if sure else 'uncertain':<15} {c:>4.0f}%")

    rule_t = next((int(r['time']) for r in readings
                   if any(word in r['status'] for word in RULE_ALERTS)), None)
    expected = SCENARIO_CLASS.get(readings[-1]['scenario'].upper().replace(' ', '_'), NORMAL)
    ml_t, ml_conf = first_alert(times, pred, conf, expected) if expected != NORMAL else (None, None)

    print()
    print("Rules: " + (f"fired at t={rule_t}s" if rule_t is not None else "did not fire"))
    if ml_t is not None:
        print(f"Classifier: {CLASS_NAMES[expected]} at t={ml_t}s ({ml_conf:.0f}% confidence)")
    else:
        print("Classifier: no confident alert for this scenario")
    if rule_t is not None and ml_t is not None:
        print(f"Lead time: {rule_t - ml_t}s")
    print(f"Agreement: {agree}/{len(pred)} readings")


if __name__ == '__main__':
    main(*sys.argv[1:2])
