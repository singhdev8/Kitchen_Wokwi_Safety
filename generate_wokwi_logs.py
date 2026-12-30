"""Write one serial log per scenario, including edge cases such as sensor noise.

The files use the firmware's format: time|temp|gas|presence|scenario|phase|status
Running this replaces the existing files of the same name in wokwi_sim/.
"""
import os

import numpy as np

from common import WOKWI_DIR


def noise(scale):
    return np.random.randn() * scale


def write_log(name, scenario, seconds, reading):
    """`reading(t)` returns temperature, gas, presence and phase."""
    with open(os.path.join(WOKWI_DIR, f'serial_{name}.txt'), 'w') as f:
        for t in range(1, seconds + 1):
            temp, gas, presence, phase = reading(t)
            pir = 'YES' if presence else 'NO'
            f.write(f"{t}|{temp:.1f}|{gas:.0f}|{pir}|{scenario}|{phase}|SAFE\n")
    print(f"  serial_{name}.txt")


def false_alarm(t):
    temp = 70 + 15 * np.sin(t / 30) + noise(1.5)
    gas = 320 + 20 * np.sin(t / 25) + noise(5)
    return temp, gas, True, 'Normal' if t < 150 else 'Cooling'


def sensor_noise(t):
    temp = 65 + noise(8)
    gas = 300 + noise(30)
    if np.random.rand() < 0.05:
        temp += np.random.randint(15, 35)
    if np.random.rand() < 0.05:
        gas += np.random.randint(80, 150)
    return temp, max(gas, 0), True, 'Steady' if 50 < t < 150 else 'Ramping'


def person_returns(t):
    temp = 55 + 10 * np.sin(t / 40) + noise(2)
    gas = 310 + 10 * np.sin(t / 30)
    if t < 60:
        return temp, gas, True, 'Cooking'
    if t < 140:
        return temp, gas, False, 'Unattended'
    return temp, gas, True, 'Returned'


def partial_flameout(t):
    if t < 70:
        temp, gas, phase = 80 - 0.05 * t, 300, 'Normal'
    elif t < 120:
        temp, gas, phase = 76 - 0.55 * (t - 70), 300 + 2 * (t - 70), 'Flame Decreasing'
    elif t < 150:
        temp, gas, phase = 48 + 0.4 * (t - 120), 390, 'Flame Out'
    else:
        temp, gas, phase = 60 - 0.45 * (t - 150), 390 + 1.5 * (t - 150), 'Gas Accumulating'
    return temp + noise(1), gas + noise(5), True, phase


def flameout(t):
    if t < 90:
        temp, gas, phase = 35 + 45 * (1 - np.exp(-t / 40)), 300, 'Heating'
    elif t < 160:
        temp, gas, phase = 78 - 0.6 * (t - 90), 300 + 2.2 * (t - 90), 'Flame Out'
    else:
        temp, gas, phase = 35 + 8 * np.exp(-(t - 160) / 40), 450 + 1.2 * (t - 160), 'Gas Leak'
    return temp + noise(1.2), gas + noise(6), True, phase


def timeout(t):
    temp = 45 + 25 * (1 - np.exp(-t / 80)) + noise(1.5)
    gas = 315 + 10 * np.sin(t / 40) + noise(5)
    present = t < 70
    return temp, gas, present, 'Present' if present else 'Unattended'


def normal(t):
    temp = 35 + 45 * (1 - np.exp(-t / 60)) + noise(1.5)
    gas = 300 + 15 * np.sin(t / 35) + noise(4)
    return temp, gas, np.random.rand() > 0.15, 'Heating' if t < 60 else 'Steady'


def boilover(t):
    temp = 30 + 70 * (1 - np.exp(-t / 25)) + noise(2)
    gas = 310 + 15 * np.sin(t / 20) + noise(3)
    phase = 'Heating' if t < 40 else 'Approaching Boil' if t < 100 else 'Boiling Over'
    return temp, gas, True, phase


def gas_leak(t):
    temp = 28 + noise(2) + 5 * np.sin(t / 150)
    if t < 100:
        gas = 200 + 0.3 * t + noise(10)
    elif t < 200:
        gas = 230 + 1.2 * (t - 100) + noise(15)
    else:
        gas = 350 + 2.5 * (t - 200) + noise(20)
    presence = np.random.rand() > (0.4 if t < 150 else 0.7)
    return temp, gas, presence, 'Gas Building' if t < 150 else 'Dangerous Level'


def main():
    write_log('falsealarm', 'Normal Cooking', 200, false_alarm)
    write_log('sensornoise', 'Normal Cooking', 200, sensor_noise)
    write_log('returnuser', 'Timeout Risk', 200, person_returns)
    write_log('partialflameout', 'Flame-out', 200, partial_flameout)
    write_log('flameout', 'Flame-out', 250, flameout)
    write_log('timeout', 'Timeout Risk', 300, timeout)
    write_log('normal', 'Normal Cooking', 200, normal)
    write_log('boilover', 'Milk Boilover', 200, boilover)
    write_log('gasleak', 'Gas Leak', 300, gas_leak)


if __name__ == '__main__':
    main()
