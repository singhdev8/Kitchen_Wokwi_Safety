"""Write numbered serial logs (serial_gasleak_001.txt, ...) with random parameters.

These add variety to the training data. Running this replaces the existing
numbered files in wokwi_sim/.
"""
import os

import numpy as np

from common import WOKWI_DIR


def noise(scale):
    return np.random.randn() * scale


def between(low, high):
    return np.random.uniform(low, high)


# Each function yields temperature, gas, presence and phase, one per second.

def gas_leak():
    ambient = between(22, 35)
    gas_start = between(80, 200)
    leak_rate = between(0.5, 2.5)
    seconds = np.random.randint(250, 500)
    presence_prob = between(0.2, 0.9)
    building = np.random.randint(40, 120)
    dangerous = building + np.random.randint(30, 150)
    temp_noise = between(0.5, 2.0)

    for t in range(1, seconds + 1):
        temp = ambient + 0.01 * t * between(-0.5, 0.5) + 3 * np.sin(t / 50) + noise(temp_noise)
        # The leak speeds up in three steps.
        if t < building:
            gas, phase = gas_start + leak_rate * t * 0.6 + noise(8), 'Gas Building'
        elif t < dangerous:
            gas, phase = gas_start + leak_rate * t * 0.9 + noise(12), 'Gas Building'
        else:
            gas, phase = gas_start + leak_rate * t * 1.3 + noise(18), 'Dangerous Level'
        yield temp, min(800, max(10, gas)), np.random.rand() < presence_prob, phase


def normal_cooking():
    ambient = between(20, 28)
    final_temp = between(60, 80)
    heat_time = np.random.randint(60, 180)
    seconds = heat_time + np.random.randint(60, 200)
    gas_base = between(280, 330)
    gas_amp = between(5, 20)

    for t in range(1, seconds + 1):
        if t < heat_time:
            temp = ambient + (final_temp - ambient) * (1 - np.exp(-t / (heat_time / 3)))
        else:
            temp = final_temp + noise(2)
        temp += noise(1.5)
        gas = gas_base + gas_amp * np.sin(t / between(20, 50)) + noise(8)
        yield temp, gas, np.random.rand() > 0.15, 'Heating' if t < heat_time else 'Steady'


def milk_boilover():
    ambient = between(22, 28)
    seconds = np.random.randint(150, 350)
    gas_base = between(300, 330)
    gas_amp = between(5, 15)

    for t in range(1, seconds + 1):
        temp = ambient + 70 * (1 - np.exp(-t / 20)) + noise(2)
        gas = gas_base + gas_amp * np.sin(t / 25) + noise(4)
        phase = 'Heating' if temp < 75 else 'Approaching Boil' if temp < 88 else 'Boiling Over'
        yield temp, gas, True, phase


def timeout_risk():
    ambient = between(22, 28)
    final_temp = between(55, 70)
    heat_time = np.random.randint(40, 120)
    leave_time = heat_time + np.random.randint(20, 100)
    seconds = leave_time + np.random.randint(50, 200)

    for t in range(1, seconds + 1):
        if t < heat_time:
            temp = ambient + (final_temp - ambient) * (1 - np.exp(-t / 20))
        else:
            temp = final_temp + noise(2)
        temp += noise(1.5)
        gas = 300 + 15 * np.sin(t / 30) + noise(5)
        present = t < leave_time
        yield temp, gas, present, 'Present' if present else 'Unattended'


def flame_out():
    ambient = between(22, 28)
    peak = between(70, 85)
    rise_time = np.random.randint(60, 150)
    drop_time = np.random.randint(30, 90)
    seconds = rise_time + drop_time + np.random.randint(20, 80)
    gas_rate = between(1.0, 3.0)

    for t in range(1, seconds + 1):
        since_out = t - rise_time
        if t < rise_time:
            temp = ambient + (peak - ambient) * (1 - np.exp(-t / 30))
            gas = 300 + noise(5)
            phase = 'Heating'
        elif since_out < drop_time:
            temp = peak - (peak - ambient) * (1 - np.exp(-since_out / 20))
            gas = 300 + gas_rate * since_out + noise(8)
            phase = 'Flame Out'
        else:
            temp = ambient + noise(2)
            gas = 350 + gas_rate * drop_time + 1.2 * (since_out - drop_time) + noise(10)
            phase = 'Gas Leak'
        yield temp, gas, True, phase


# file name, scenario name in the log, generator, number of files
SCENARIOS = [
    ('gasleak', 'GAS_LEAK', gas_leak, 25),
    ('normal', 'NORMAL_COOKING', normal_cooking, 5),
    ('boilover', 'BOILOVER', milk_boilover, 10),
    ('timeout', 'TIMEOUT_RISK', timeout_risk, 2),
    ('flameout', 'FLAME_OUT', flame_out, 10),
]


def main():
    for name, scenario, generate, count in SCENARIOS:
        for run in range(1, count + 1):
            path = os.path.join(WOKWI_DIR, f'serial_{name}_{run:03d}.txt')
            with open(path, 'w') as f:
                for t, (temp, gas, presence, phase) in enumerate(generate(), 1):
                    pir = 'YES' if presence else 'NO'
                    f.write(f"{t}|{temp:.1f}|{gas:.0f}|{pir}|{scenario}|{phase}|SAFE\n")
        print(f"  serial_{name}: {count} files")


if __name__ == '__main__':
    main()
