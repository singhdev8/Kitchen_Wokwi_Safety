# Smart Kitchen Safety System

Code for the paper *Smart Kitchen Safety System: Hybrid Rule-Based and Machine Learning Approach with Predictive Hazard Detection*.

It detects gas leaks, milk boil-overs, flame-outs and stoves left unattended, using temperature, gas and motion readings. All data is simulated. An ESP32 version of the rules runs in the [Wokwi](https://wokwi.com) simulator.

**Try it: https://smart-kitchen-safety.onrender.com**

[![The web demo during a milk boil-over](docs/web-demo.gif)](https://smart-kitchen-safety.onrender.com)

## Web demo

The `web` folder holds a simulation of the whole system: the stove, the Wokwi circuit and all three layers. It runs the trained Random Forest itself in the browser, not a recording. Pick a milk boil-over, gas leak, unattended stove or flame-out, or work the burner yourself.

It is online at https://smart-kitchen-safety.onrender.com. To run it on your own computer:

```bash
cd web
python -m http.server 8000
```

Then open http://localhost:8000. There is nothing to build.

- **Two sources of readings**: full-length runs like the Python ones, or the short script inside `wokwi_sim.ino`.
- **Inside the model**: the nine features, the votes of all 100 trees, and the path through any one of them.
- **The maths**: the line fit, the forecast and the averages, with the current numbers filled in.
- **100 runs at once**: how early the classifier warns across 100 random kitchens.

After retraining, run `python web/export_model.py` to update the demo's model. `npm test` in `web` checks that the JavaScript still agrees with scikit-learn.

## Three layers

1. **Rules** switch off the stove when a reading crosses a limit.
2. **A Random Forest** looks at the last 30 seconds and names the hazard, often before a rule fires. It raises an alert only above 80% confidence.
3. **A linear forecast** estimates the temperature 60 seconds ahead to warn of a boil-over.

![Temperature forecast and actual temperature during a boil-over](outputs/layer3_overflow_zoom.png)

The rules run in the ESP32 firmware. The classifier and the forecast run in Python.

## Results

| | |
|---|---|
| Test accuracy | 97.21% (95% CI 95.88 to 98.24%) |
| 5-fold cross-validation | 96.66% ± 0.48% |
| Gas leak alert before the rule | 150 s on average (69 to 285 s, 30 of 30 trials) |
| Boil-over alert before the rule | 43 s on average (16 to 84 s, 30 of 30 trials) |
| Forecast before reaching 100 °C | 98 s on average (30 of 30 trials) |

Runs are never split between training and test data, so neighbouring windows from one run can't leak across.

Other classifiers on the same split:

| Model | Accuracy | Macro-F1 |
|---|---|---|
| Random Forest | 97.21% | 97.66% |
| SVM (RBF) | 98.47% | 98.88% |
| XGBoost | 98.33% | 98.44% |
| LightGBM | 98.26% | 98.52% |
| MLP | 98.25% | 98.65% |

With added sensor noise, drift and dropouts, the Random Forest falls to 94.12% (mild), 84.68% (moderate) and 73.92% (severe). Full tables are in `outputs/`.

## Running it

```bash
pip install -r requirements.txt
python train.py
```

This builds the dataset, trains the model and draws the figures. Expect several minutes, mostly for the SVM. Results can differ slightly from the table with other library versions.

| Script | What it does |
|---|---|
| `train.py` | Dataset, training, model comparison, main figures |
| `pipeline.py` | Adds new simulator logs and retrains |
| `bridge.py` | Compares the rules and the classifier on one log |
| `threshold_selection.py` | Chooses the 80% confidence limit |
| `evaluate_gas_leak_leadtimes.py` | Gas leak lead times |
| `boilover_leadtime_evaluation.py` | Boil-over lead times |
| `layer3_forecast_comparison.py` | Linear forecast against AR(1), Holt and ARIMA |
| `robustness_sweep.py` | Accuracy with noisy sensors |
| `generate_wokwi_logs.py`, `generate_augmented_logs.py` | Create extra logs in the firmware's format |
| `common.py` | Generators, features and rules shared by the scripts |
| `web/export_model.py` | Exports the trained model for the web demo |

To run the firmware, install `arduino-cli` (with the ESP32 core and the LiquidCrystal I2C library) and `wokwi-cli`:

```bash
cd wokwi_sim
arduino-cli compile --fqbn esp32:esp32:esp32 --output-dir build .
wokwi-cli --serial-log-file serial_output.txt --timeout 120000 .
```

Choose the scenario at the top of `wokwi_sim.ino`, or set `DEMO_MODE` to cycle through all five.

## Limits

- Nothing here has been tested with real sensors or a real stove.
- The lead times come from the same generators as the training data, with new random seeds. Leaks that behave differently may give other results.
- On the firmware's own gas leak log (`serial_output.txt`), the classifier stays below 80% confidence, so only the rule fires.
- The firmware generates its readings in code instead of reading the sensors in the circuit. It also uses a lower gas limit (350 ppm instead of 400) and a shorter timeout (90 s instead of 45 min), to keep simulations short.
