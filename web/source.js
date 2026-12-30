// Extracts shown on the page. engine.test.js checks that they still match the real files.

export const SOURCES = [
  { id: 'rules', tab: 'Rules', file: 'wokwi_sim/wokwi_sim.ino', text: `void checkRules() {
  float tempRate = rollingSlope(tempHistory);
  float gasRate  = rollingSlope(gasHistory);
  absentSeconds = (!presence && gasPpm > 200) ? absentSeconds + 1 : 0;

  if (temperature >= TEMP_BOILOVER && tempRate >= TEMP_RISE_RATE && gasPpm > 200) {
    triggerShutoff("RULE1_FIRED", "OVERFLOW RISK");
  } else if (gasPpm >= GAS_LEAK_THRESH && temperature < 80.0) {
    triggerShutoff("RULE2_FIRED", "GAS LEAK");
  } else if (absentSeconds >= TIMEOUT_LIMIT) {
    triggerShutoff("RULE3_FIRED", "TIMEOUT");
  } else if (tempRate < TEMP_DROP_RATE && gasRate > 0.5 && gasPpm > 300) {
    triggerShutoff("RULE4_FIRED", "FLAME-OUT");
  } else {
    Serial.println("SAFE");
  }
}` },
  { id: 'features', tab: 'Features', file: 'common.py', text: `        window = slice(i - WINDOW + shift, i + shift)
        w_temp, w_gas, w_pres = temp[window], gas[window], presence[window]
        rows.append([
            np.mean(w_temp), np.mean(w_gas),
            np.polyfit(x, w_temp, 1)[0], np.polyfit(x, w_gas, 1)[0],
            np.max(w_temp), np.mean(w_pres),
            np.std(w_temp), np.std(w_gas),
            min(t[i] / 1200.0, 1.0),
        ])` },
  { id: 'model', tab: 'Forest', file: 'common.py', text: `def make_forest():
    return RandomForestClassifier(n_estimators=100, max_depth=6, min_samples_leaf=10,
                                  class_weight='balanced', random_state=42)` },
  { id: 'forecast', tab: 'Forecast', file: 'train.py', text: `        slope, intercept = np.polyfit(np.arange(PRED_WINDOW), temp[i - PRED_WINDOW:i], 1)
        forecast[i] = slope * (PRED_WINDOW + HORIZON) + intercept
        burn[i] = burn[i - 1] + 1 if temp[i] > BURN_THRESH else 0
        alone = presence[i] == 0 and gas[i] > 200 and temp[i] < 98
        unattended = unattended + 1 if alone else 0
        p_forget[i] = 1 - np.exp(-K_FORGET * unattended)` },
];
/** Line of checkRules() that tests each rule, and the line of the final else. */
export const RULE_LINES = [5, 7, 9, 11];
export const SAFE_LINE = 13;
