#include <Wire.h>
#include <LiquidCrystal_I2C.h>

// Pins
#define RELAY_PIN  27
#define BUZZER_PIN 25

// Layer 1 limits
#define TEMP_BOILOVER   88.0
#define TEMP_RISE_RATE  0.25
#define GAS_LEAK_THRESH 350.0
#define TEMP_DROP_RATE  -0.5
#define TIMEOUT_LIMIT   90     // seconds; shortened from 45 min for the simulation

#define WINDOW        30       // readings used for the slopes
#define DEMO_SECONDS  160      // time per scenario in demo mode, long enough for the timeout rule

enum Scenario {
  NORMAL_COOKING,
  MILK_BOILOVER,
  GAS_LEAK,
  TIMEOUT_RISK,
  FLAME_OUT,
  SCENARIO_COUNT
};

const char* SCENARIO_NAMES[] = {
  "NORMAL_COOKING", "MILK_BOILOVER", "GAS_LEAK", "TIMEOUT_RISK", "FLAME_OUT"
};

// Scenario to run. Set DEMO_MODE to true to cycle through all five.
Scenario activeScenario = GAS_LEAK;
const bool DEMO_MODE = false;

LiquidCrystal_I2C lcd(0x27, 16, 2);

String currentScenario;
String currentPhase;
String lastStatus = "SAFE";

float temperature = 30;
float gasPpm = 150;
bool  presence = true;

float tempHistory[WINDOW];
float gasHistory[WINDOW];
int   historyIdx = 0;
int   historyCount = 0;

bool  shutoff = false;
int   absentSeconds = 0;
int   seconds = 0;
int   scenarioStart = 0;

float noise(float amp) {
  return random(-100, 100) / 100.0 * amp;
}

// Least-squares slope over the stored readings, oldest first.
float rollingSlope(const float* history) {
  if (historyCount < 2) return 0;
  int oldest = historyCount < WINDOW ? 0 : historyIdx;
  float sumX = 0, sumY = 0, sumXY = 0, sumX2 = 0;
  for (int i = 0; i < historyCount; i++) {
    float y = history[(oldest + i) % WINDOW];
    sumX  += i;
    sumY  += y;
    sumXY += i * y;
    sumX2 += i * i;
  }
  return (historyCount * sumXY - sumX * sumY) / (historyCount * sumX2 - sumX * sumX);
}

void startScenario(Scenario scenario) {
  activeScenario = scenario;
  scenarioStart = seconds;
  historyIdx = 0;
  historyCount = 0;
  absentSeconds = 0;
  shutoff = false;
  lastStatus = "SAFE";
  digitalWrite(RELAY_PIN, HIGH);
  digitalWrite(BUZZER_PIN, LOW);

  Serial.println("================================");
  Serial.print("Scenario: ");
  Serial.println(SCENARIO_NAMES[scenario]);
  Serial.println("================================");
}

// The scenarios are generated in code. The sensors in diagram.json are not read.
void generateReading() {
  int t = seconds - scenarioStart;

  switch (activeScenario) {

    case GAS_LEAK:
      currentScenario = "GAS_LEAK";

      if (t < 20) {
        currentPhase = "SAFE";
        gasPpm = 150 + noise(3);
      }
      else if (t < 40) {
        currentPhase = "FORMING";
        gasPpm = 150 + (t-20)*5 + noise(5);
      }
      else if (t < 55) {
        currentPhase = "ML_ZONE";
        gasPpm = 250 + (t-40)*6 + noise(6);
      }
      else if (t < 65) {
        currentPhase = "RULE_ZONE";
        gasPpm = 340 + (t-55)*5 + noise(8);
      }
      else {
        currentPhase = "TRIGGERED";
        gasPpm = 410 + noise(5);
      }

      temperature = 45 + noise(0.5);
      presence = true;
      break;

    case MILK_BOILOVER:
      currentScenario = "BOILOVER";

      if (t < 20) {
        currentPhase = "SAFE";
        temperature = 50 + t + noise(0.3);
      }
      else if (t < 40) {
        currentPhase = "FORMING";
        temperature = 70 + (t-20)*0.5 + noise(0.3);
      }
      else if (t < 55) {
        currentPhase = "ML_ZONE";
        temperature = 80 + (t-40)*0.4 + noise(0.3);
      }
      else if (t < 65) {
        currentPhase = "RULE_ZONE";
        temperature = 86 + (t-55)*0.3 + noise(0.3);
      }
      else {
        currentPhase = "TRIGGERED";
        temperature = 89 + (t-65)*0.35 + noise(0.3);
      }

      gasPpm = 250 + noise(5);
      presence = true;
      break;

    case TIMEOUT_RISK:
      currentScenario = "TIMEOUT";

      if (t < 30) {
        currentPhase = "COOKING";
        temperature = 55 + t*0.3 + noise(0.5);
        presence = true;
      }
      else if (t < 60) {
        currentPhase = "LEAVING";
        temperature = 65 + (t-30)*0.1 + noise(0.5);
        presence = (t % 10 < 8);
      }
      else {
        currentPhase = "UNATTENDED";
        temperature = 68 + (t-60)*0.05 + noise(0.5);
        presence = false;
      }

      gasPpm = 300 + 5*sin(t/10.0) + noise(5);
      break;

    case FLAME_OUT:
      currentScenario = "FLAME_OUT";

      if (t < 40) {
        currentPhase = "HEATING";
        temperature = 35 + 45*(1-exp(-t/20.0)) + noise(0.5);
        gasPpm = 300 + noise(5);
      }
      else if (t < 70) {
        currentPhase = "FLAME_DROP";
        temperature = 78 - 0.6*(t-40) + noise(0.5);
        gasPpm = 300 + 2.2*(t-40) + noise(5);
      }
      else {
        currentPhase = "GAS_LEAK";
        temperature = 45 + 10*exp(-(t-70)/30.0) + noise(0.5);
        gasPpm = 366 + 1.2*(t-70) + noise(6);
      }

      presence = true;
      break;

    case NORMAL_COOKING:
    default:
      currentScenario = "NORMAL";

      if (t < 30) {
        currentPhase = "HEATING";
        temperature = 30 + 40*(1-exp(-t/15.0)) + noise(0.5);
      }
      else {
        currentPhase = "STEADY";
        temperature = 65 + 5*sin(t/20.0) + noise(0.5);
      }

      gasPpm = 300 + 10*sin(t/15.0) + noise(5);
      presence = (t % 5 < 4);
      break;
  }
}

void triggerShutoff(const char* rule, const char* reason) {
  shutoff = true;
  lastStatus = reason;
  digitalWrite(RELAY_PIN, LOW);
  digitalWrite(BUZZER_PIN, HIGH);

  Serial.println(rule);
  Serial.println("================================");
  Serial.println("!!  SHUTOFF TRIGGERED  !!");
  Serial.print("    Reason : ");
  Serial.println(reason);
  Serial.print("    Time   : ");
  Serial.print(seconds);
  Serial.println("s");
  Serial.println("================================");

  lcd.clear();
  lcd.setCursor(0, 0);
  lcd.print("!! SHUTOFF !!");
  lcd.setCursor(0, 1);
  lcd.print(reason);
}

// time|temp|gas|presence|scenario|phase| with the status added by the caller
void printReading() {
  Serial.print(seconds);
  Serial.print("|");
  Serial.print(temperature, 1);
  Serial.print("|");
  Serial.print(gasPpm, 0);
  Serial.print("|");
  Serial.print(presence ? "YES" : "NO");
  Serial.print("|");
  Serial.print(currentScenario);
  Serial.print("|");
  Serial.print(currentPhase);
  Serial.print("|");
}

void updateDisplay() {
  lcd.clear();
  lcd.setCursor(0, 0);
  lcd.print("T:");
  lcd.print(temperature, 1);
  lcd.print(" G:");
  lcd.print((int)gasPpm);

  // The classifier does not run on the ESP32. "ML Warning" follows the
  // scripted phase and shows where an early alert would appear.
  lcd.setCursor(0, 1);
  if (currentPhase == "ML_ZONE")        lcd.print("ML Warning");
  else if (currentPhase == "RULE_ZONE") lcd.print("Rule Near");
  else if (currentPhase == "TRIGGERED") lcd.print("!! TRIGGERED !!");
  else                                  lcd.print("Status: SAFE");
}

void checkRules() {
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
}

void setup() {
  Serial.begin(115200);
  randomSeed(analogRead(0));
  pinMode(RELAY_PIN, OUTPUT);
  pinMode(BUZZER_PIN, OUTPUT);

  lcd.init();
  lcd.backlight();
  lcd.setCursor(0, 0);
  lcd.print("Kitchen Safety");
  lcd.setCursor(0, 1);
  lcd.print("System Ready");

  startScenario(DEMO_MODE ? NORMAL_COOKING : activeScenario);
  Serial.println("Time|Temp|Gas|Presence|Scenario|Phase|Status");
  delay(2000);
}

void loop() {
  seconds++;
  if (DEMO_MODE && seconds - scenarioStart > DEMO_SECONDS) {
    startScenario((Scenario)((activeScenario + 1) % SCENARIO_COUNT));
  }

  if (shutoff) {
    printReading();
    Serial.println(lastStatus);
  } else {
    generateReading();
    tempHistory[historyIdx] = temperature;
    gasHistory[historyIdx] = gasPpm;
    historyIdx = (historyIdx + 1) % WINDOW;
    if (historyCount < WINDOW) historyCount++;

    printReading();
    updateDisplay();
    checkRules();
  }
  delay(1000);
}
