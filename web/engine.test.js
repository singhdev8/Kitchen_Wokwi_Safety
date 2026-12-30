// Run with: npm test   (from the web folder, Node 20 or newer)

import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import { test } from 'node:test';
import { Forest, LIMITS, NORMAL, fitLine, forecastAt, windowFeatures, WINDOW } from './brain.js';
import { SCENARIOS, makeRun } from './scenarios.js';
import { RULE_LINES, SAFE_LINE, SOURCES } from './source.js';

const read = path => readFileSync(new URL(path, import.meta.url), 'utf8').replaceAll('\r\n', '\n');
const forest = new Forest(JSON.parse(read('model.json')));
const parity = JSON.parse(read('parity.json'));
const runs = (key, count, source) => Array.from({ length: count }, (_, k) => makeRun(forest, key, k + 1, source));

test('features and probabilities match scikit-learn', () => {
  for (const c of parity.cases) {
    const run = { t: c.temp.map((_, i) => i), temp: c.temp, gas: c.gas, presence: c.presence };
    c.features.forEach((expected, k) => {
      const x = windowFeatures(run, WINDOW - 1 + k * parity.step);
      x.forEach((v, j) => assert.ok(Math.abs(v - expected[j]) < 1e-5, `${c.name}, feature ${j}`));
      forest.predict(x).probs.forEach((p, j) => assert.ok(Math.abs(p - c.probabilities[k][j]) < 1e-5, `${c.name}, class ${j}`));
    });
  }
});

test('the line fit and the forecast are exact on a straight line', () => {
  const temp = Array.from({ length: 40 }, (_, i) => 20 + 0.5 * i);
  assert.ok(Math.abs(fitLine(temp).slope - 0.5) < 1e-9);
  // Fitted to readings 5 to 34, read 90 steps on: reading 95.
  assert.ok(Math.abs(forecastAt({ temp }, 35).value - (20 + 0.5 * 95)) < 1e-9);
});

test('normal cooking never trips a rule', () => {
  for (const source of ['full', 'firmware']) {
    for (const run of runs('normal', 20, source)) assert.equal(run.events.rule, null);
  }
});

test('the firmware script fires the expected rules', () => {
  for (const [key, rule] of [['boilover', 1], ['gasleak', 2], ['timeout', 3], ['flameout', 2]]) {
    for (const run of runs(key, 5, 'firmware')) assert.equal(run.rule[run.events.rule], rule, key);
  }
});

test('the first alert in a hazard run names the right hazard', () => {
  for (const key of ['boilover', 'gasleak', 'timeout', 'flameout']) {
    const right = runs(key, 20).filter(r => r.events.alert !== null && r.cls[r.events.alert] === SCENARIOS[key].cls);
    assert.ok(right.length >= 18, `${key}: ${right.length} of 20`);
  }
});

test('the code shown on the page matches the repository', { skip: !existsSync(new URL('../common.py', import.meta.url)) }, () => {
  for (const s of SOURCES) assert.ok(read(`../${s.file}`).includes(s.text), s.tab);
  const lines = SOURCES[0].text.split('\n');
  for (const n of RULE_LINES) assert.match(lines[n], /if \(/);
  assert.match(lines[SAFE_LINE], /else \{/);
  const ino = read('../wokwi_sim/wokwi_sim.ino');
  assert.match(ino, new RegExp(`GAS_LEAK_THRESH ${LIMITS.firmware.gas}\\.0`));
  assert.match(ino, new RegExp(`TIMEOUT_LIMIT +${LIMITS.firmware.timeout}\\b`));
  assert.equal(NORMAL, 0);
});
