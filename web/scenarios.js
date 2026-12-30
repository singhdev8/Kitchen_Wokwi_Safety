// Where the readings come from: the generators in common.py and
// generate_augmented_logs.py, the script inside wokwi_sim.ino, and a stove you control.

import { LIMITS, addReading, emptyRun, findEvents } from './brain.js';

/** Seeded random numbers, so a run can be replayed. */
export function makeRandom(seed) {
  let a = seed >>> 0, spare = null;
  const next = () => {
    a = (a + 0x6D2B79F5) >>> 0;
    let v = Math.imul(a ^ (a >>> 15), 1 | a);
    v = (v + Math.imul(v ^ (v >>> 7), 61 | v)) ^ v;
    return ((v ^ (v >>> 14)) >>> 0) / 4294967296;
  };
  const normal = () => {
    if (spare !== null) { const s = spare; spare = null; return s; }
    const r = Math.sqrt(-2 * Math.log(1 - next())), angle = 2 * Math.PI * next();
    spare = r * Math.sin(angle);
    return r * Math.cos(angle);
  };
  return {
    uniform: (low, high) => low + (high - low) * next(),
    int: (low, high) => Math.floor(low + (high - low) * next()),
    chance: p => next() < p,
    normal,
  };
}

const { exp, sin, max } = Math;

// ---------- full-length runs ----------

function normalCooking(r) {
  const ambient = r.uniform(20, 30), tau = r.uniform(250, 550), rise = r.uniform(45, 70);
  const noise = r.uniform(1, 4), gasBase = r.uniform(270, 330), gasAmp = r.uniform(5, 30);
  const seconds = r.int(800, 1500), period = r.uniform(40, 90);
  const drift0 = r.uniform(-20, 20), drift1 = r.uniform(-20, 20);
  return { seconds, flameOff: Infinity, at: t => ({
    temp: rise * (1 - exp(-t / tau)) + ambient + r.normal() * noise,
    gas: gasBase + gasAmp * sin(t / period) + r.normal() * 8 + drift0 + (drift1 - drift0) * t / (seconds - 1),
    presence: r.chance(0.85) ? 1 : 0,
  }) };
}

function milkBoilover(r) {
  const ambient = 25 + r.uniform(-3, 3), tau = r.uniform(30, 55), rise = r.uniform(65, 85);
  const noise = r.uniform(1, 4), gasBase = r.uniform(300, 320), gasAmp = r.uniform(5, 15);
  const seconds = r.int(400, 700), period = r.uniform(20, 40);
  return { seconds, flameOff: Infinity, at: t => ({
    temp: rise * (1 - exp(-t / tau)) + ambient + r.normal() * noise,
    gas: gasBase + gasAmp * sin(t / period),
    presence: 1,
  }) };
}

function gasLeak(r) {
  const ambient = r.uniform(40, 50), start = r.uniform(50, 200), rate = r.uniform(0.8, 2.5);
  return { seconds: r.int(200, 500), flameOff: 0, at: t => ({
    temp: ambient + 0.01 * t + 3 * sin(t / 50) + r.normal() * 1.5,
    gas: max(0, start + rate * t + r.normal() * 8),
    presence: r.chance(0.85) ? 1 : 0,
  }) };
}

function leftUnattended(r) {
  const ambient = r.uniform(24, 28), tau = r.uniform(250, 400), rise = r.uniform(40, 60);
  const noise = r.uniform(1, 4), gasBase = r.uniform(300, 320), gasAmp = r.uniform(8, 20);
  const leave = r.int(400, 800), seconds = r.int(1200, 2200), period = r.uniform(50, 70);
  const flips = new Map();                     // the motion sensor gets about 20 readings wrong
  for (let i = 0; i < 20; i++) { const t = r.int(0, seconds); flips.set(t, !flips.get(t)); }
  return { seconds, leave, flameOff: Infinity, at: t => {
    const present = t < leave;
    return {
      temp: rise * (1 - exp(-t / tau)) + ambient + r.normal() * noise,
      gas: max(200, gasBase + gasAmp * sin(t / period) + r.normal() * 10),
      presence: present !== !!flips.get(t) ? 1 : 0,
    };
  } };
}

// From generate_augmented_logs.py. gen_flame_out() in common.py is not used
// here because its temperature jumps when the flame goes out.
function flameOut(r) {
  const ambient = r.uniform(22, 28), peak = r.uniform(70, 85);
  const riseTime = r.int(60, 150), dropTime = r.int(30, 90), rate = r.uniform(1, 3);
  return { seconds: riseTime + dropTime + r.int(20, 80), flameOff: riseTime, at: t => {
    const since = t - riseTime;
    if (since < 0) {
      return { temp: ambient + (peak - ambient) * (1 - exp(-t / 30)) + r.normal() * 1.5,
               gas: 300 + r.normal() * 5, presence: 1 };
    }
    if (since < dropTime) {
      return { temp: peak - (peak - ambient) * (1 - exp(-since / 20)) + r.normal() * 1.5,
               gas: 300 + rate * since + r.normal() * 8, presence: 1 };
    }
    return { temp: ambient + r.normal() * 2,
             gas: 350 + rate * dropTime + 1.2 * (since - dropTime) + r.normal() * 10, presence: 1 };
  } };
}

// ---------- the script in generateReading(), wokwi_sim.ino ----------

const FIRMWARE = {
  boilover: { flameOff: Infinity, at: (t, n) => ({
    temp: t < 20 ? 50 + t : t < 40 ? 70 + (t - 20) * 0.5 : t < 55 ? 80 + (t - 40) * 0.4
        : t < 65 ? 86 + (t - 55) * 0.3 : 89 + (t - 65) * 0.35, tn: 0.3,
    gas: 250 + n(5), presence: 1 }) },
  gasleak: { flameOff: 0, at: (t, n) => ({
    temp: 45, tn: 0.5, presence: 1,
    gas: t < 20 ? 150 + n(3) : t < 40 ? 150 + (t - 20) * 5 + n(5) : t < 55 ? 250 + (t - 40) * 6 + n(6)
       : t < 65 ? 340 + (t - 55) * 5 + n(8) : 410 + n(5) }) },
  timeout: { flameOff: Infinity, leave: 60, at: (t, n) => ({
    temp: t < 30 ? 55 + t * 0.3 : t < 60 ? 65 + (t - 30) * 0.1 : 68 + (t - 60) * 0.05, tn: 0.5,
    gas: 300 + 5 * sin(t / 10) + n(5),
    presence: t < 30 ? 1 : t < 60 ? +(t % 10 < 8) : 0 }) },
  flameout: { flameOff: 40, at: (t, n) => ({
    temp: t < 40 ? 35 + 45 * (1 - exp(-t / 20)) : t < 70 ? 78 - 0.6 * (t - 40) : 45 + 10 * exp(-(t - 70) / 30), tn: 0.5,
    gas: t < 40 ? 300 + n(5) : t < 70 ? 300 + 2.2 * (t - 40) + n(5) : 366 + 1.2 * (t - 70) + n(6),
    presence: 1 }) },
  normal: { flameOff: Infinity, at: (t, n) => ({
    temp: t < 30 ? 30 + 40 * (1 - exp(-t / 15)) : 65 + 5 * sin(t / 20), tn: 0.5,
    gas: 300 + 10 * sin(t / 15) + n(5), presence: +(t % 5 < 4) }) },
};

export const SCENARIOS = {
  boilover: { name: 'Milk boil-over', cls: 1, generate: milkBoilover,   seed: 7, speed: 5 },
  gasleak:  { name: 'Gas leak',       cls: 2, generate: gasLeak,        seed: 7, speed: 10 },
  timeout:  { name: 'Left unattended', cls: 3, generate: leftUnattended, seed: 7, speed: 60 },
  flameout: { name: 'Flame-out',      cls: 4, generate: flameOut,       seed: 7, speed: 10 },
  normal:   { name: 'Normal cooking', cls: 0, generate: normalCooking,  seed: 7, speed: 30 },
};

/** Generate a whole run and put it through all three layers. */
export function makeRun(forest, key, seed, source = 'full') {
  const r = makeRandom(seed);
  const firmware = source === 'firmware';
  const run = emptyRun({ key, seed, source, limits: LIMITS[source], firstSecond: firmware ? 1 : 0 });
  if (firmware) {
    const script = FIRMWARE[key], noise = amp => r.int(-100, 100) / 100 * amp;
    for (let t = 1; t <= 160; t++) {           // DEMO_SECONDS
      const { temp, tn, gas, presence } = script.at(t, noise);
      addReading(run, forest, { temp: temp + noise(tn), gas, presence });
    }
    run.flameOff = script.flameOff - 1; run.leave = script.leave;
  } else {
    const plan = SCENARIOS[key].generate(r);
    for (let t = 0; t < plan.seconds; t++) addReading(run, forest, plan.at(t));
    run.flameOff = plan.flameOff; run.leave = plan.leave;
  }
  run.events = findEvents(run);
  return run;
}

// ---------- the stove you control ----------

/** A small kitchen model: Newton heating, with the generators' time constants and sensor noise. */
export class ManualKitchen {
  constructor(seed = Date.now()) {
    this.r = makeRandom(seed);
    this.temp = 27; this.gas = 110;
    this.burner = 0; this.leak = 0; this.present = true; this.lit = true;
  }
  get flame() { return this.burner > 0 && this.lit; }
  /** Seconds to close 63% of the gap: about 400 on low heat, 40 on full. */
  get tau() { return this.flame ? 40 * 10 ** (1.4 * (1 - this.burner)) : 60; }
  get target() { return this.flame ? 70 + 40 * this.burner : 27; }

  step(shutoff = false) {
    if (shutoff) this.lit = false;
    this.temp += (this.target - this.temp) / this.tau;
    const open = this.burner > 0 && !shutoff;            // gas reaches the burner
    const unburnt = open && !this.lit ? 1 + this.burner : 0;
    const inflow = shutoff ? 0 : this.leak + unburnt;
    if (inflow > 0) this.gas = Math.min(800, this.gas + inflow);
    if (open && this.gas < 300) this.gas += (300 - this.gas) / 5;   // a lit stove reads about 300 ppm
    if (!open && !inflow) this.gas += (110 - this.gas) / 40;
    else if (open && !inflow && this.gas > 300) this.gas += (300 - this.gas) / 40;
    const miss = this.r.chance(0.15);                    // the motion sensor misses 15% of readings
    return { temp: this.temp + this.r.normal() * 1.5,
             gas: max(0, this.gas + this.r.normal() * 8),
             presence: this.present && !miss ? 1 : 0 };
  }
}
