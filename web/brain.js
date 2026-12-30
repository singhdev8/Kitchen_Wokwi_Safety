// The three safety layers, ported from the firmware and the Python scripts.

export const WINDOW = 30;          // common.py
export const CONFIDENCE = 80;      // common.py, CONF_THRESH
export const HORIZON = 60;         // train.py
export const OVERFLOW = 100;       // train.py
export const BURN_TEMP = 95;       // train.py
export const BURN_LIMIT = 300;     // train.py
export const K_FORGET = 0.0012;    // train.py
export const NORMAL = 0;

// Layer 1 limits. The firmware shortens two of them to keep Wokwi runs short.
export const LIMITS = {
  full:     { gas: 400, timeout: 2700, warmup: WINDOW },
  firmware: { gas: 350, timeout: 90,   warmup: 2 },
};
export const RULES = [
  { id: 1, name: 'Overflow risk', lcd: 'OVERFLOW RISK' },
  { id: 2, name: 'Gas leak',      lcd: 'GAS LEAK' },
  { id: 3, name: 'Timeout',       lcd: 'TIMEOUT' },
  { id: 4, name: 'Flame-out',     lcd: 'FLAME-OUT' },
];

// ---------- maths ----------

/** Least-squares line through y at x = 0, 1, 2 ... (the same as np.polyfit). */
export function fitLine(y, from = 0, to = y.length) {
  const n = to - from;
  if (n < 2) return { slope: 0, intercept: n ? y[from] : 0, sumX: 0, sumY: n ? y[from] : 0, sumXY: 0, sumX2: 0, n };
  let sumX = 0, sumY = 0, sumXY = 0, sumX2 = 0;
  for (let x = 0; x < n; x++) {
    const v = y[from + x];
    sumX += x; sumY += v; sumXY += x * v; sumX2 += x * x;
  }
  const slope = (n * sumXY - sumX * sumY) / (n * sumX2 - sumX * sumX);
  return { slope, intercept: (sumY - slope * sumX) / n, sumX, sumY, sumXY, sumX2, n };
}

function meanStdMax(y, from, to) {
  let sum = 0, max = -Infinity;
  for (let i = from; i < to; i++) { sum += y[i]; if (y[i] > max) max = y[i]; }
  const mean = sum / (to - from);
  let sq = 0;
  for (let i = from; i < to; i++) sq += (y[i] - mean) ** 2;
  return { mean, max, std: Math.sqrt(sq / (to - from)) };
}

// ---------- Layer 1: checkRules() in wokwi_sim.ino ----------

export function checkRules(run, i, limits) {
  const from = Math.max(0, i - WINDOW + 1);
  const ready = i + 1 >= limits.warmup;
  const tempRate = fitLine(run.temp, from, i + 1).slope;
  const gasRate = fitLine(run.gas, from, i + 1).slope;
  const temp = run.temp[i], gas = run.gas[i];
  const absent = run.presence[i] === 0 && gas > 200 ? (i ? run.absent[i - 1] : 0) + 1 : 0;

  const parts = [
    [temp >= 88, tempRate >= 0.25, gas > 200],
    [gas >= limits.gas, temp < 80],
    [absent >= limits.timeout],
    [tempRate < -0.5, gasRate > 0.5, gas > 300],
  ];
  const hit = ready ? parts.findIndex(p => p.every(Boolean)) : -1;
  return { fired: hit + 1, parts, tempRate, gasRate, absent, ready };
}

// ---------- Layer 2: window_features() and the Random Forest ----------

export function windowFeatures(run, i) {
  if (i + 1 < WINDOW) return null;
  const from = i + 1 - WINDOW, to = i + 1;
  const T = meanStdMax(run.temp, from, to), G = meanStdMax(run.gas, from, to);
  const P = meanStdMax(run.presence, from, to);
  return [T.mean, G.mean, fitLine(run.temp, from, to).slope, fitLine(run.gas, from, to).slope,
          T.max, P.mean, T.std, G.std, Math.min(run.t[i] / 1200, 1)];
}

export class Forest {
  constructor(model) {
    this.trees = model.trees;
    this.classes = model.classes;
    this.importance = model.importance;
  }

  /** Follow one tree to its leaf. scikit-learn compares 32-bit features, so this does too. */
  leaf(tree, x) {
    let node = 0;
    while (tree.feature[node] >= 0) {
      node = Math.fround(x[tree.feature[node]]) <= tree.limit[node] ? tree.left[node] : tree.right[node];
    }
    return tree.leaf[tree.left[node]];
  }

  /** The tests one tree applies to x, from the root to its leaf. */
  path(index, x) {
    const tree = this.trees[index], steps = [];
    let node = 0;
    while (tree.feature[node] >= 0) {
      const f = tree.feature[node], yes = Math.fround(x[f]) <= tree.limit[node];
      steps.push({ feature: f, value: x[f], limit: tree.limit[node], yes });
      node = yes ? tree.left[node] : tree.right[node];
    }
    return { steps, leaf: tree.leaf[tree.left[node]] };
  }

  /** Average of the trees' class shares, plus each tree's own favourite. */
  predict(x, withVotes = false) {
    const probs = [0, 0, 0, 0, 0], votes = [];
    for (const tree of this.trees) {
      const share = this.leaf(tree, x);
      let best = 0;
      for (let c = 0; c < 5; c++) {
        probs[c] += share[c];
        if (share[c] > share[best]) best = c;
      }
      if (withVotes) votes.push({ cls: best, share: share[best] });
    }
    let cls = 0;
    for (let c = 0; c < 5; c++) {
      probs[c] /= this.trees.length;
      if (probs[c] > probs[cls]) cls = c;
    }
    return { probs, cls, conf: probs[cls] * 100, votes };
  }
}

// ---------- Layer 3: layer3() in train.py ----------

/** Fit the 30 readings before i and read the line 60 s ahead. */
export function forecastAt(run, i) {
  if (i < WINDOW) return null;
  const line = fitLine(run.temp, i - WINDOW, i);
  return { ...line, value: line.slope * (WINDOW + HORIZON) + line.intercept };
}

// ---------- all three, one reading at a time ----------

export function emptyRun(info = {}) {
  return { ...info, t: [], temp: [], gas: [], presence: [], absent: [], rule: [], probs: [], cls: [], conf: [],
           forecast: [], burn: [], alone: [], forget: [] };
}

/** Add one reading and work out what every layer makes of it. */
export function addReading(run, forest, { temp, gas, presence }) {
  const i = run.t.length;
  run.t.push(i + (run.firstSecond ?? 0));
  run.temp.push(temp); run.gas.push(gas); run.presence.push(presence);

  const rules = checkRules(run, i, run.limits);
  run.absent.push(rules.absent);
  run.rule.push(rules.fired);

  const x = windowFeatures(run, i);
  const p = x ? forest.predict(x) : null;
  run.probs.push(p?.probs ?? null); run.cls.push(p?.cls ?? null); run.conf.push(p?.conf ?? 0);

  run.forecast.push(forecastAt(run, i)?.value ?? null);
  run.burn.push(i >= WINDOW && temp > BURN_TEMP ? run.burn[i - 1] + 1 : 0);
  const alone = i >= WINDOW && presence === 0 && gas > 200 && temp < 98 ? run.alone[i - 1] + 1 : 0;
  run.alone.push(alone);
  run.forget.push(1 - Math.exp(-K_FORGET * alone));
  return i;
}

const firstIndex = (n, test) => { for (let i = 0; i < n; i++) if (test(i)) return i; return null; };

/** The moments that matter in a run, as indexes. */
export function findEvents(run) {
  const n = run.t.length;
  return {
    alert:    firstIndex(n, i => run.cls[i] > NORMAL && run.conf[i] >= CONFIDENCE),
    forecast: firstIndex(n, i => run.forecast[i] !== null && run.forecast[i] >= OVERFLOW),
    forget:   firstIndex(n, i => run.forget[i] >= 0.75),
    rule:     firstIndex(n, i => run.rule[i] > 0),
    overflow: firstIndex(n, i => run.temp[i] >= OVERFLOW),
  };
}
