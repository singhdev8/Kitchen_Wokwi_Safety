// Runs the simulation and keeps the page in step with it.

import { CONFIDENCE, BURN_LIMIT, Forest, HORIZON, K_FORGET, LIMITS, NORMAL, OVERFLOW, RULES, WINDOW,
         addReading, checkRules, emptyRun, findEvents, fitLine, forecastAt, windowFeatures } from './brain.js';
import { ManualKitchen, SCENARIOS, makeRun } from './scenarios.js';
import { CLASS_COLORS, drawClasses, drawGas, drawMany, drawTemperature } from './charts.js';
import { Kitchen } from './kitchen.js';
import { Circuit } from './circuit.js';
import { RULE_LINES, SAFE_LINE, SOURCES } from './source.js';

const $ = id => document.getElementById(id);
const still = matchMedia('(prefers-reduced-motion: reduce)').matches;
const CLASS_TEXT = ['normal cooking', 'milk boil-over', 'gas leak', 'unattended stove', 'flame-out'];
const FEATURES = [
  ['Mean temperature', '°C', 1], ['Mean gas', 'ppm', 0], ['Temperature slope', '°C/s', 2], ['Gas slope', 'ppm/s', 2],
  ['Highest temperature', '°C', 1], ['Motion seen', '', 2], ['Temperature spread', '°C', 2], ['Gas spread', 'ppm', 2], ['Time into the run', '', 2],
];
const ACCENT = { rule: '#ff5747', forecast: '#ffffff', overflow: '#ffb07c', plain: '#a9cbc4' };

let forest;
const S = { key: 'boilover', source: 'full', seed: 1, run: null, end: 0, pos: 0, i: -1, playing: false, speed: 5,
            tree: 0, code: 'rules', sound: false, manual: null, shutoff: null };
const kitchen = new Kitchen($('kitchen')), circuit = new Circuit($('circuit'));

// ---------- choosing a run ----------

const pretty = s => s < 90 ? `${s} s` : `${Math.floor(s / 60)} min ${s % 60 ? `${s % 60} s` : ''}`.trim();
const timeOf = i => S.run.t[i];

function endOf(run) {
  if (run.source === 'firmware') return run.t.length - 1;
  const e = run.events, last = run.t.length - 1;
  if (run.key === 'normal') return Math.min(last, 600);
  if (run.key === 'boilover') return Math.min(last, Math.max(e.rule ?? 0, e.overflow ?? 0, 120) + 40);
  if (run.key === 'gasleak') return Math.min(last, (e.rule ?? last) + 60);
  return last;
}

function load(key, seed = S.seed) {
  Object.assign(S, { key, seed, pos: 0, i: -1, shutoff: null });
  const manual = key === 'manual';
  if (manual) {
    S.manual = new ManualKitchen(seed);
    S.run = emptyRun({ key, source: 'full', limits: LIMITS.full });
    S.run.events = {}; S.end = Infinity;
    readHands();
    step();
  } else {
    S.manual = null;
    S.run = makeRun(forest, key, seed, S.source);
    S.shutoff = S.run.events.rule;
    S.end = endOf(S.run);
    S.pos = Math.min(12, S.end);
  }
  $('hands').hidden = !manual; $('race').hidden = manual; $('source-field').hidden = manual; $('fresh').hidden = manual;
  $('scrub').max = manual ? 100 : S.end;
  S.speed = manual ? 5 : S.source === 'firmware' ? 5 : SCENARIOS[key].speed;
  $('speed').value = S.speed;
  document.querySelectorAll('#tabs button').forEach(b => b.setAttribute('aria-pressed', b.dataset.key === key));
  play(!still);
  if (still && !manual) S.pos = S.run.events.alert ?? S.end;
}

const randomSeed = () => 1 + Math.floor(Math.random() * 1e6);

function play(on) {
  S.playing = on;
  $('play').textContent = on ? 'Pause' : S.pos >= S.end ? 'Replay' : 'Play';
}

// ---------- the stove you control ----------

function readHands() {
  const k = S.manual;
  k.burner = $('burner').value / 100; k.leak = +$('leak').value;
  if (!k.burner) k.lit = true;
  $('burner-out').textContent = k.burner ? `${$('burner').value}%${k.lit ? '' : ', flame out'}` : 'off';
  $('leak-out').textContent = k.leak ? `${k.leak.toFixed(1)} ppm each second` : 'none';
  $('blow').textContent = k.lit ? 'Blow out the flame' : 'Relight the flame';
  $('blow').disabled = !k.burner;
  $('person').textContent = k.present ? 'Person is here' : 'Person has left';
  $('person').setAttribute('aria-pressed', k.present);
  fillRange($('burner')); fillRange($('leak'));
}

function step() {
  const off = S.shutoff !== null, i = S.run.t.length;
  if (off) {                                     // the brain stops at a shutoff, the room does not
    S.after.push(S.manual.step(true));
    S.pos = S.shutoff + S.after.length;
    return;
  }
  addReading(S.run, forest, S.manual.step());
  S.pos = i;
  S.run.events = findEvents(S.run);
  if (S.run.rule[i]) { S.shutoff = i; S.after = []; }
}

/** What the room is really like at reading k, including the cool-down after a shutoff. */
function reading(k) {
  const { run, shutoff } = S;
  if (shutoff === null || k <= shutoff) return { temp: run.temp[k], gas: run.gas[k] };
  if (S.manual) return S.after[Math.min(k - shutoff, S.after.length) - 1];
  const s = k - shutoff;
  return { temp: 27 + (run.temp[shutoff] - 27) * Math.exp(-s / 110),
           gas: 110 + (run.gas[shutoff] - 110) * Math.exp(-s / 35) };
}

// ---------- what to say ----------

const eventTime = i => pretty(timeOf(i));

function narrate(i, held) {
  const { run, shutoff } = S, e = run.events, limits = run.limits, cls = e.alert != null ? run.cls[e.alert] : null;
  const seen = k => e[k] != null && e[k] <= held;
  const wanted = S.manual ? null : SCENARIOS[S.key].cls;
  const done = !S.manual && i >= S.end;

  if (shutoff !== null && i >= shutoff) {
    const rule = RULES[run.rule[shutoff] - 1];
    let text = `Rule ${rule.id} fired at ${eventTime(shutoff)}: ${rule.name.toLowerCase()}. The relay cut the gas and the buzzer is on.`;
    if (seen('alert') && e.alert < shutoff) text = `The forest warned of a ${CLASS_TEXT[cls]} ${pretty(shutoff - e.alert)} before rule ${rule.id} cut the gas.`;
    else if (seen('forecast') && e.forecast < shutoff && rule.id === 1) text += ` The forecast saw it coming ${pretty(shutoff - e.forecast)} earlier.`;
    else text += ' The forest was never 80% sure, so only the rule acted.';
    if (S.manual && rule.id === 1 && run.cls[shutoff] === NORMAL && seen('forecast') && e.forecast < shutoff) text = `Rule 1 cut the gas, and the forecast warned first. The forest still says normal cooking: its training boil-overs had cleaner sensors than this one. That is why there are three layers. Press Restart to try again.`;
    else if (!S.manual && S.key === 'flameout' && e.alert != null && e.alert < run.flameOff) text += ' It spoke before the flame even died, because it learned how these runs heat up.';
    else if (!S.manual && e.overflow != null && e.overflow > shutoff && i >= e.overflow) text += ` Left on, the milk would have boiled over at ${eventTime(e.overflow)}.`;
    return [text, 'stop'];
  }
  if (S.manual) {
    if (i < WINDOW - 1) return [`Turn up the burner, open a leak or walk away. The forest needs ${WINDOW - 1 - i} more readings before it can answer.`, ''];
    const sure = run.conf[i] >= CONFIDENCE, soon = run.forecast[i] >= OVERFLOW;
    if (sure && run.cls[i] > NORMAL) return [`The forest is ${run.conf[i].toFixed(0)}% sure this is a ${CLASS_TEXT[run.cls[i]]}.${soon ? ` The forecast reads ${run.forecast[i].toFixed(0)} °C in a minute.` : ''}`, 'warn'];
    if (soon) return [`The forecast reads ${run.forecast[i].toFixed(0)} °C a minute from now, past the 100 °C boil-over line.`, 'warn'];
    return [sure ? 'The forest is sure this is normal cooking. No layer has a complaint.' : `The forest leans towards ${CLASS_TEXT[run.cls[i]]}, but at ${run.conf[i].toFixed(0)}% it stays quiet. It needs 80%.`, ''];
  }
  if (seen('alert')) {
    let text = `At ${eventTime(e.alert)} the forest was ${run.conf[e.alert].toFixed(0)}% sure: ${CLASS_TEXT[cls]}.`;
    if (cls !== wanted) text += ' That is a wrong call for this run.';
    else if (S.key === 'timeout' && run.leave != null) text += ` The person had been gone for ${pretty(e.alert - run.leave)}. The rule waits ${limits.timeout === 2700 ? '45 minutes without a break' : `${limits.timeout} s`}.`;
    else if (seen('forecast')) text += ` The forecast agrees, reading ${run.forecast[held].toFixed(0)} °C in 60 s. Only a rule can cut the gas.`;
    else text += ' It can only warn. The gas stays on until a rule fires.';
    return [text, 'warn'];
  }
  if (done) return ['No rule fired and no alarm was raised, which is the right answer for normal cooking.', ''];
  if (seen('forecast') && S.key !== 'normal') return [`The forecast reads ${run.forecast[held].toFixed(0)} °C in 60 s. The forest is still below 80% sure.`, run.forecast[held] >= OVERFLOW ? 'warn' : ''];
  if (held < WINDOW - 1) return [`The forest and the forecast need 30 readings before they can answer. ${WINDOW - 1 - held} to go.`, ''];
  if (S.key === 'timeout' && run.leave != null && i >= run.leave) return ['The person has just left the kitchen with the stove on.', ''];
  return ['Everything looks normal so far. No layer has raised an alarm.', ''];
}

const PHASE = {
  boilover: r => r.temp < 75 ? 'Heating' : r.temp < 88 ? 'Approaching Boil' : 'Boiling Over',
  gasleak: r => r.gas < 350 ? 'Gas Building' : 'Dangerous Level',
  timeout: (r, i) => i < S.run.leave ? 'Present' : 'Unattended',
  flameout: (r, i) => i < S.run.flameOff ? 'Heating' : 'Flame Out',
  normal: (r, i) => i < 300 ? 'Heating' : 'Steady',
  manual: () => S.manual.flame ? 'Flame On' : 'Flame Off',
};
const LOG_NAME = { boilover: 'BOILOVER', gasleak: 'GAS_LEAK', timeout: 'TIMEOUT', flameout: 'FLAME_OUT', normal: 'NORMAL', manual: 'MANUAL' };
const SCRIPT_PHASES = {
  boilover: [[20, 'SAFE'], [40, 'FORMING'], [55, 'ML_ZONE'], [65, 'RULE_ZONE'], [999, 'TRIGGERED']],
  timeout: [[30, 'COOKING'], [60, 'LEAVING'], [999, 'UNATTENDED']],
  flameout: [[40, 'HEATING'], [70, 'FLAME_DROP'], [999, 'GAS_LEAK']],
  normal: [[30, 'HEATING'], [999, 'STEADY']],
};
SCRIPT_PHASES.gasleak = SCRIPT_PHASES.boilover;
const phase = i => S.run.source === 'firmware'
  ? SCRIPT_PHASES[S.key].find(([until]) => S.run.t[i] < until)[1]
  : PHASE[S.key]({ temp: S.run.temp[i], gas: S.run.gas[i] }, i);

// ---------- drawing the panels ----------

function sceneState(i, held) {
  const { run, shutoff } = S, r = reading(i), off = shutoff !== null && i >= shutoff;
  let seen = 0, n = 0;
  for (let k = Math.max(0, i - 12); k <= Math.min(i, run.t.length - 1); k++) { seen += run.presence[k]; n++; }
  const warn = run.cls[held] > NORMAL && run.conf[held] >= CONFIDENCE || run.forecast[held] >= OVERFLOW;
  const lit = S.manual ? S.manual.flame : i < run.flameOff;
  const rule = off ? RULES[run.rule[shutoff] - 1] : null;
  const knob = S.manual ? S.manual.burner : S.key === 'gasleak' ? 0 : S.key === 'boilover' ? 1 : 0.55;
  return {
    temp: r.temp, gas: r.gas, pir: !!run.presence[held], alarm: off ? 2 : warn ? 1 : 0,
    present: S.manual ? S.manual.present : n ? seen / n > 0.4 : true,
    flame: lit && !off ? (S.manual ? 0.35 + 0.65 * S.manual.burner : S.key === 'boilover' ? 1 : 0.6) : 0,
    loose: S.manual ? S.manual.leak > 0 || !S.manual.lit && S.manual.gas > 330 : i >= run.flameOff,
    knob: off ? 0 : knob,
    lcd: off ? ['!! SHUTOFF !!', rule.lcd]
      : i < 2 ? ['Kitchen Safety', 'System Ready']
      : [`T:${r.temp.toFixed(1)} G:${Math.floor(r.gas)}`, warn ? 'ML Warning' : 'Status: SAFE'],
  };
}

function markersFor() {
  const { run, shutoff } = S, e = run.events, list = [];
  const add = (at, text, color) => { if (at != null && at <= S.end) list.push({ at, text, color }); };
  if (S.key === 'timeout') add(run.leave, 'Person leaves', ACCENT.plain);
  if (S.key === 'flameout') add(run.flameOff, 'Flame goes out', ACCENT.plain);
  add(e.alert, 'Forest alert', CLASS_COLORS[run.cls[e.alert]]);
  if (S.key === 'boilover' || S.manual) add(e.forecast, 'Forecast warns', ACCENT.forecast);
  add(shutoff, 'Rule cuts the gas', ACCENT.rule);
  if (shutoff !== null && !S.manual) add(e.overflow, 'Would have boiled over', ACCENT.overflow);
  return list.sort((a, b) => a.at - b.at);
}

function drawMarkers(i) {
  if (S.manual) return;
  // From right to left. A label that would reach the next marker goes one row above it.
  const width = $('markers').clientWidth || 800, placed = [];
  $('markers').innerHTML = S.marks.filter(m => m.at <= i).reverse().map(m => {
    const share = m.at / S.end, x = share * width, size = m.text.length * 7.4 + 58;
    const flip = x + size > width, end = flip ? x : x + size;
    const row = Math.min(2, 1 + Math.max(-1, ...placed.filter(p => p.start < end).map(p => p.row)));
    placed.push({ start: flip ? x - size : x, row });
    return `<div class="${flip ? 'flip' : ''}" style="left:${(share * 100).toFixed(2)}%;--row:${row};--tint:${m.color}"><span>${m.text} <b>${pretty(timeOf(m.at))}</b></span></div>`;
  }).join('');
}

function drawLayers(i, held) {
  const { run, shutoff } = S, rules = checkRules(run, held, run.limits), off = shutoff !== null && i >= shutoff;
  // Layer 1
  $('layer-rules').className = off ? 'stop' : '';
  $('rule-state').innerHTML = off ? `Gas cut off<small>Rule ${run.rule[shutoff]} fired at ${eventTime(shutoff)}</small>`
    : rules.ready ? 'Watching<small>A rule fires when all its tests pass</small>' : 'Filling its 30 s memory<small>Rules start once the slopes are steady</small>';
  const tests = [['88 °C or more', 'rising 0.25 °C/s', 'gas over 200'], [`gas ${run.limits.gas} or more`, 'under 80 °C'],
                 [`alone ${rules.absent} of ${run.limits.timeout} s`], ['falling 0.5 °C/s', 'gas rising', 'gas over 300']];
  $('conds').innerHTML = RULES.map((r, k) => `<li class="${rules.fired === r.id && off ? 'fired' : ''}"><b>${r.name}</b><div>${tests[k].map((t, j) => `<span class="${rules.parts[k][j] ? 'on' : ''}">${t}</span>`).join('')}</div></li>`).join('');

  // Layer 2
  const probs = run.probs[held], cls = run.cls[held], conf = run.conf[held], sure = conf >= CONFIDENCE;
  $('layer-forest').className = probs && sure && cls > NORMAL ? 'warn' : '';
  $('forest-state').innerHTML = !probs ? `Collecting readings<small>${held + 1} of ${WINDOW}</small>`
    : `${sure ? forest.classes[cls].replace('Boilover', 'boil-over').replace('Cooking', 'cooking').replace('Leak', 'leak').replace('Risk', 'risk') : 'Not sure yet'}<small>${conf.toFixed(0)}% ${CLASS_TEXT[cls]}. It speaks up at 80%.</small>`;
  $('probs').innerHTML = CLASS_TEXT.map((name, k) => `<div style="--tint:${CLASS_COLORS[k]}"><span>${name[0].toUpperCase() + name.slice(1)}</span><span class="bar"><i style="width:${((probs?.[k] ?? 0) * 100).toFixed(1)}%"></i></span><span>${probs ? (probs[k] * 100).toFixed(0) + '%' : ''}</span></div>`).join('');

  // Layer 3
  const f = run.forecast[held];
  $('layer-forecast').className = f >= OVERFLOW ? 'warn' : '';
  $('forecast-state').innerHTML = f === null ? `Collecting readings<small>${Math.min(held + 1, 30)} of 30</small>`
    : `${f.toFixed(0)} °C in 60 s<small>${off ? 'As it stood at the shutoff' : f >= OVERFLOW ? 'Past 100 °C: the milk will boil over' : `${(OVERFLOW - f).toFixed(0)} °C below the boil-over line`}</small>`;
  const forget = run.forget[held], burn = run.burn[held];
  $('meters').innerHTML = [
    ['Chance the stove was forgotten', `${(forget * 100).toFixed(0)}%`, forget, 75, CLASS_COLORS[3]],
    ['Time above 95 °C (burn risk at 5 min)', pretty(burn), burn / BURN_LIMIT, 100, CLASS_COLORS[1]],
    ['Nobody in the kitchen for', pretty(run.alone[held]), run.alone[held] / 2700, 100, CLASS_COLORS[3]],
  ].map(([n, v, w, m, col]) => `<div style="--tint:${col};--mark:${m}%"><dt>${n}</dt><dd>${v}</dd><span class="bar"><i style="width:${(Math.min(1, w) * 100).toFixed(1)}%"></i></span></div>`).join('');
}

function drawForest(held) {
  const x = windowFeatures(S.run, held), top = Math.max(...forest.importance);
  $('features').tBodies[0].innerHTML = FEATURES.map(([name, unit, d], k) =>
    `<tr><td>${name}</td><td>${x ? x[k].toFixed(d) : '–'} ${unit}</td><td><span class="bar" style="display:block;--tint:${ACCENT.plain}" title="${(forest.importance[k] * 100).toFixed(0)}% of the forest's decisions"><i style="width:${(forest.importance[k] / top * 100).toFixed(0)}%"></i></span></td></tr>`).join('');
  const votes = x ? forest.predict(x, true).votes : null, tally = [0, 0, 0, 0, 0];
  [...$('trees').children].forEach((b, k) => {
    const v = votes?.[k];
    b.style.background = v ? CLASS_COLORS[v.cls] : '';
    b.style.opacity = v ? (0.35 + 0.65 * v.share).toFixed(2) : 1;
    b.setAttribute('aria-pressed', k === S.tree);
    if (v) tally[v.cls]++;
  });
  $('tree-key').innerHTML = votes ? CLASS_TEXT.map((n, k) => tally[k] ? `<span style="--tint:${CLASS_COLORS[k]}">${tally[k]} for ${n}</span>` : '').join('') : 'Waiting for 30 readings';
  $('tree-name').textContent = `How tree ${S.tree + 1} decides`;
  if (!x) { $('path').innerHTML = '<li>Waiting for 30 readings</li>'; return; }
  const { steps, leaf } = forest.path(S.tree, x), best = leaf.indexOf(Math.max(...leaf));
  $('path').innerHTML = steps.map(s => {
    const [name, unit, d] = FEATURES[s.feature];
    return `<li><b>${name} is ${s.value.toFixed(d)}</b><br><span>${s.yes ? 'at most' : 'more than'} ${s.limit.toFixed(d)} ${unit}</span></li>`;
  }).join('') + `<li style="--tint:${CLASS_COLORS[best]}"><b>${(leaf[best] * 100).toFixed(0)}% ${CLASS_TEXT[best]}</b></li>`;
}

const mi = s => `<mi>${s}</mi>`, mn = s => `<mn>${s}</mn>`, mo = s => `<mo stretchy="false">${s}</mo>`, mt = s => `<mtext>${s}</mtext>`;
const row = (...p) => `<mrow>${p.join('')}</mrow>`, sub = (a, b) => `<msub>${a}${b}</msub>`;
const math = body => `<math display="block"><mrow>${body}</mrow></math>`;
const sum = (what) => row(mo('∑'), what);

$('maths').innerHTML = [
  ['slope', 'How fast is it heating?', 'A least-squares line through the last 30 readings. The rules and two of the nine features use its slope.',
    math(mi('m') + mo('=') + `<mfrac>${row(mi('n'), sum(row(mi('x'), mi('y'))), mo('−'), sum(mi('x')), sum(mi('y')))}${row(mi('n'), sum(`<msup>${mi('x')}${mn(2)}</msup>`), mo('−'), `<msup>${row(mo('('), sum(mi('x')), mo(')'))}${mn(2)}</msup>`)}</mfrac>`)],
  ['forecast', 'Where will it be in a minute?', 'The same line, read 60 seconds past its end. At 100 °C or more it warns of a boil-over.',
    math(sub(mi('T'), row(mi('t'), mo('+'), mn(60))) + mo('=') + mi('m') + mo('('), ) .replace('</mrow></math>', `${mn(30)}${mo('+')}${mn(60)}${mo(')')}${mo('+')}${mi('b')}</mrow></math>`)],
  ['vote', 'How sure is the forest?', 'Each tree ends in a leaf that holds a share for every class. The forest averages the 100 shares and speaks up at 80%.',
    math(row(mi('P'), mo('('), mi('c'), mo(')')) + mo('=') + `<mfrac>${mn(1)}${mn(100)}</mfrac>` + `<munderover>${mo('∑')}${row(mi('k'), mo('='), mn(1))}${mn(100)}</munderover>` + sub(mi('p'), mi('k')) + mo('(') + mi('c') + mo(')'))],
  ['forget', 'Has the stove been forgotten?', 'The chance grows with the seconds nobody has been seen near a lit stove, and drops to zero when someone returns.',
    math(row(mi('P')) + mo('=') + mn(1) + mo('−') + `<msup>${mi('e')}${row(mo('−'), mn(K_FORGET), mi('s'))}</msup>`)],
].map(([id, title, text, body]) => `<article><h3>${title}</h3><p>${text}</p>${body}<output id="m-${id}"></output></article>`).join('');

function drawMaths(held) {
  const { run } = S, n = Math.min(held + 1, WINDOW), l = fitLine(run.temp, held + 1 - n, held + 1);
  $('m-slope').textContent = n < 2 ? '' : `m = (${n}·${l.sumXY.toFixed(0)} − ${l.sumX}·${l.sumY.toFixed(0)}) / (${n}·${l.sumX2} − ${l.sumX}²)\n= ${l.slope.toFixed(3)} °C per second`;
  const f = forecastAt(run, held);
  $('m-forecast').textContent = f ? `T = ${f.slope.toFixed(3)} × 90 + ${f.intercept.toFixed(1)}\n= ${f.value.toFixed(1)} °C` : 'Waiting for 30 readings';
  const p = run.probs[held], c = run.cls[held];
  $('m-vote').textContent = p ? `P(${CLASS_TEXT[c]}) = ${(p[c] * 100).toFixed(2)} / 100\n= ${(p[c] * 100).toFixed(1)}%, ${p[c] >= 0.8 ? 'above' : 'below'} the 80% line` : 'Waiting for 30 readings';
  $('m-forget').textContent = `P = 1 − e^(−${K_FORGET} × ${run.alone[held]})\n= ${(run.forget[held] * 100).toFixed(1)}%`;
}

function drawSerial(i, held) {
  const { run, shutoff } = S, out = [], first = Math.max(0, held - 40);
  if (!first) out.push(['note', `Scenario: ${LOG_NAME[S.key]}`], ['note', 'Time|Temp|Gas|Presence|Scenario|Phase|Status']);
  for (let k = first; k <= held; k++) {
    const line = `${run.t[k]}|${run.temp[k].toFixed(1)}|${run.gas[k].toFixed(0)}|${run.presence[k] ? 'YES' : 'NO'}|${LOG_NAME[S.key]}|${S.manual ? (k === held ? S.run.log = phase(k) : S.run.log) : phase(k)}|`;
    if (k === shutoff) {
      const r = RULES[run.rule[k] - 1];
      out.push(['fired', `${line}RULE${r.id}_FIRED`], ['note', '================================'], ['fired', '!!  SHUTOFF TRIGGERED  !!'],
        ['', `    Reason : ${r.lcd}`], ['', `    Time   : ${run.t[k]}s`], ['note', '================================']);
    } else out.push(['', line + 'SAFE']);
  }
  const box = $('serial');
  box.replaceChildren(...out.map(([cls, text]) => Object.assign(document.createElement('span'), { className: cls, textContent: text })));
  box.scrollTop = box.scrollHeight;
}

function drawCode(i, held) {
  const src = SOURCES.find(s => s.id === S.code), off = S.shutoff !== null && i >= S.shutoff;
  const rules = checkRules(S.run, held, S.run.limits), box = $('code');
  if (box.dataset.id !== src.id) {
    box.dataset.id = src.id;
    box.replaceChildren(...[`${src.file.endsWith('.ino') ? '//' : '#'} ${src.file}`, ...src.text.split('\n')].map((text, k) =>
      Object.assign(document.createElement('span'), { textContent: text || ' ', className: k ? '' : 'note' })));
  }
  if (src.id !== 'rules') return;
  const lines = [...box.children].slice(1);
  lines.forEach((l, k) => {
    const r = RULE_LINES.indexOf(k), fired = off && rules.fired - 1;
    l.className = off && (r === fired || k === RULE_LINES[fired] + 1) ? 'fired'
      : r >= 0 && rules.parts[r].some(Boolean) ? 'true' : !off && k === SAFE_LINE + 1 ? 'hit' : '';
  });
}

function chartView(i, held) {
  const span = S.manual ? 240 : S.end;
  const x0 = S.manual ? Math.max(0, i - span + 70) : 0;
  return { run: S.run, i, held, x0, x1: S.manual ? x0 + span : Math.max(S.end, 100), reading, shutoff: S.shutoff, markers: S.marks };
}

function fillRange(input) {
  input.style.setProperty('--fill', `${(input.value - input.min) / (input.max - input.min) * 100}%`);
}

let slow = 0;
/** Everything that changes only when a new reading arrives. */
function update(force) {
  const i = Math.floor(S.pos), held = Math.min(i, S.shutoff ?? i, S.run.t.length - 1);
  S.i = i;
  S.marks = markersFor();
  const [text, tone] = narrate(i, held);
  if ($('say').textContent !== text) $('say').textContent = text;
  $('say').className = `say ${tone}`;
  $('clock').textContent = pretty(S.run.t[Math.min(i, S.run.t.length - 1)] + Math.max(0, i - S.run.t.length + 1));
  if (!S.manual) { $('scrub').value = i; fillRange($('scrub')); }
  if (force || performance.now() - slow > 90) {
    slow = performance.now();
    drawMarkers(i); drawLayers(i, held); drawForest(held); drawMaths(held); drawSerial(i, held); drawCode(i, held);
    const view = chartView(i, held);
    drawTemperature($('chart-temp'), view); drawGas($('chart-gas'), view); drawClasses($('chart-class'), view);
    S.stale = false;
  } else S.stale = true;
}

// ---------- 100 runs ----------

let manyJob = 0;
async function runMany() {
  const job = ++manyJob, key = S.key === 'manual' ? 'boilover' : S.key, source = S.key === 'manual' ? 'full' : S.source, rows = [], start = randomSeed();
  const cls = SCENARIOS[key].cls, button = $('many-again');
  button.disabled = true;
  for (let k = 0; k < 100; k++) {
    const run = makeRun(forest, key, start + k, source), e = run.events;
    const early = e.alert !== null && (e.rule === null || e.alert < e.rule);
    rows.push({ alert: early ? run.t[e.alert] : null, right: early && run.cls[e.alert] === cls, rule: e.rule === null ? null : run.t[e.rule],
                leave: key === 'timeout' ? run.leave : null });
    if (k % 5 === 4) { button.textContent = `Running ${k + 1} of 100`; await new Promise(r => setTimeout(r)); if (job !== manyJob) return; }
  }
  S.rows = { rows, key };
  const mean = list => list.length ? list.reduce((a, b) => a + b, 0) / list.length : null;
  const lead = mean(rows.filter(r => r.right && r.rule !== null).map(r => r.rule - r.alert));
  const gone = mean(rows.filter(r => r.right && r.leave !== null && r.alert >= r.leave).map(r => r.alert - r.leave));
  const alerts = rows.filter(r => r.alert !== null).length, stats = [['Scenario', SCENARIOS[key].name]];
  if (key === 'normal') stats.push(['False alarms by the forest', `${alerts} of 100`], ['False shutoffs by a rule', `${rows.filter(r => r.rule !== null).length} of 100`]);
  else {
    stats.push([key === 'timeout' ? 'Correct forest alerts' : 'Correct alerts before the rule', `${rows.filter(r => r.right).length} of 100`], ['Rule fired', `${rows.filter(r => r.rule !== null).length} of 100`]);
    if (lead !== null) stats.push(['Average head start', `${lead.toFixed(0)} s`]);
    if (gone !== null) stats.push(['Average time to notice', `${gone.toFixed(0)} s`]);
  }
  $('many-stats').innerHTML = stats.map(([a, b]) => `<div><dt>${a}</dt><dd>${b}</dd></div>`).join('');
  button.disabled = false; button.textContent = 'Run another 100';
  paintMany();
}
const paintMany = () => S.rows && drawMany($('many'), S.rows.rows, CLASS_COLORS[SCENARIOS[S.rows.key].cls], S.rows.rows.some(r => r.rule !== null));

// ---------- sound ----------

let audio, lastBeep = 0, lastAlarm = 0;
function beep(alarm, now) {
  if (alarm < lastAlarm) lastAlarm = alarm;
  if (!S.sound || !S.playing) return;
  const chirp = alarm === 1 && lastAlarm === 0, buzz = alarm === 2 && now - lastBeep > 700;
  lastAlarm = alarm;
  if (!chirp && !buzz) return;
  lastBeep = now;
  const o = audio.createOscillator(), g = audio.createGain(), t = audio.currentTime;
  o.type = 'square'; o.frequency.value = alarm === 2 ? 2300 : 1200;
  g.gain.setValueAtTime(0.035, t); g.gain.setValueAtTime(0, t + (alarm === 2 ? 0.3 : 0.12));
  o.connect(g).connect(audio.destination); o.start(t); o.stop(t + 0.35);
}

// ---------- the loop ----------

let last = performance.now();
function tick(now) {
  const dt = Math.min(0.1, (now - last) / 1000); last = now;
  if (S.playing) {
    if (S.manual) {
      S.due = (S.due ?? 0) + dt * S.speed;
      while (S.due >= 1) { S.due--; step(); }
      if (S.run.t.length > 3600) load('manual');
    } else {
      S.pos = Math.min(S.end, S.pos + dt * S.speed);
      if (S.pos >= S.end) play(false);
    }
  }
  if (Math.floor(S.pos) !== S.i) update(!S.playing); else if (S.stale) update(!S.playing);
  const i = S.i, held = Math.min(i, S.shutoff ?? i, S.run.t.length - 1), scene = sceneState(i, held);
  kitchen.draw(scene, S.playing ? dt : dt * 0.6, now, still);
  circuit.draw(scene, S.playing ? dt : 0, now, still);
  beep(scene.alarm, now);
  requestAnimationFrame(tick);
}

// ---------- start ----------

$('tabs').innerHTML = [...Object.entries(SCENARIOS).map(([k, s]) => [k, s.name, CLASS_COLORS[s.cls]]), ['manual', 'Control it yourself', '#fbf7ec']]
  .map(([k, name, tint]) => `<button data-key="${k}" style="--tint:${tint}" aria-pressed="false">${name}</button>`).join('');
$('trees').innerHTML = Array.from({ length: 100 }, (_, k) => `<button aria-label="Tree ${k + 1}" data-tree="${k}"></button>`).join('');
$('code-tabs').innerHTML = SOURCES.map(s => `<button data-code="${s.id}" aria-pressed="${s.id === S.code}">${s.tab}</button>`).join('');

$('tabs').addEventListener('click', e => {
  const key = e.target.dataset.key;
  if (!key) return;
  history.replaceState(null, '', `#${key}`);
  load(key); update(true); runMany();
});
$('play').addEventListener('click', () => {
  if (!S.playing && S.pos >= S.end) S.pos = 0;
  play(!S.playing);
});
const keepSpeed = go => { const v = S.speed; go(); S.speed = v; $('speed').value = v; };
$('again').addEventListener('click', () => { keepSpeed(() => load(S.key)); if (!S.manual) S.pos = 0; update(true); });
$('fresh').addEventListener('click', () => { keepSpeed(() => load(S.key, randomSeed())); update(true); });
$('speed').addEventListener('change', e => { S.speed = +e.target.value; });
$('source').addEventListener('change', e => { S.source = e.target.value; load(S.key); update(true); runMany(); });
$('scrub').addEventListener('input', e => { play(false); S.pos = +e.target.value; play(false); update(true); });
$('sound').addEventListener('click', () => {
  S.sound = !S.sound;
  if (S.sound) { audio ??= new AudioContext(); audio.resume(); }
  $('sound').textContent = S.sound ? 'Sound on' : 'Sound off';
  $('sound').setAttribute('aria-pressed', S.sound);
});
$('burner').addEventListener('input', readHands);
$('leak').addEventListener('input', readHands);
$('blow').addEventListener('click', () => { S.manual.lit = !S.manual.lit; readHands(); });
$('person').addEventListener('click', () => { S.manual.present = !S.manual.present; readHands(); });
$('trees').addEventListener('click', e => {
  const b = e.target.closest('[data-tree]');
  if (b) { S.tree = +b.dataset.tree; update(true); }
});
$('code-tabs').addEventListener('click', e => {
  if (!e.target.dataset.code) return;
  S.code = e.target.dataset.code;
  document.querySelectorAll('#code-tabs button').forEach(b => b.setAttribute('aria-pressed', b.dataset.code === S.code));
  update(true);
});
$('many-again').addEventListener('click', runMany);
addEventListener('resize', () => { if (S.run) { update(true); paintMany(); } });

try {
  const answer = await fetch('model.json');
  if (!answer.ok) throw new Error(answer.status);
  forest = new Forest(await answer.json());
  const asked = location.hash.slice(1);
  load(asked === 'manual' || SCENARIOS[asked] ? asked : 'boilover', 3);
  update(true);
  requestAnimationFrame(tick);
  document.fonts?.ready.then(() => { update(true); paintMany(); });
  setTimeout(runMany, 400);
} catch (error) {
  $('say').textContent = location.protocol === 'file:'
    ? 'Browsers block this page when it is opened as a file. Start a web server in this folder: python -m http.server 8000'
    : 'The model file did not load. Reload the page to try again.';
  console.error(error);
}
