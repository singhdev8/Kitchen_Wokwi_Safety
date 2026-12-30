// Canvas charts. Each draw call repaints from the run, so scrubbing just works.

import { CONFIDENCE, HORIZON, OVERFLOW, WINDOW, forecastAt } from './brain.js';

export const CLASS_COLORS = ['#7ddbb8', '#ffb07c', '#f4d35e', '#c9adff', '#6ec1ff'];
const INK = '#f1f7f2', SOFT = '#a9cbc4', LINE = '#1b5456', ALARM = '#ff5747';
const FONT = '14px "Plex Sans", system-ui, sans-serif';

function prepare(canvas) {
  const w = canvas.clientWidth, h = canvas.clientHeight, k = Math.min(2, devicePixelRatio || 1);
  if (canvas.width !== Math.round(w * k) || canvas.height !== Math.round(h * k)) {
    canvas.width = Math.round(w * k); canvas.height = Math.round(h * k);
  }
  const c = canvas.getContext('2d');
  c.setTransform(k, 0, 0, k, 0, 0);
  c.clearRect(0, 0, w, h);
  c.font = FONT; c.lineJoin = 'round';
  return { c, w, h };
}

const nice = (span, width) => [5, 10, 20, 30, 60, 120, 300, 600].find(s => width * s / span >= 62) ?? 1200;

/** Shared axes. Returns the two scale functions. */
function frame({ c, w, h }, { x0, x1, y0, y1, ticks, unit, bottom = 24, seconds = true }) {
  const left = 46, right = 12, top = 20;
  const X = v => left + (v - x0) / (x1 - x0) * (w - left - right);
  const Y = v => h - bottom - (v - y0) / (y1 - y0) * (h - top - bottom);
  c.lineWidth = 1; c.strokeStyle = LINE; c.fillStyle = SOFT;
  c.textAlign = 'right'; c.textBaseline = 'middle';
  for (const v of ticks) {
    c.beginPath(); c.moveTo(left, Y(v)); c.lineTo(w - right, Y(v)); c.stroke();
    c.fillText(v, left - 8, Y(v));
  }
  c.textAlign = 'left'; c.fillText(unit, 4, 8);
  if (seconds) {
    c.textAlign = 'center';
    const step = nice(x1 - x0, w - left - right);
    for (let v = Math.ceil(x0 / step) * step; v <= x1; v += step) if (X(v) < w - 24 && X(v) > left + 10) c.fillText(v + ' s', X(v), h - 8);
  }
  return { X, Y, left, right: w - right, top, bottom: h - bottom };
}

function curve(c, from, to, X, Y, value) {
  c.beginPath();
  const step = Math.max(1, Math.floor((to - from) / 1500));
  for (let i = from; i <= to; i += step) c.lineTo(X(i), Y(value(i)));
  c.stroke();
}

function limit(c, f, y, text, color = INK) {
  c.save();
  c.strokeStyle = color; c.lineWidth = 1.5; c.setLineDash([2, 4]);
  c.beginPath(); c.moveTo(f.left, f.Y(y)); c.lineTo(f.right, f.Y(y)); c.stroke();
  c.restore();
  c.fillStyle = color; c.textAlign = 'right'; c.textBaseline = 'bottom';
  c.fillText(text, f.right - 4, f.Y(y) - 2);
}

function markEvents(c, f, view) {
  for (const { at, color } of view.markers) {
    if (at > view.i || at < view.x0) continue;
    c.strokeStyle = color; c.lineWidth = 2;
    c.beginPath(); c.moveTo(f.X(at), f.top); c.lineTo(f.X(at), f.bottom); c.stroke();
  }
}

/** view: { run, i, held, x0, x1, reading(i), markers, shutoff } */
export function drawTemperature(canvas, view) {
  const p = prepare(canvas), { c } = p, { run, i, held, shutoff } = view;
  const f = frame(p, { x0: view.x0, x1: view.x1, y0: 0, y1: 160, ticks: [0, 50, 100, 150], unit: 'Temperature, °C' });
  c.save(); c.beginPath(); c.rect(f.left, 0, f.right - f.left, f.bottom); c.clip();

  // The 30 readings in use
  const from = Math.max(view.x0, held - WINDOW + 1);
  c.fillStyle = 'rgba(251,247,236,.10)';
  c.fillRect(f.X(from), f.top, f.X(held) - f.X(from), f.bottom - f.top);

  if (shutoff !== null && i > shutoff) {          // what would have happened
    c.strokeStyle = '#ffb07c'; c.globalAlpha = 0.75; c.lineWidth = 1.5; c.setLineDash([5, 5]);
    curve(c, shutoff, i, f.X, f.Y, k => run.temp[k]);
    c.setLineDash([]); c.globalAlpha = 1;
  }
  c.strokeStyle = '#ffb07c'; c.lineWidth = 2.5;
  curve(c, Math.floor(view.x0), i, f.X, f.Y, k => view.reading(k).temp);

  const fit = i === held && forecastAt(run, held);
  if (fit) {
    // A steep line leaves the chart, so stop it at the top edge.
    const reach = fit.value > 156 ? (156 - fit.intercept) / fit.slope : WINDOW + HORIZON;
    const end = held - WINDOW + reach, tip = Math.min(fit.value, 156), y0 = fit.intercept;
    c.strokeStyle = c.fillStyle = INK; c.lineWidth = 2.5; c.setLineDash([9, 6]);
    c.beginPath(); c.moveTo(f.X(held - WINDOW), f.Y(y0)); c.lineTo(f.X(end), f.Y(tip)); c.stroke();
    c.setLineDash([]);
    const x = Math.min(f.X(end), f.right - 6), y = f.Y(tip);
    c.beginPath(); c.arc(x, y, 6, 0, 7); c.fill();
    c.textAlign = x > f.right - 130 ? 'right' : 'left'; c.textBaseline = 'middle';
    c.font = '600 15px "Plex Sans", system-ui, sans-serif';
    c.fillText(`${fit.value.toFixed(0)} °C in 60 s`, x + (x > f.right - 130 ? -13 : 13), y + 4);
    c.font = FONT;
  }
  c.restore();
  limit(c, f, OVERFLOW, 'Milk boils over, 100 °C');
  limit(c, f, 88, '', ALARM);
  c.fillStyle = ALARM; c.textAlign = 'right'; c.textBaseline = 'top'; c.fillText('Rule 1 limit, 88 °C', f.right - 4, f.Y(88) + 3);
  markEvents(c, f, view);
}

export function drawGas(canvas, view) {
  const p = prepare(canvas), { c } = p, { run, i, shutoff } = view, max = 700;
  const f = frame(p, { x0: view.x0, x1: view.x1, y0: 0, y1: max, ticks: [0, 200, 400, 600], unit: 'Gas, ppm' });
  c.save(); c.beginPath(); c.rect(f.left, 0, f.right - f.left, f.bottom); c.clip();
  if (shutoff !== null && i > shutoff) {
    c.strokeStyle = '#f4d35e'; c.globalAlpha = 0.75; c.lineWidth = 1.5; c.setLineDash([5, 5]);
    curve(c, shutoff, i, f.X, f.Y, k => run.gas[k]);
    c.setLineDash([]); c.globalAlpha = 1;
  }
  c.strokeStyle = '#f4d35e'; c.lineWidth = 2.5;
  curve(c, Math.floor(view.x0), i, f.X, f.Y, k => view.reading(k).gas);
  c.restore();
  limit(c, f, run.limits.gas, `Rule 2 limit, ${run.limits.gas} ppm`, ALARM);
  markEvents(c, f, view);
}

/** Two ribbons: motion sensor, and the forest's answer (solid above 80%). */
export function drawClasses(canvas, view) {
  const p = prepare(canvas), { c, w, h } = p, { run, held } = view, left = 46, right = 12;
  const X = v => left + (v - view.x0) / (view.x1 - view.x0) * (w - left - right);
  const size = Math.max(1, X(1) - X(0) + 0.5);
  c.textBaseline = 'middle'; c.textAlign = 'left'; c.fillStyle = SOFT;
  c.fillText('Motion seen', left, 8); c.fillText('Random Forest (faint below 80% sure)', left, h / 2 + 9);
  for (let i = Math.max(0, Math.floor(view.x0)); i <= held; i++) {
    c.fillStyle = run.presence[i] ? '#f1f7f2' : LINE;
    c.fillRect(X(i), 18, size, 14);
    if (run.cls[i] === null) continue;
    c.globalAlpha = run.conf[i] >= CONFIDENCE ? 1 : 0.3;
    c.fillStyle = CLASS_COLORS[run.cls[i]];
    c.fillRect(X(i), h / 2 + 20, size, 16);
    c.globalAlpha = 1;
  }
}

/** One row per run: the forest's first alert joined to the rule. */
export function drawMany(canvas, rows, color, hasRule) {
  const p = prepare(canvas), { c, h } = p;
  const max = Math.max(60, ...rows.map(r => Math.max(r.alert ?? 0, r.rule ?? 0, r.leave ?? 0))) * 1.06;
  const f = frame(p, { x0: 0, x1: max, y0: 0, y1: 1, ticks: [], unit: '' });
  const sorted = [...rows].sort((a, b) => (a.rule ?? a.alert ?? 1e9) - (b.rule ?? b.alert ?? 1e9));
  const y = k => f.top + 8 + (k + 0.5) * (h - 24 - f.top - 8) / Math.max(1, rows.length);
  c.strokeStyle = LINE; c.lineWidth = 1;
  c.beginPath(); c.moveTo(f.left, f.bottom); c.lineTo(f.right, f.bottom); c.stroke();
  sorted.forEach((r, k) => {
    const other = r.rule ?? r.leave;
    if (r.alert !== null && other != null) {
      c.strokeStyle = color; c.globalAlpha = 0.4; c.lineWidth = 1.5;
      c.beginPath(); c.moveTo(f.X(r.alert), y(k)); c.lineTo(f.X(other), y(k)); c.stroke(); c.globalAlpha = 1;
    }
    if (r.leave != null) { c.fillStyle = INK; c.beginPath(); c.arc(f.X(r.leave), y(k), 2.4, 0, 7); c.fill(); }
    if (r.rule !== null) { c.fillStyle = ALARM; c.beginPath(); c.arc(f.X(r.rule), y(k), 2.8, 0, 7); c.fill(); }
    if (r.alert !== null) { c.fillStyle = color; c.beginPath(); c.arc(f.X(r.alert), y(k), 2.8, 0, 7); c.fill(); }
  });
  c.textBaseline = 'middle'; c.textAlign = 'left';
  let x = f.left;
  const key = [[color, 'Forest alert'], ...(hasRule ? [[ALARM, 'Rule']] : []), ...(rows[0]?.leave != null ? [[INK, 'Person leaves']] : [])];
  for (const [col, text] of key) {
    c.fillStyle = col; c.beginPath(); c.arc(x + 5, 9, 5, 0, 7); c.fill();
    c.fillStyle = INK; c.fillText(text, x + 15, 9); x += c.measureText(text).width + 36;
  }
}
