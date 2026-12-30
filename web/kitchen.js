// The kitchen picture: stove, glass pan of milk, gas valve, person.

const W = 600, H = 500;
const clamp = (v, a = 0, b = 1) => Math.min(b, Math.max(a, v));

const tiles = () => {
  let d = '';
  for (let y = 0, row = 0; y < 340; y += 34, row++) {
    d += `M0 ${y}H${W}`;
    for (let x = row % 2 ? 34 : 0; x < W; x += 68) d += `M${x} ${y}v34`;
  }
  return d;
};
const burnerX = [-62, -46, -30, -14, 2, 18, 34, 50, 66];

export class Kitchen {
  constructor(host) {
    host.innerHTML = `
<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="A pan of milk on a gas stove">
  <defs>
    <linearGradient id="k-wall" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#0f4b4d"/><stop offset="1" stop-color="#16605f"/></linearGradient>
    <linearGradient id="k-steel" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#d9e2df"/><stop offset="1" stop-color="#93aaa7"/></linearGradient>
    <linearGradient id="k-flame" x1="0" y1="1" x2="0" y2="0"><stop offset="0" stop-color="#2f7dff"/><stop offset="1" stop-color="#9fe0ff"/></linearGradient>
    <clipPath id="k-pan"><path d="M196 226h200v92a14 14 0 0 1-14 14H210a14 14 0 0 1-14-14z"/></clipPath>
  </defs>
  <rect width="${W}" height="${H}" fill="url(#k-wall)"/>
  <path d="${tiles()}" stroke="#0d4345" stroke-width="1.5" fill="none"/>
  <path d="M190 96L402 96L520 372H72z" fill="#fbf7ec" opacity=".07"/>

  <!-- hood with the temperature and gas sensors -->
  <path d="M236 0h120v34H236z" fill="#93aaa7"/><path d="M236 0h34v34h-34z" fill="#b7c8c5"/>
  <path d="M206 34h180l34 52H172z" fill="url(#k-steel)"/><path d="M172 86h248v12H172z" fill="#6f8886"/>
  <rect x="246" y="98" width="100" height="6" fill="#fff6d6"/>
  <path d="M296 104v20" stroke="#1c2f30" stroke-width="3"/><circle cx="296" cy="128" r="6" fill="#ffb07c"/>
  <rect x="352" y="98" width="30" height="14" rx="2" fill="#1c2f30"/><circle cx="367" cy="112" r="7" fill="#c9d6d3"/><circle cx="367" cy="112" r="4" fill="#8fa5a2"/>

  <!-- alarm lamp and motion sensor -->
  <rect x="36" y="58" width="56" height="12" rx="2" fill="#1c2f30"/>
  <path id="k-lamp" d="M44 58v-10a20 20 0 0 1 40 0v10z" fill="#5b3324"/>
  <path d="M51 50a13 13 0 0 1 9-13" stroke="#fff" stroke-width="3" opacity=".5" fill="none" stroke-linecap="round"/>
  <g id="k-rays" stroke="#ff5747" stroke-width="5" stroke-linecap="round" opacity="0"><path d="M64 14V2M30 30L20 20M98 30l10-10M22 52H8M106 52h14"/></g>
  <rect x="500" y="40" width="52" height="38" rx="4" fill="#e9efec"/><path d="M509 72a17 17 0 0 1 34 0z" fill="#fff" stroke="#b7c8c5"/><path d="M517 58v14M526 55v17M535 58v14" stroke="#c9d6d3"/>
  <circle id="k-pir" cx="545" cy="47" r="4" fill="#5b3324"/>

  <!-- person -->
  <g id="k-person">
    <path d="M452 250c4-32 28-42 58-42s54 10 58 42l10 130H442z" fill="#e8b04a"/>
    <path d="M510 208c30 0 54 10 58 42l10 130h-44c4-70 0-130-24-172z" fill="#c98f2e"/>
    <path d="M482 240h56l8 140h-72z" fill="#f6efe0"/><path d="M490 212l-6 30M530 212l6 30" stroke="#f6efe0" stroke-width="6"/>
    <path d="M496 184h28v26a14 14 0 0 1-28 0z" fill="#a8683f"/>
    <circle cx="510" cy="164" r="32" fill="#bf7d50"/>
    <path d="M477 164c-3-32 15-46 35-46s37 14 33 48c-6-14-12-22-24-26-14 6-32 6-44 24z" fill="#2a1a16"/>
    <circle cx="524" cy="130" r="16" fill="#2a1a16"/>
    <path d="M494 168v4M515 168v4" stroke="#2a1a16" stroke-width="4" stroke-linecap="round"/><path d="M497 182q8 6 15 0" stroke="#7a4426" stroke-width="3" fill="none" stroke-linecap="round"/>
    <path d="M462 256c-20 18-36 30-54 34" stroke="#e8b04a" stroke-width="26" fill="none" stroke-linecap="round"/><circle cx="410" cy="290" r="13" fill="#bf7d50"/>
  </g>

  <!-- counter and stove -->
  <rect y="372" width="${W}" height="16" fill="#e4e2d5"/><rect y="388" width="${W}" height="6" fill="#a9ab9f"/>
  <rect y="394" width="${W}" height="106" fill="#0a3234"/>
  <rect x="146" y="394" width="300" height="106" fill="#c3d0cd"/><rect x="146" y="394" width="300" height="10" fill="#93aaa7"/>
  <rect x="140" y="362" width="312" height="12" rx="3" fill="#25393a"/>
  <g id="k-knob" transform="translate(296 440)"><circle r="25" fill="#8fa5a2"/><circle r="21" fill="#25393a"/><path id="k-dial" d="M0-18V-4" stroke="#fbf7ec" stroke-width="5" stroke-linecap="round"/></g>

  <!-- gas supply -->
  <path d="M0 440h146" stroke="#c98f2e" stroke-width="12"/><path d="M0 436h146" stroke="#f0c470" stroke-width="3"/>
  <rect x="54" y="418" width="44" height="44" rx="5" fill="#25393a"/><rect id="k-valve" x="71" y="422" width="10" height="36" rx="3" fill="#7ddbb8"/>
  <text id="k-valve-text" x="76" y="484" text-anchor="middle" font-size="16" fill="#f1f7f2">Valve open</text>

  <!-- burner, flames, pan -->
  <path d="M212 362l10-22h148l10 22" fill="none" stroke="#25393a" stroke-width="7"/><rect x="224" y="350" width="144" height="13" rx="4" fill="#3b5353"/>
  <g id="k-flames">${burnerX.map(x => `<path transform="translate(${296 + x - 2} 351)" d="M-8 0C-9-8-2-12 0-22 2-12 9-8 8 0z" fill="url(#k-flame)"/>`).join('')}</g>
  <g clip-path="url(#k-pan)">
    <rect x="196" y="226" width="200" height="106" fill="#cfe9e4" opacity=".22"/>
    <g id="k-milk"><rect x="196" y="0" width="200" height="120" fill="#fbf7ec"/><rect x="352" y="0" width="44" height="120" fill="#e6dfcc"/></g>
  </g>
  <g id="k-foam"></g>
  <path id="k-spill" fill="#fbf7ec"/>
  <path d="M196 222v96a14 14 0 0 0 14 14h172a14 14 0 0 0 14-14v-96" fill="none" stroke="#dff3ef" stroke-width="5" opacity=".85"/>
  <path d="M208 236v74" stroke="#fff" stroke-width="5" opacity=".6" stroke-linecap="round"/>
  <path d="M396 246h52a8 8 0 0 1 0 16h-52z" fill="#25393a"/>

  <!-- readings -->
  <text x="128" y="210" text-anchor="middle" font-size="42" fill="#f1f7f2" id="k-temp"></text>
  <text x="128" y="234" text-anchor="middle" font-size="16" fill="#cfe9e4">at the pan</text>
  <text x="76" y="306" text-anchor="middle" font-size="30" fill="#f4d35e" id="k-gas"></text>
  <text x="76" y="328" text-anchor="middle" font-size="16" fill="#cfe9e4">gas in the air</text>
</svg><canvas></canvas>`;
    const $ = id => host.querySelector('#k-' + id);
    this.el = Object.fromEntries(['lamp', 'rays', 'pir', 'person', 'dial', 'valve', 'valve-text', 'flames', 'milk', 'foam', 'spill', 'temp', 'gas'].map(k => [k, $(k)]));
    this.canvas = host.querySelector('canvas');
    this.ctx = this.canvas.getContext('2d');
    this.host = host;
    this.personX = 0; this.heat = 0; this.foam = 0; this.spill = 0;
    this.haze = Array.from({ length: 110 }, () => this.puff({}));
    this.steam = [];
    this.soft = ['#f4d35e', '#ffffff'].map(color => {          // a soft round puff, drawn once
      const c = document.createElement('canvas'), x = c.getContext('2d');
      c.width = c.height = 64;
      const g = x.createRadialGradient(32, 32, 0, 32, 32, 32);
      g.addColorStop(0, color); g.addColorStop(1, color + '00');
      x.fillStyle = g; x.fillRect(0, 0, 64, 64);
      return c;
    });
    this.watch = new ResizeObserver(() => this.resize());
    this.watch.observe(host);
    this.resize();
  }

  resize() {
    const box = this.host.getBoundingClientRect(), scale = Math.min(2, devicePixelRatio || 1);
    this.canvas.width = box.width * scale; this.canvas.height = box.height * scale;
    this.unit = this.canvas.width / W;
  }
  puff(p) {
    return Object.assign(p, { x: 296 + (Math.random() - 0.5) * 190, y: 356, vx: (Math.random() - 0.5) * 60, vy: -14 - Math.random() * 26,
                              r: 12 + Math.random() * 18, age: Math.random() * 9, life: 7 + Math.random() * 5 });
  }

  /** s: { temp, gas, present, pir, flame (0..1), alarm: 0 none, 1 warning, 2 shutoff } */
  draw(s, dt, now, still) {
    const e = this.el, ease = still ? 1 : clamp(dt * 5);
    e.temp.textContent = `${s.temp.toFixed(0)} °C`;
    e.gas.textContent = `${s.gas.toFixed(0)} ppm`;
    e.pir.setAttribute('fill', s.pir ? '#ff5747' : '#5b3324');

    this.personX += ((s.present ? 0 : 230) - this.personX) * (still ? 1 : clamp(dt * 2.5));
    e.person.setAttribute('transform', `translate(${this.personX.toFixed(1)} 0)`);

    this.heat += (s.flame - this.heat) * ease;
    [...e.flames.children].forEach((f, i) => {
      const flick = still ? 1 : 0.86 + 0.16 * Math.sin(now / 70 + i * 2.1) + 0.08 * Math.sin(now / 31 + i);
      f.setAttribute('transform', `translate(${294 + burnerX[i]} 351) scale(${(0.6 + 0.4 * this.heat).toFixed(2)} ${(this.heat * flick).toFixed(3)})`);
    });
    e.dial.setAttribute('transform', `rotate(${(s.knob * 210).toFixed(0)})`);
    const closed = s.alarm === 2;
    e.valve.setAttribute('fill', closed ? '#ff5747' : '#7ddbb8');
    e.valve.setAttribute('transform', `rotate(${closed ? 0 : 90} 76 440)`);
    e['valve-text'].textContent = closed ? 'Valve shut' : 'Valve open';

    // Milk climbs from 80 °C and spills at 100 °C.
    const boil = clamp((s.temp - 80) / 20);
    this.foam += (boil - this.foam) * ease;
    this.spill = clamp(this.spill + (s.temp >= 99 ? dt * 0.35 : -dt * 0.12));
    const level = 262 - 34 * this.foam;
    e.milk.setAttribute('transform', `translate(0 ${level.toFixed(1)})`);
    let foam = '';
    if (this.foam > 0.03) {
      for (let i = 0; i < 12; i++) {
        const wob = still ? 0 : Math.sin(now / 260 + i * 1.7) * 2.5 * this.foam;
        const arch = Math.sin((i + 0.5) / 12 * Math.PI);
        foam += `<circle cx="${204 + i * 16.7}" cy="${(level - this.foam * (4 + 16 * arch) + wob).toFixed(1)}" r="${(7 + 9 * this.foam).toFixed(1)}" fill="${i > 8 ? '#e6dfcc' : '#fbf7ec'}"/>`;
      }
    }
    e.foam.innerHTML = foam;
    const drop = 150 * this.spill;
    e.spill.setAttribute('d', this.spill < 0.02 ? '' :
      `M190 214h14v${drop * 0.75}a7 7 0 0 1-14 0zM386 214h16v${drop}a8 8 0 0 1-16 0z` + (this.spill > 0.9 ? 'M170 362h40a6 6 0 0 0 0-10h-30zM382 362h46l-12-10h-30z' : ''));

    const blink = s.alarm === 2 && (still || Math.floor(now / 350) % 2 === 0);
    e.lamp.setAttribute('fill', s.alarm === 2 ? (blink ? '#ff5747' : '#8a231c') : s.alarm === 1 ? '#f4d35e' : '#5b3324');
    e.rays.setAttribute('opacity', blink ? 1 : 0);

    this.air(s, still ? 0 : dt);
  }

  /** Gas is invisible in real life. Here it is yellow. */
  air(s, dt) {
    const c = this.ctx, u = this.unit, unburnt = s.loose ? clamp((s.gas - (s.flame > 0.1 ? 350 : 130)) / 300) : 0;
    c.clearRect(0, 0, this.canvas.width, this.canvas.height);
    const count = Math.round(unburnt * this.haze.length);
    this.haze.forEach((p, i) => {
      p.age += dt; p.x += p.vx * dt; p.y += p.vy * dt;
      if (p.age > p.life || p.y < 100) { this.puff(p); p.age = 0; }
      if (i >= count) return;
      const r = (p.r + p.age * 6) * 1.7 * u;
      c.globalAlpha = 0.2 * Math.sin(Math.PI * clamp(p.age / p.life));
      c.drawImage(this.soft[0], p.x * u - r, p.y * u - r, r * 2, r * 2);
    });
    const heat = clamp((s.temp - 55) / 45);
    if (dt && Math.random() < heat * dt * 9) this.steam.push({ x: 230 + Math.random() * 130, y: 222, age: 0, sway: Math.random() * 6 });
    this.steam = this.steam.filter(p => (p.age += dt) < 3);
    for (const p of this.steam) {
      const r = (12 + p.age * 12) * 1.6 * u;
      c.globalAlpha = 0.34 * heat * Math.sin(Math.PI * p.age / 3);
      c.drawImage(this.soft[1], (p.x + Math.sin(p.age * 2 + p.sway) * 9) * u - r, (p.y - p.age * 34) * u - r, r * 2, r * 2);
    }
    c.globalAlpha = 1;
  }
}
