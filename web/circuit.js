// The circuit in wokwi_sim/diagram.json, redrawn: same parts, same pins.

// 5x8 character shapes, one byte per column with the top dot in the lowest bit.
const GLYPHS = {
  ' ': '0000000000', '!': '00005F0000', '-': '0808080808', '.': '0000606000', ':': '0000140000',
  0: '3E5149453E', 1: '00427F4000', 2: '7249494946', 3: '2141494D33', 4: '1814127F10', 5: '2745454539',
  6: '3C4A494931', 7: '4121110907', 8: '3649494936', 9: '464949291E',
  A: '7C1211127C', D: '7F4141413E', E: '7F49494941', F: '7F09090901', G: '3E41415173', H: '7F0808087F', I: '00417F4100',
  K: '7F08142241', L: '7F40404040', M: '7F021C027F', N: '7F0408107F', O: '3E4141413E', R: '7F09192946', S: '2649494932',
  T: '03017F0103', U: '3F4040403F', V: '1F2040201F', W: '3F4038403F', Y: '0304780403', B: '7F49494936', C: '3E41414122', P: '7F09090906', X: '6314081463',
  a: '2054547840', c: '3844444428', d: '384444287F', e: '3854545418', f: '00087E0902', g: '18A4A49C78', h: '7F08040478', i: '00447D4000',
  l: '00417F4000', m: '7C04780478', n: '7C08040478', r: '7C08040408', s: '4854545424', t: '04043F4424', u: '3C4040207C', y: '4C9090907C',
};

const PIN_Y = k => 96 + k * 16;                       // 19 pins on each side
const LEFT = { '3V3': 0, 34: 4, 35: 5, 25: 8, 26: 9, 27: 10, GND: 13 };
const RIGHT = { GND: 0, 22: 2, 21: 5 };
const LX = 372, RX = 468;

const label = (x, y, text, anchor = 'middle', fill = '#f1f7f2', size = 16) =>
  `<text x="${x}" y="${y}" text-anchor="${anchor}" font-size="${size}" fill="${fill}">${text}</text>`;

const WIRES = [
  // id, colour, path. Signals first, then power.
  ['ntc',  '#ffb07c', `M236 72H338V${PIN_Y(4)}H${LX}`],
  ['pot',  '#f4d35e', `M236 192H326V${PIN_Y(5)}H${LX}`],
  ['buz',  '#ffffff', `M194 300H314V${PIN_Y(8)}H${LX}`],
  ['pir',  '#c9adff', `M236 406H326V${PIN_Y(9)}H${LX}`],
  ['rel',  '#7ddbb8', `M${LX} ${PIN_Y(10)}H338V466H556V372H588`],
  ['scl',  '#6ec1ff', `M${RX} ${PIN_Y(2)}H512V210H606V196`],
  ['sda',  '#6ec1ff', `M${RX} ${PIN_Y(5)}H500V222H586V196`],
];
const POWER = [
  ['#e2574c', `M${LX} ${PIN_Y(0)}H286V56H236M286 96V176H236M286 176V390H236M286 96V24H530V232H566V196M530 232V340H588`],
  ['#10201f', `M${RX} ${PIN_Y(0)}H542V244H546V196M542 244V356H588M542 96V34H298V88H236M298 88V208H236M298 208V422H236`],
  ['#10201f', `M${LX} ${PIN_Y(13)}H302V318H194`],
];

const board = () => `
  <rect x="364" y="52" width="112" height="372" rx="5" fill="#0b1416"/><rect x="360" y="48" width="112" height="372" rx="5" fill="#17262a"/>
  <path d="M388 56h56v10h-46v8h46v8h-56" fill="none" stroke="#c9a14a" stroke-width="3"/>
  <rect x="384" y="88" width="66" height="100" rx="2" fill="#aebfbd"/><path d="M384 88h66v8h-66z" fill="#d9e2df"/><path d="M442 96h8v92h-8z" fill="#8ea3a0"/>
  ${label(415, 134, 'ESP32', 'middle', '#25393a', 17)}${label(415, 152, 'WROOM', 'middle', '#25393a', 12)}
  <rect x="396" y="214" width="26" height="26" fill="#0b1416"/><rect x="396" y="262" width="40" height="22" fill="#0b1416"/>
  <rect x="384" y="372" width="18" height="18" rx="2" fill="#c3d0cd"/><circle cx="393" cy="381" r="5" fill="#25393a"/>
  <rect x="430" y="372" width="18" height="18" rx="2" fill="#c3d0cd"/><circle cx="439" cy="381" r="5" fill="#25393a"/>
  <rect x="399" y="398" width="34" height="30" rx="2" fill="#aebfbd"/><path d="M405 418h22v10h-22z" fill="#25393a"/>
  <circle id="c-power" cx="416" cy="330" r="5" fill="#ff5747"/>
  ${Array.from({ length: 19 }, (_, k) => [LX, RX].map(x => `<circle cx="${x - 4}" cy="${PIN_Y(k)}" r="4.5" fill="#d9b25a"/><circle cx="${x - 4}" cy="${PIN_Y(k)}" r="2" fill="#17262a"/>`).join('')).join('')}`;

const pins = [['3V3', 0], [34, 4], [35, 5], [25, 8], [26, 9], [27, 10], ['GND', 13]].map(([n, k]) =>
  `<text x="382" y="${PIN_Y(k) + 4}" font-size="12" fill="#f1f7f2">${k >= 4 && k <= 5 || k === 0 ? '' : n}</text>`).join('');

export class Circuit {
  constructor(host) {
    host.innerHTML = `
<svg viewBox="0 0 860 500" role="img" aria-label="Circuit: an ESP32 wired to a temperature sensor, gas sensor, motion sensor, buzzer, relay and 16 by 2 LCD">
  <defs>
    <pattern id="c-mat" width="25" height="25" patternUnits="userSpaceOnUse"><path d="M25 0H0V25" fill="none" stroke="#1f6d6b"/></pattern>
    <pattern id="c-dots" width="3.6" height="3.6" patternUnits="userSpaceOnUse"><rect width="3" height="3" fill="#2a59d6"/></pattern>
  </defs>
  <rect width="860" height="500" fill="#17605f"/><rect width="860" height="500" fill="url(#c-mat)"/>

  <g fill="none" stroke-linejoin="round" stroke-width="4">
    ${POWER.map(([c, d]) => `<path d="${d}" stroke="${c}"/>`).join('')}
    ${WIRES.map(([id, c, d]) => `<path d="${d}" stroke="#0c4042" stroke-width="7"/><path d="${d}" stroke="${c}"/><path id="w-${id}" d="${d}" stroke="#ffffff" stroke-width="4" stroke-dasharray="7 26" opacity="0"/>`).join('')}
  </g>
  ${board()}${pins}

  <!-- temperature sensor -->
  <g><rect x="96" y="42" width="140" height="60" rx="4" fill="#0c2f31"/><rect x="92" y="38" width="140" height="60" rx="4" fill="#1b2f33"/>
    <path d="M92 62H66M92 76H66" stroke="#b7c8c5" stroke-width="3"/><circle cx="56" cy="69" r="15" fill="#0b1416"/><circle id="c-bead" cx="56" cy="69" r="12" fill="#ffb07c"/>
    <circle cx="228" cy="56" r="4" fill="#d9b25a"/><circle cx="228" cy="72" r="4" fill="#d9b25a"/><circle cx="228" cy="88" r="4" fill="#d9b25a"/>
    ${label(156, 65, 'Temperature')}<text id="c-ntc" x="156" y="85" text-anchor="middle" font-size="16" fill="#ffb07c"></text></g>
  ${label(92, 30, 'NTC on pin 34', 'start')}

  <!-- potentiometer standing in for the gas sensor -->
  <g><rect x="120" y="150" width="116" height="80" rx="4" fill="#0c2f31"/><rect x="116" y="146" width="116" height="80" rx="4" fill="#2b5fa8"/>
    <circle cx="166" cy="186" r="33" fill="#1c3f73"/><circle cx="166" cy="186" r="29" fill="#e9efec"/><g id="c-knob"><path d="M166 186V163" stroke="#2b3f42" stroke-width="7" stroke-linecap="round"/></g>
    <circle cx="228" cy="176" r="4" fill="#d9b25a"/><circle cx="228" cy="192" r="4" fill="#d9b25a"/><circle cx="228" cy="208" r="4" fill="#d9b25a"/></g>
  ${label(20, 180, 'Gas', 'start')}<text id="c-pot" x="20" y="202" font-size="18" fill="#f4d35e"></text>
  ${label(20, 138, 'Potentiometer on pin 35', 'start')}

  <!-- buzzer -->
  <g><circle cx="152" cy="308" r="38" fill="#0c2f31"/><circle cx="148" cy="304" r="38" fill="#1c2a2c"/><circle cx="148" cy="304" r="30" fill="#2b3f42"/><circle cx="148" cy="304" r="7" fill="#0b1416"/>
    <g id="c-waves" fill="none" stroke="#ff5747" stroke-width="5" stroke-linecap="round" opacity="0"><path d="M98 284a32 32 0 0 0 0 40M82 272a52 52 0 0 0 0 64"/></g></g>
  ${label(20, 262, 'Buzzer on pin 25', 'start')}

  <!-- motion sensor -->
  <g><rect x="120" y="366" width="116" height="80" rx="4" fill="#0c2f31"/><rect x="116" y="362" width="116" height="80" rx="4" fill="#2f7a4a"/>
    <circle cx="166" cy="402" r="31" fill="#c9d6d3"/><circle cx="164" cy="400" r="28" fill="#f4f8f6"/>
    <path d="M146 384h36M140 400h48M146 416h36M152 376v48M164 372v56M176 376v48" stroke="#c9d6d3" stroke-width="2"/>
    <circle cx="228" cy="390" r="4" fill="#d9b25a"/><circle cx="228" cy="406" r="4" fill="#d9b25a"/><circle cx="228" cy="422" r="4" fill="#d9b25a"/><circle id="c-pirled" cx="210" cy="374" r="5" fill="#5b3324"/></g>
  ${label(20, 396, 'Motion', 'start')}<text id="c-pir" x="20" y="418" font-size="18" fill="#c9adff"></text>
  ${label(20, 472, 'PIR on pin 26', 'start')}

  <!-- LCD -->
  <g><rect x="526" y="56" width="322" height="140" rx="4" fill="#0c2f31"/><rect x="522" y="52" width="322" height="140" rx="4" fill="#1f6b45"/>
    <circle cx="534" cy="64" r="5" fill="#17605f"/><circle cx="832" cy="64" r="5" fill="#17605f"/><circle cx="832" cy="180" r="5" fill="#17605f"/>
    <rect x="534" y="76" width="298" height="92" rx="3" fill="#1c2a2c"/><rect id="c-glass" x="546" y="88" width="274" height="68" fill="#2450c8"/>
    <path id="c-dim" fill="#2a59d6"/><path id="c-text" fill="#f4faff"/>
    <circle cx="546" cy="184" r="4" fill="#d9b25a"/><circle cx="566" cy="184" r="4" fill="#d9b25a"/><circle cx="586" cy="184" r="4" fill="#d9b25a"/><circle cx="606" cy="184" r="4" fill="#d9b25a"/></g>
  ${label(622, 218, 'LCD on pins 21 and 22', 'start')}

  <!-- relay -->
  <g><rect x="588" y="314" width="196" height="96" rx="4" fill="#0c2f31"/><rect x="584" y="310" width="196" height="96" rx="4" fill="#1b2f33"/>
    <rect x="642" y="322" width="98" height="72" rx="3" fill="#2f6fd0"/><path d="M642 322h98v9h-98z" fill="#5b93e6"/>
    ${label(691, 363, 'RELAY', 'middle', '#fff', 17)}
    <rect x="750" y="318" width="30" height="80" fill="#2f7a4a"/><circle cx="765" cy="334" r="8" fill="#c3d0cd"/><circle cx="765" cy="358" r="8" fill="#c3d0cd"/><circle cx="765" cy="382" r="8" fill="#c3d0cd"/>
    <circle cx="592" cy="340" r="4" fill="#d9b25a"/><circle cx="592" cy="356" r="4" fill="#d9b25a"/><circle cx="592" cy="372" r="4" fill="#d9b25a"/><circle id="c-relled" cx="624" cy="330" r="6" fill="#7ddbb8"/></g>
  <path d="M765 382V436H842" stroke="#c98f2e" stroke-width="8" fill="none"/>
  ${label(584, 298, 'Relay on pin 27', 'start')}<text id="c-rel" x="584" y="436" font-size="18" fill="#f1f7f2"></text>
</svg>`;
    const $ = id => host.querySelector('#' + id);
    this.el = Object.fromEntries(['c-bead', 'c-ntc', 'c-pot', 'c-knob', 'c-waves', 'c-pirled', 'c-pir', 'c-text', 'c-dim', 'c-relled', 'c-rel', 'c-glass'].map(k => [k, $(k)]));
    this.wires = Object.fromEntries(WIRES.map(([id]) => [id, $('w-' + id)]));
    this.offset = 0; this.shown = '';
    this.el['c-dim'].setAttribute('d', this.dots(['', ''], true));
  }

  /** Dots of a 16 x 2 character display as one SVG path. */
  dots(lines, all = false) {
    const size = 2.7, step = 3.1, cellW = 17, cellH = 30;
    let d = '';
    for (let row = 0; row < 2; row++) for (let col = 0; col < 16; col++) {
      const hex = GLYPHS[(lines[row] || '')[col]] ?? GLYPHS[' '];
      for (let x = 0; x < 5; x++) {
        const bits = all ? 0xFF : parseInt(hex.slice(x * 2, x * 2 + 2), 16);
        for (let y = 0; y < 8; y++) if (bits >> y & 1) {
          d += `M${(548 + col * cellW + x * step).toFixed(1)} ${(94 + row * cellH + y * step).toFixed(1)}h${size}v${size}h-${size}z`;
        }
      }
    }
    return d;
  }

  draw(s, dt, now, still) {
    const e = this.el;
    e['c-ntc'].textContent = `${s.temp.toFixed(1)} °C`;
    const hot = Math.min(1, Math.max(0, (s.temp - 25) / 80));
    e['c-bead'].setAttribute('fill', `rgb(${Math.round(110 + 145 * hot)} ${Math.round(150 - 60 * hot)} ${Math.round(140 - 95 * hot)})`);
    e['c-pot'].textContent = `${s.gas.toFixed(0)} ppm`;
    e['c-knob'].setAttribute('transform', `rotate(${(-135 + 270 * Math.min(1, s.gas / 800)).toFixed(1)} 166 186)`);
    e['c-pir'].textContent = s.pir ? 'Seen' : 'No one';
    e['c-pirled'].setAttribute('fill', s.pir ? '#ff5747' : '#5b3324');
    const off = s.alarm === 2;
    e['c-relled'].setAttribute('fill', off ? '#5b3324' : '#7ddbb8');
    e['c-rel'].textContent = off ? 'LOW: gas cut' : 'HIGH: gas on';
    e['c-waves'].setAttribute('opacity', off && (still || Math.floor(now / 200) % 2) ? 1 : 0);
    const key = s.lcd.join('|');
    if (key !== this.shown) { this.shown = key; e['c-text'].setAttribute('d', this.dots(s.lcd)); }

    this.offset -= dt * 60;
    const live = { ntc: !off, pot: !off, pir: !off && s.pir, sda: !off, scl: !off, buz: off, rel: !off };
    for (const id in this.wires) {
      this.wires[id].setAttribute('opacity', live[id] && !still ? 0.85 : 0);
      // The buzzer's path is drawn from the part back to the board, so its pulses run the other way.
      this.wires[id].setAttribute('stroke-dashoffset', ((id === 'buz' ? -1 : 1) * this.offset).toFixed(1));
    }
  }
}
