// What both 3D pages share: the view itself, fields of the shown sample, colour ranges, the cut, the time bar, the box at a node.
import {View} from './gl.js';
import {$, S, K, esc, num, si, hex, ramp, diverge, rampCss, scale, binary, tell} from './util.js';

export const V = new View($('#gl'));
export function sceneColors() { V.bg = hex(K.surface).map(v => v/255); V.edgeColor = K.dark ? [10, 10, 10, 120] : [40, 40, 40, 75]; }
function triad(R) { const cv = $('#triad'), g = cv.getContext('2d'); g.clearRect(0, 0, 150, 150); g.font = '600 24px system-ui'; g.lineWidth = 4; g.lineCap = 'round'; const q = [0, 1, 2].map(i => ({i, x: R[i], y: R[3+i], z: R[6+i]})).sort((a, b) => a.z-b.z); for (const a of q) { g.strokeStyle = g.fillStyle = K.ink; g.globalAlpha = a.z < -.05 ? .45 : .9; g.beginPath(); g.moveTo(75, 75); g.lineTo(75+44*a.x, 75-44*a.y); g.stroke(); g.fillText('xyz'[a.i], 75+60*a.x-7, 75-60*a.y+7); } g.globalAlpha = 1; }
V.onpaint = triad;
export const busy = on => { $('#wait').hidden = !on; };

// ---- values of variables over all frames and nodes, [frame*N + node], read once per sample
export async function field(s, names) {
  const miss = names.filter(n => !s.fields.has(n));
  if (miss.length) { const b = await binary('/api/field', {...s.q, names: miss.join(',')}), [, T, N] = b.info.shape; miss.forEach((n, j) => s.fields.set(n, b.a.v.subarray(j*T*N, (j+1)*T*N))); }
  return names.map(n => s.fields.get(n));
}
export const magnitude = parts => { const o = new Float32Array(parts[0].length); for (const p of parts) for (let i = 0; i < o.length; i++) o[i] += p[i]*p[i]; for (let i = 0; i < o.length; i++) o[i] = Math.sqrt(o[i]); return o; };
export const frameOfMax = (v, N) => { let t = 0, m = -1; for (let i = 0; i < v.length; i++) { const a = Math.abs(v[i]); if (a > m) { m = a; t = i/N|0; } } return t; };
export function perFrame(v, N) { const lo = [], hi = [], mean = []; for (let t = 0; t*N < v.length; t++) { let a = Infinity, b = -Infinity, s = 0, n = 0; for (let i = t*N; i < (t+1)*N; i++) { const q = v[i]; if (!isFinite(q)) continue; if (q < a) a = q; if (q > b) b = q; s += q; n++; } lo.push(n ? a : 0); hi.push(n ? b : 0); mean.push(n ? s/n : 0); } return {lo, hi, mean}; }

// ---- colours of values. Signed values: blue - grey - red about zero; others: one ramp from low to high.
export function range(v, clip) {
  let lo = Infinity, hi = -Infinity; for (const x of v) if (isFinite(x)) { if (x < lo) lo = x; if (x > hi) hi = x; } if (lo > hi) lo = hi = 0; const full = [lo, hi];
  if (clip && hi > lo) { const step = Math.max(1, v.length/200000|0), q = []; for (let i = 0; i < v.length; i += step) if (isFinite(v[i])) q.push(v[i]); q.sort((a, b) => a-b); const a = q[Math.floor(.005*(q.length-1))], b = q[Math.ceil(.995*(q.length-1))]; if (b > a) { lo = a; hi = b; } }
  const div = lo < 0 && hi > 0; if (div) { hi = Math.max(-lo, hi); lo = -hi; } else if (lo >= 0 && lo < .2*hi) lo = 0; if (!(hi > lo)) hi = lo+(Math.abs(lo) || 1);
  return {lo, hi, div, full};
}
export function painter(R) { // value -> [r, g, b], through a table of 256 colours
  const lut = Array.from({length: 256}, (_, i) => R.div ? diverge(i/127.5-1) : ramp(i/255)), a = 255/(R.hi-R.lo), none = hex(K.body);
  return x => isFinite(x) ? lut[Math.max(0, Math.min(255, (x-R.lo)*a+.5|0))] : none;
}
export function legendOf(title, R, unit) { const f = x => si(x, unit); if (R.full[0] === R.full[1]) return scale(title, rampCss(() => ramp(0)), f(R.full[0]), '모든 절점이 같은 값'); const cut = R.full[0] < R.lo-1e-9*Math.abs(R.lo) || R.full[1] > R.hi+1e-9*Math.abs(R.hi); return scale(title, R.div ? rampCss(diverge, -1, 1) : rampCss(ramp), (cut && R.full[0] < R.lo ? '≤ ' : '')+f(R.lo), (cut && R.full[1] > R.hi ? '≥ ' : '')+f(R.hi)); }

// ---- the cut plane, from the controls above the picture
export function cutPlane() {
  const ax = $('#cut').value, w = ax !== '' && +ax; $('#cutat').hidden = $('#cutside').hidden = ax === '';
  return ax === '' || !V.lo ? null : {axis: w, at: V.lo[w]+(V.hi[w]-V.lo[w])*$('#cutat').value/1000, side: S.side || 1};
}

// ---- deformed shape: factor on the displacement
const nice = v => { const e = 10**Math.floor(Math.log10(v)-1); return Math.round(v/e)*e; };
export function deformFactor(umax, dflt) { // S.deform: the user's choice, else dflt
  const auto = umax > 0 ? nice(Math.max(1, .08*V.D/umax)) : 1, of = {off: 0, true: 1, auto, more: 3*auto}, w = S.deform ?? dflt, e = $('#deform');
  e.options[2].text = umax > 0 ? `확대 (×${num(auto)}${auto === 1 ? ', 실제 크기' : ''})` : '확대'; e.options[3].text = umax > 0 ? `더 확대 (×${num(3*auto)})` : '더 확대'; e.value = w;
  return of[w];
}

// ---- time bar: slider, and curves over the frames. lines: [{label, color, f: one value per frame}]
let playing = 0, bar = null;
export function stop() { clearInterval(playing); playing = 0; const b = $('#play'); if (b) b.textContent = '재생'; }
function place() { // slider, label and cursor at the shown frame
  const t = S.t; $('#frame').value = t; $('#now').textContent = `frame ${t} / ${bar.T-1}${bar.dt ? ', '+si(t*bar.dt, 's') : ''}`; const q = $('#cur'); if (q) { q.setAttribute('x1', bar.X(t)); q.setAttribute('x2', bar.X(t)); }
}
export function frameTo(t) { S.t = t; if (S.smp) S.smp.touched = true; if (!bar) return; place(); bar.on(t); } // the user picked a frame
export function timeBar({T, dt, lines, note, on}) { // the page paints the frame S.t itself; `on` is for the changes the user makes
  const B = $('#time'), was = playing; stop(); B.hidden = !(T > 1); bar = null; if (B.hidden) return;
  const W = 900, H = 104, x0 = 58, x1 = W-8, all = lines.flatMap(q => q.f).filter(isFinite), lo = Math.min(0, ...all), hi = Math.max(0, ...all, lo+1e-30), X = t => x0+(x1-x0)*t/(T-1), Y = v => 6+(H-12)*(hi-v)/(hi-lo), tick = [...new Set([hi, 0, lo])], plot = T > 2 && lines.length;
  bar = {T, dt, X, on};
  B.innerHTML = `<div class="play"><button id="play">재생</button><input id="frame" type="range" min="0" max="${T-1}" value="${S.t}" aria-label="frame"><span id="now"></span></div>${plot ? `<div class="en curves"><span>${esc(note)}</span>${lines.map(q => `<span><i class="sw" style="background:${q.color}"></i>${esc(q.label)}</span>`).join('')}</div><svg id="plot" data-own viewBox="0 0 ${W} ${H+16}" width="100%" style="cursor:pointer;touch-action:none">${tick.map(v => `<line x1="${x0}" x2="${x1}" y1="${Y(v)}" y2="${Y(v)}" stroke="var(--${v ? 'grid' : 'axis'})"/><text x="${x0-6}" y="${Y(v)+4}" text-anchor="end">${num(v)}</text>`).join('')}${lines.map(q => `<polyline fill="none" stroke="${q.color}" stroke-width="2" stroke-linejoin="round" points="${q.f.map((v, t) => `${X(t).toFixed(1)},${Y(v).toFixed(1)}`).join(' ')}"/>`).join('')}<line id="cur" y1="2" y2="${H-2}" stroke="var(--ink)"/><text x="${x0}" y="${H+13}">${dt ? '0 s' : 'frame 0'}</text><text x="${x1}" y="${H+13}" text-anchor="end">${dt ? si(dt*(T-1), 's') : `frame ${T-1}`}</text></svg>` : ''}`;
  const start = () => { $('#play').textContent = '멈춤'; playing = setInterval(() => frameTo((S.t+1)%T), Math.max(40, 6000/T)); };
  $('#play').onclick = () => playing ? stop() : start(); $('#frame').oninput = e => { stop(); frameTo(+e.target.value); };
  const sv = $('#plot'); if (sv) { const tAt = e => { const r = sv.getBoundingClientRect(); return Math.max(0, Math.min(T-1, Math.round(((e.clientX-r.left)/r.width*W-x0)/(x1-x0)*(T-1)))); }; sv.onpointerdown = e => { stop(); sv.setPointerCapture(e.pointerId); frameTo(tAt(e)); }; sv.onpointermove = e => { const t = tAt(e); if (e.buttons) frameTo(t); tell(e, `frame ${t}${dt ? ', '+si(t*dt, 's') : ''}<br>`+lines.map(q => `<span class="key"><i class="sw" style="background:${q.color}"></i>${esc(q.label)}<span>${num(q.f[t])}</span></span>`).join('')); }; sv.onpointerleave = () => tell(); }
  place(); if (was) start();
}

// ---- the box at a picked node
export function tip(rows, x, y) {
  const T = $('#tip'); if (!rows) { T.hidden = true; return; }
  T.innerHTML = `<dl>${rows.map(q => `<dt>${esc(q[0])}</dt><dd>${esc(q[1])}</dd>`).join('')}</dl>`; T.hidden = false; const st = $('#stage'); T.style.left = Math.max(4, Math.min(x+12, st.clientWidth-T.offsetWidth-6))+'px'; T.style.top = Math.max(4, Math.min(y+12, st.clientHeight-T.offsetHeight-6))+'px';
}
