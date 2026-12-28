// What the pages share: state, numbers with units, colours, the server, small pieces of HTML.
export const $ = q => document.querySelector(q), esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'})[c]);
// cur: the chosen sample {ds, file, i}; smp: its picture, once read
export const S = {rows: [], view: [], sel: -1, cur: null, smp: null, t: 0, mode: 'cond', tab: 'one', hidden: new Set(), token: 0};
// ---- numbers with units
const sup = n => String(n).replace(/./g, c => '⁰¹²³⁴⁵⁶⁷⁸⁹'[c] ?? '⁻');
export const num = (v, n = 3) => { if (v == null || !isFinite(v)) return '–'; if (v === 0) return '0'; const a = Math.abs(v); if (a >= 1e6 || a < 1e-4) { const e = Math.floor(Math.log10(a)+1e-9); return `${+(v/10**e).toPrecision(n)}×10${sup(e)}`; } return a >= 1000 ? Math.round(v).toLocaleString('en-US') : String(+v.toPrecision(n)); };
export const STEP = {Pa: [[1e9, 'GPa'], [1e6, 'MPa'], [1e3, 'kPa'], [1, 'Pa']], 'Pa/m': [[1e6, 'MPa/m'], [1e3, 'kPa/m'], [1, 'Pa/m']], N: [[1e6, 'MN'], [1e3, 'kN'], [1, 'N'], [1e-3, 'mN']], 'N·m': [[1e6, 'MN·m'], [1e3, 'kN·m'], [1, 'N·m'], [1e-3, 'mN·m']], m: [[1, 'm'], [1e-3, 'mm'], [1e-6, 'µm'], [1e-9, 'nm']], 'm²': [[1, 'm²'], [1e-4, 'cm²'], [1e-6, 'mm²']], 'm³': [[1, 'm³'], [1e-6, 'cm³'], [1e-9, 'mm³']], kg: [[1e3, 't'], [1, 'kg'], [1e-3, 'g'], [1e-6, 'mg']], s: [[1, 's'], [1e-3, 'ms'], [1e-6, 'µs'], [1e-9, 'ns']], Hz: [[1e6, 'MHz'], [1e3, 'kHz'], [1, 'Hz']]};
export const si = (v, u, n = 3) => { if (v == null || !isFinite(v)) return '–'; const s = STEP[u]; if (!s || v === 0) return `${num(v, n)}${u ? ' '+u : ''}`; const a = Math.abs(v)*1.0000001, k = s.find(q => a >= q[0]) || s[s.length-1]; return `${num(v/k[0], n)} ${k[1]}`; };
export const pct = v => v == null ? '–' : `${num(100*v)} %`, int = v => v == null ? '–' : Math.round(v).toLocaleString('en-US');
export const bytes = v => v < 1e3 ? `${v} B` : v < 1e6 ? `${num(v/1e3)} kB` : v < 1e9 ? `${num(v/1e6)} MB` : `${num(v/1e9)} GB`;
export const dirText = d => { if (!d) return '–'; const k = d.findIndex(v => Math.abs(v) > .99999); return k >= 0 ? `${d[k] > 0 ? '+' : '−'}${'xyz'[k]}` : `(${d.map(v => (Math.abs(v) < 5e-4 ? '0' : v.toFixed(2)).replace('-', '−')).join(', ')})`; };
// ---- colours
const css = k => getComputedStyle(document.documentElement).getPropertyValue(k).trim();
export const hex = s => [1, 3, 5].map(i => parseInt(s.length === 4 ? s[(i+1)/2]+s[(i+1)/2] : s.slice(i, i+2), 16));
export const K = {};
export const palette = () => { K.dark = document.documentElement.dataset.theme === 'dark'; for (const k of ['s1', 's2', 's3', 's4', 's5', 's6', 's7', 's8', 'body', 'partial', 'surface', 'ink', 'ink2', 'grid', 'axis']) K[k] = css('--'+k); K.load = [K.s2, K.s4, K.s8, K.s5]; K.parts = ['s1', 's2', 's3', 's4', 's5', 's6', 's7', 's8'].map(k => K[k]); };
const lerp = (a, b, t) => a.map((v, i) => Math.round(v+(b[i]-v)*t)), SEQ = ['#cce3fd', '#75b0f2', '#257de0', '#0e3d7e'].map(hex);
export const ramp = (t, rev) => { t = Math.min(1, Math.max(0, t)); if (K.dark !== !!rev) t = 1-t; const i = Math.min(2, Math.floor(3*t)); return lerp(SEQ[i], SEQ[i+1], 3*t-i); };
export const diverge = t => { t = Math.min(1, Math.max(-1, t)); return lerp(hex(K.dark ? '#474747' : '#e7e7e7'), hex(t < 0 ? '#257de0' : '#ec4647'), Math.abs(t)); };
export const rampCss = (f, a = 0, b = 1) => `linear-gradient(90deg,${Array.from({length: 13}, (_, i) => `rgb(${f(a+(b-a)*i/12)})`).join(',')})`;
export const key = (k, t, v = '') => `<div class="key"><i class="sw" style="background:${k}"></i>${esc(t)}<span>${esc(v)}</span></div>`;
export const scale = (t, g, lo, hi) => `<div>${esc(t)}</div><div class="ramp" style="background:${g}"></div><div class="ends"><span>${lo}</span><span>${hi}</span></div>`;
// ---- server
export async function get(path, q, signal, wait) { const u = path+(q ? '?'+new URLSearchParams(q) : ''); for (;;) { const r = await fetch(u, {signal}); if (r.status === 202) { const b = await r.json(); wait && wait(b); await new Promise(f => setTimeout(f, 600)); continue; } if (!r.ok) { let m = r.statusText; try { m = (await r.json()).error || m; } catch {} throw new Error(m); } return r; } }
export const json = async (path, q, signal) => (await get(path, q, signal)).json();
const TYPED = {float32: Float32Array, int32: Int32Array, uint8: Uint8Array, float64: Float64Array, int64: BigInt64Array};
export const unpack = b => { const n = new DataView(b).getUint32(0, true), h = JSON.parse(new TextDecoder().decode(new Uint8Array(b, 4, n))), a = {}; for (const [k, [t, s, p]] of Object.entries(h.arrays)) a[k] = new TYPED[t](b, 4+n+p, s.reduce((x, y) => x*y, 1)); return {info: h.info, a}; };
export const binary = async (path, q, signal) => unpack(await (await get(path, q, signal)).arrayBuffer());
// ---- hover text
const hover = $('#hover');
export const tell = (e, html) => { if (!html) { hover.hidden = true; return; } hover.innerHTML = html; hover.hidden = false; const r = hover.getBoundingClientRect(); hover.style.left = Math.max(4, Math.min(innerWidth-r.width-8, e.clientX+14))+'px'; hover.style.top = Math.max(4, e.clientY+18+r.height > innerHeight ? e.clientY-r.height-12 : e.clientY+18)+'px'; };
document.addEventListener('pointermove', e => { const q = e.target.closest?.('[data-tip]'); if (q) tell(e, esc(q.dataset.tip)); else if (!e.target.closest?.('[data-own]')) hover.hidden = true; });
// ---- pieces of HTML
export const dl = q => `<dl>${q.filter(x => x && x[1] != null && x[1] !== '' && x[1] !== false).map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join('')}</dl>`, sec = (t, h) => h ? `<h3>${t}</h3>${h}` : '', two = (a, b) => a && b && a !== b ? `${esc(a)} <span class="en">${esc(b)}</span>` : esc(a || b || '');
export function histo(v, {log, lo, hi, n = 28, label, f, what = '요소'}) { // distribution of values
  const A = log ? Math.log(lo) : lo, B = (log ? Math.log(hi) : hi), m = new Array(n).fill(0); if (!(B-A > 1e-9*Math.max(Math.abs(A), Math.abs(B), 1e-30))) return ''; let all = 0; for (const x of v) { if (!isFinite(x)) continue; m[Math.max(0, Math.min(n-1, Math.floor(((log ? Math.log(x) : x)-A)/(B-A)*n)))]++; all++; } const W = 360, Hh = 62, w = W/n, mx = Math.max(...m), e = i => { const q = A+(B-A)*i/n; return f(log ? Math.exp(q) : q); };
  return `<svg viewBox="0 0 ${W} ${Hh+17}" width="100%" role="img" aria-label="${esc(label)}">${m.map((k, i) => { const h = k ? Math.max(1.5, k/mx*(Hh-4)) : 0, r = Math.min(3, h/2, w/2-1), x = i*w+1, y = Hh-h, ww = w-2; return `<g data-tip="${esc(`${e(i)} – ${e(i+1)}: ${what} ${int(k)}개 (${pct(k/all)})`)}"><rect x="${i*w}" y="0" width="${w}" height="${Hh}" fill="transparent"/>${k ? `<path d="M${x},${Hh}V${y+r}q0,${-r} ${r},${-r}h${ww-2*r}q${r},0 ${r},${r}V${Hh}z" fill="var(--s1)"/>` : ''}</g>`; }).join('')}<line x1="0" x2="${W}" y1="${Hh}" y2="${Hh}" stroke="var(--axis)"/><text x="0" y="${Hh+13}">${e(0)}</text><text x="${W/2}" y="${Hh+13}" text-anchor="middle">${esc(label)}</text><text x="${W}" y="${Hh+13}" text-anchor="end">${e(n)}</text></svg>`;
}
export const extent = v => { let lo = Infinity, hi = -Infinity; for (const x of v) if (isFinite(x)) { if (x < lo) lo = x; if (x > hi) hi = x; } return [lo, hi]; };
export const SPLIT = {train: '학습용', val: '검증용 (학습 중)', infer: '검증용 (_infer 파일)', '-': '아직 나누지 않음'};
