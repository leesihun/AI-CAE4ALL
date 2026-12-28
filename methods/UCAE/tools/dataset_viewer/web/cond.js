// 3D page of a structural sample: its analysis conditions, as they were set, and its results on the same mesh.
import {add, sub, unit, norm, cross, dot} from './gl.js';
import {$, S, K, esc, num, STEP, si, pct, int, dirText, hex, ramp, diverge, rampCss, key, scale, json, dl, sec, two, histo, SPLIT} from './util.js';
import {V, sceneColors, field, magnitude, frameOfMax, perFrame, range, painter, legendOf, cutPlane, deformFactor, timeBar, tip, busy} from './scene.js';

const HIST = {steady: '일정', 'ramp and hold': '올린 뒤 유지', 'steps up': '두 단계로 올림', 'ramp up, hold and down': '올림, 유지, 내림', 'unload and reload': '내렸다가 다시 올림', release: '걸려 있던 하중을 풂', 'smooth pulse': '부드러운 pulse', 'half-sine shock': '반파 sine 충격', 'two impacts': '충격 두 번', cycles: '반복(sine)', 'cycles about a mean': '평균 하중 + 반복', 'growing cycles': '커지는 반복', 'decaying cycles': '줄어드는 반복', 'several frequencies': '여러 주파수', sweep: '주파수 sweep', random: '불규칙', drop: '낙하'};
export const histKo = s => s === 'none' ? '' : String(s || '').split(/\s*(?:\+|;|\|)\s*/).map(x => HIST[x] || x).join(' + ');
const MOVED = {no: '이동 없음', 'elastic foundation': '탄성 지반', settlement: '지반 침하', support: '받침 하나를 이동', grip: '물린 면을 이동', base: '받침 전체를 흔듦', 'prescribed movement': '지정한 이동', yes: '이동 있음'};
export const movedKo = s => MOVED[s] || s;
const TYPE = {p: '압력', F: '힘', bear: '베어링 하중', M: '모멘트', hydro: '수압', rot: '회전(원심력)', g: '가속도', sum: '표면 하중 합계', body: '체적력'};
const AMOUNT = {p: 'Pa', F: 'N', bear: 'N', M: 'N·m', hydro: 'Pa/m', g: 'm/s²', body: 'm/s²'};
const loadSize = l => l.type === 'rot' ? `${num(l.amount*30/Math.PI)} rpm` : l.type === 'sum' ? si(norm(l.force), 'N') : si(Math.abs(l.amount), AMOUNT[l.type] || '');
const loadName = l => l.ko || l.name || TYPE[l.type];
const at = (l, t = S.t) => l.f[Math.min(t, l.f.length-1)] ?? 0;
const U = ['displacement_x', 'displacement_y', 'displacement_z'];
const MODES = {cond: '조건', part: '파트', size: '요소 크기', quality: '요소 품질', tr: 'traction 크기', mv: '지정 변위 크기', dT: '온도 변화'};
const isField = m => m === 'umag' || m.startsWith('v:');
const near = (P, Q) => { const o = new Int32Array(P.length/3); for (let i = 0; i < o.length; i++) { let b = 1e30; for (let j = 0; j < Q.length; j += 3) { const d = (P[3*i]-Q[j])**2+(P[3*i+1]-Q[j+1])**2+(P[3*i+2]-Q[j+2])**2; if (d < b) { b = d; o[i] = j/3; } } } return o; };

export function show(s, old) {
  const {info: I, a} = s, same = old && old.info.view === 'cond' && old.info.shape === I.shape && old.a.X.length === a.X.length; V.setMesh(a); if (!same) { S.hidden = new Set(); $('#apart').value = 0; }
  const n = a.tri.length/6; s.loadOf = new Int8Array(n).fill(-1); I.loads.forEach((l, j) => { const L = a['lt'+j]; if (L) for (let t = 0; t < L.length; t += 6) { const k = V.surf.get(V.key(L[t], L[t+1], L[t+2])); if (k !== undefined) s.loadOf[k] = j; } });
  if (!same) V.look(bestView(s));
  // arrows: which way does the load point at the surface there (push: the head touches the surface, pull: the tail does)
  s.arrow = I.loads.map((l, j) => { const p = a['ap'+j], v = a['av'+j], L = a['lt'+j]; if (!p || l.volume_load) return null; const m = L.length/6, ce = new Float32Array(3*m), nn = new Float32Array(3*m), X = a.X, P = k => [X[3*k], X[3*k+1], X[3*k+2]]; for (let t = 0; t < m; t++) { const [A, B, C] = [P(L[6*t]), P(L[6*t+1]), P(L[6*t+2])]; ce.set(A.map((x, i) => (x+B[i]+C[i])/3), 3*t); nn.set(cross(sub(B, A), sub(C, A)), 3*t); } const q = near(p, ce); let mx = 0; for (let i = 0; i < v.length; i += 3) mx = Math.max(mx, Math.hypot(v[i], v[i+1], v[i+2])); return Array.from(q, (t, i) => { const d = [v[3*i], v[3*i+1], v[3*i+2]]; return {p: [p[3*i], p[3*i+1], p[3*i+2]], v: d.map(x => x/(mx || 1)), side: dot(d, [nn[3*t], nn[3*t+1], nn[3*t+2]]), node: L[6*t]}; }); });
  s.move = a.mvp && (() => { let m = 0; for (let i = 0; i < a.mvv.length; i += 3) m = Math.max(m, Math.hypot(a.mvv[i], a.mvv[i+1], a.mvv[i+2])); const q = near(a.mvp, a.X); return Array.from(q, (k, i) => ({p: [0, 1, 2].map(j => a.mvp[3*i+j]), v: [0, 1, 2].map(j => a.mvv[3*i+j]/m), node: k})); })();
  s.T = I.frames || I.time?.frames || I.loads[0]?.f.length || I.moved?.f.length || 1; const f = I.loads[0]?.f || I.moved?.f;
  s.loadPeak = f && f.length > 1 ? f.reduce((b, v, i) => Math.abs(v) > Math.abs(f[b])+1e-6 ? i : b, 0) : s.T-1; S.t = s.loadPeak; s.timeKey = null; s.range = {}; s.U3 = U.every(n => I.vars.some(v => v.name === n));
  controls(); panel(); paint();
}
function bestView(s) { // of eight oblique directions, the one that shows most of the loaded, held and contact faces
  const {a} = s, X = a.X, D = [[1, -1.5], [-1, -1.5], [1, 1.5], [-1, 1.5]].flatMap(q => [.9, -.7].map(z => [...q, z])), L = D.map(() => 0), H = D.map(() => 0), P = k => [X[3*k], X[3*k+1], X[3*k+2]]; let nl = 0, nh = 0;
  for (let t = 0; t < a.te.length; t++) { const l = s.loadOf[t] >= 0, h = a.hold[a.tri[6*t]] && a.hold[a.tri[6*t+1]] && a.hold[a.tri[6*t+2]]; if (!l && !h) continue; const A = P(a.tri[6*t]), n = cross(sub(P(a.tri[6*t+1]), A), sub(P(a.tri[6*t+2]), A)), w = norm(n); if (l) nl += w; else nh += w; D.forEach((d, i) => { const q = Math.max(0, dot(n, unit(d))); if (l) L[i] += q; else H[i] += q; }); }
  const v = D.map((d, i) => (nl ? L[i]/nl : 0)+.6*(nh ? H[i]/nh : 0)+(d[2] > 0 ? .18 : 0)+(i === 0 ? .04 : 0)); return D[v.indexOf(Math.max(...v))];
}
export function controls() {
  const {info: I} = S.smp, ok = {cond: 1, part: I.parts.length > 1, size: 1, quality: 1, tr: I.loads.some(l => !l.volume_load), mv: I.moved, dT: I.thermal}, vars = I.vars, has = n => vars.some(v => v.name === n), U3 = S.smp.U3;
  if (S.mode === 'umag' ? !U3 : S.mode.startsWith('v:') ? !has(S.mode.slice(2)) : !ok[S.mode]) S.mode = 'cond';
  const o = (v, t) => `<option value="${esc(v)}">${esc(t)}</option>`;
  $('#mode').innerHTML = `<optgroup label="해석 조건">${Object.entries(MODES).filter(q => ok[q[0]]).map(([k, t]) => o(k, t)).join('')}</optgroup><optgroup label="해석 결과">${U3 ? o('umag', '변위 크기') : ''}${vars.filter(v => v.role === '결과').map(v => o('v:'+v.name, v.ko || v.name)).join('')}</optgroup><optgroup label="저장된 변수 그대로">${vars.filter(v => v.role !== '결과').map(v => o('v:'+v.name, v.name)).join('')}</optgroup>`;
  $('#mode').value = S.mode;
  $('#apartl').hidden = V.groups < 2; $('#parts').innerHTML = I.parts.length > 1 && I.parts.length <= 8 ? I.parts.map((p, i) => `<label data-tip="${esc(p.card)}"><input type="checkbox" data-p="${p.id}"${S.hidden.has(p.id) ? '' : ' checked'}><i class="sw" style="background:${K.parts[i]}"></i>${p.id}</label>`).join('') : '';
}
// the field shown by the current colour mode: name, unit and values [frame*N + node]
function shown(s) {
  if (s.fieldKey !== S.mode) {
    s.fieldKey = S.mode;
    if (S.mode === 'umag') { s.umagv ??= magnitude(U.map(n => s.fields.get(n))); s.now = {title: '변위 크기', unit: s.info.vars.find(v => v.name === U[0]).unit, values: s.umagv}; }
    else { const v = s.info.vars.find(v => v.name === S.mode.slice(2)); s.now = {title: v.ko || v.name, unit: v.unit, values: s.fields.get(v.name)}; }
  }
  return s.now;
}
export function paint() { // colours and the shown surface
  const s = S.smp; if (!s) return; const {info: I, a} = s, X = a.X, N = X.length/3, res = isField(S.mode), dflt = res ? 'auto' : 'off', wantDef = s.U3 && (S.deform ?? dflt) !== 'off';
  const need = [...(S.mode === 'umag' ? U : res ? [S.mode.slice(2)] : []), ...(wantDef ? U : [])];
  if (need.some(n => !s.fields.has(n))) { busy(true); field(s, need).then(() => { if (S.smp === s) { busy(false); paint(); } }, e => { busy(false); $('#legend').innerHTML = `<div class="warn">결과를 읽지 못했습니다: ${esc(e.message)}</div>`; }); return; }
  const F = res ? shown(s) : null;
  if (s.timeKey !== S.mode) { if (!s.touched) S.t = res && s.T > 2 ? frameOfMax(F.values, N) : s.loadPeak; S.t = Math.min(S.t, s.T-1); s.timeKey = S.mode; timeLines(s, F); }
  // deformed shape
  let factor = 0, d = null; if (wantDef) { s.umagv ??= magnitude(U.map(n => s.fields.get(n))); s.umax ??= s.umagv.reduce((p, q) => q > p ? q : p, 0); }
  if (s.U3) factor = deformFactor(s.umax ?? I.attrs.max_disp ?? 0, dflt);
  if (factor && wantDef) { const u = U.map(n => s.fields.get(n)), t = Math.min(S.t, u[0].length/N-1)*N; d = new Float32Array(3*N); for (let k = 0; k < N; k++) for (let i = 0; i < 3; i++) d[3*k+i] = factor*u[i][t+k]; }
  V.def = d; s.deformed = !!d;
  // colours
  const rgb = {}, h = k => rgb[k] ??= hex(k); let color, leg = '', R = null, t0 = 0, on = i => S.mode === i;
  if (on('cond')) {
    const nh = a.hold, mv = a.mv, m = (I.moved?.amount || 0)*1e-3, isMoved = k => I.moved && Math.hypot(mv[3*k], mv[3*k+1], mv[3*k+2]) > m, kind = new Uint8Array(a.te.length);
    for (let t = 0; t < kind.length; t++) { let all = 7, any = 1, mo = 1; for (let k = 0; k < 6; k++) { const q = a.tri[6*t+k]; all &= nh[q]; if (!nh[q]) any = 0; if (!isMoved(q)) mo = 0; } kind[t] = !any ? 0 : mo ? 3 : all === 7 ? 1 : 2; }
    const ct = a.ct, cs = a.cs, col = t => t < 0 ? K.body : s.loadOf[t] >= 0 ? K.load[Math.min(3, s.loadOf[t])] : kind[t] === 3 ? K.s7 : kind[t] === 1 ? K.s1 : kind[t] === 2 ? K.partial : ct && ct[t] >= 0 ? (cs[t] ? K.s6 : K.s3) : K.body; color = t => h(col(t));
    I.loads.forEach((l, j) => { leg += key(K.load[Math.min(3, j)], loadName(l), loadSize(l)); }); if (I.moved) leg += key(K.s7, '이동하는 받침', si(I.moved.amount, 'm')); if (I.drop?.v) leg += key(K.s7, '낙하 방향 (frame 0)', I.drop.speed ? num(I.drop.speed)+' m/s' : ''); if (I.held) { const full = I.held.masks.find(q => q[0] === 'x·y·z'), some = I.held.masks.filter(q => q[0] !== 'x·y·z'); if (full) leg += key(K.s1, '고정 x·y·z', int(full[1])+' 절점'); if (some.length) leg += key(K.partial, '고정 '+some.map(q => q[0]).join(' / '), int(some.reduce((p, q) => p+q[1], 0))+' 절점'); } if (I.contact) leg += key(K.s3, '접촉면 slave')+key(K.s6, '접촉면 master');
    const dn = [], dc = []; for (let k = 0; k < nh.length; k++) if (nh[k]) { dn.push(k); dc.push(isMoved(k) ? K.s7 : nh[k] === 7 ? K.s1 : K.partial); } s.dots = [dn, dc];
  } else if (on('part')) { const id = Object.fromEntries(I.parts.map((p, i) => [p.id, i < 8 ? K.parts[i] : K.body])); color = (t, e) => h(id[a.part[e]] || K.body); I.parts.slice(0, 8).forEach((p, i) => { leg += key(K.parts[i], `${p.id}. ${p.card || '재료 미상'}`, p.body.filter(Boolean).slice(0, 2).join(', ')); }); if (I.parts.length > 8) leg += key(K.body, `그 밖의 파트 ${I.parts.length-8}개`); }
  else if (on('size')) { const [lo, , hi] = I.mesh.h, q = Math.log(hi/lo) || 1; color = (t, e) => ramp(Math.log(a.h[e]/lo)/q); leg = scale('요소의 평균 모서리 길이 (log)', rampCss(ramp), si(lo, 'm'), si(hi, 'm')); }
  else if (on('quality')) { color = (t, e) => ramp(a.q[e], 1); leg = scale('요소 품질 (꼭짓점 기준, 1 = 정사면체)', rampCss(t => ramp(t, 1)), '0', '1'); }
  else if (res) {
    const clip = $('#clip').checked; R = s.range[S.mode+clip] ??= range(F.values, clip); const pt = painter(R), v = F.values; t0 = Math.min(S.t, v.length/N-1)*N; color = (t, e, k) => pt(v[t0+k]);
    leg = legendOf(F.title+(d && factor !== 1 ? ` · 변형 ×${num(factor)}` : d ? ' · 변형 (실제 크기)' : ''), R, F.unit);
  } else {
    const v = on('tr') ? a.tr : on('mv') ? a.mv : null; let f;
    if (v) { f = k => Math.hypot(v[3*k], v[3*k+1], v[3*k+2]); let hi = 0; for (let k = 0; k < N; k++) hi = Math.max(hi, f(k)); color = (t, e, k) => f(k) ? ramp(f(k)/(hi || 1)) : h(K.body); leg = scale(on('tr') ? '최대 시점의 traction 크기' : '최대 시점의 지정 변위 크기', rampCss(ramp), '0', si(hi, on('tr') ? 'Pa' : 'm')); }
    else { const [lo, hi] = I.thermal.range, m = Math.max(Math.abs(lo), Math.abs(hi)) || 1; f = k => a.dT[k]/m; color = (t, e, k) => diverge(f(k)); leg = scale('온도 변화', rampCss(diverge, lo/m, Math.max(hi/m, lo/m+1e-6)), num(lo)+' K', num(hi)+' K'); }
  }
  for (const q of ['#slabl', '#psizel', '#bcl']) $(q).hidden = true; $('#arrowsl').hidden = $('#edgesl').hidden = false; $('#clipl').hidden = !res; $('#deforml').hidden = !s.U3; $('#arrows').checked = S.arrows ?? !res; $('#edges').checked = S.condEdges ?? true;
  if (S.mode !== 'cond' && I.loads.length && $('#arrows').checked) leg += '<div style="margin-top:5px"></div>'+I.loads.map((l, j) => key(K.load[Math.min(3, j)], loadName(l), loadSize(l))).join('');
  sceneColors(); V.edges = $('#edges').checked; V.build({color, cut: cutPlane(), hidden: S.hidden, apart: $('#apart').value/100});
  S.live = null; if (S.hidden.size || $('#cut').value !== '') { S.live = new Uint8Array(N); for (const f of V.shown.faces) for (const k of f) S.live[k] = 1; }
  V.showDots = on('cond'); if (V.showDots) { let q = s.dots[0].map((k, i) => i); if (S.live) q = q.filter(i => S.live[s.dots[0][i]]); V.dots(q.map(i => s.dots[0][i]), i => h(s.dots[1][q[i]])); }
  V.buf.mark.n = 0;
  if (res) { // where the largest (and, for signed values, the smallest) value of this frame is
    const v = F.values; let hi = -1, lo = -1; for (let k = 0; k < N; k++) { if (S.live && !S.live[k]) continue; const x = v[t0+k]; if (!isFinite(x)) continue; if (hi < 0 || x > v[t0+hi]) hi = k; if (lo < 0 || x < v[t0+lo]) lo = k; }
    if (hi >= 0 && v[t0+hi] !== v[t0+lo]) { const marks = R.div ? [hi, lo] : [hi]; V.dots(marks, hex(K.ink), 'mark'); leg += `<div style="margin-top:4px"></div>`+key(K.ink, `● 최댓값 (절점 ${int(hi)})`, si(v[t0+hi], F.unit))+(R.div ? key(K.ink, `● 최솟값 (절점 ${int(lo)})`, si(v[t0+lo], F.unit)) : ''); }
  }
  $('#legend').innerHTML = leg; arrows(); if (S.pick && !$('#tip').hidden) picked(...S.pick);
}
export function arrows() { // at the shown frame: length = load at this frame / its peak
  const s = S.smp; if (!s) return; if (!$('#arrows').checked) { V.arrows([]); return; } const {info: I} = s, D = V.D, L = .13*D, w = .0021*D, out = [], ring = [], ext = sub(V.hi, V.lo);
  const big = (d, f, col, from) => { const u = unit(d), r = .5*u.reduce((q, v, i) => q+Math.abs(v)*ext[i], 0), b = from || add(V.center, u, r+.02*D); if (Math.abs(f) > .02) out.push({from: f > 0 ? b : add(b, u, .2*D), to: f > 0 ? add(b, u, .2*D*f) : add(b, u, .2*D*(1+f)), col, w: 2.2*w}); };
  I.loads.forEach((l, j) => {
    const col = hex(K.load[Math.min(3, j)]), f = at(l);
    if (l.type === 'g' && l.dir) { const u = unit(l.dir), k = Math.abs(u[0]) < .7 ? 0 : 1, e = [0, 0, 0]; e[k] = .5*ext[k]+.07*D; return big(l.dir, f, col, add(add(V.center, e), u, -.1*D)); } // beside the model
    if (l.type === 'rot' && l.dir) { if (Math.abs(f) > .02) { const u = unit(l.dir), r = .5*u.reduce((q, v, i) => q+Math.abs(v)*ext[i], 0); ring.push({at: add(V.center, u, r+.04*D), axis: l.dir, r: .13*D, col, w: 1.8*w, half: .06*D}); } return; }
    if (l.type === 'body') { const p = s.a['ap'+j], v = s.a['av'+j]; for (let i = 0; i < p.length; i += 3) out.push({from: [p[i], p[i+1], p[i+2]], to: [0, 1, 2].map(k => p[i+k]+v[i+k]/l.amount*L*f), col, w}); return; }
    for (const q of s.arrow[j] || []) { if (S.live && !S.live[q.node]) continue; const o = V.offsetAt(q.node), p = add(q.p, o), v = q.v.map(x => x*f*L), n = norm(v); if (n < .012*L) continue; const push = q.side*f < 0; out.push(push ? {from: sub(p, v), to: p, col, w} : {from: p, to: add(p, v), col, w}); }
  });
  if (I.moved && s.move) { const f = at(I.moved); for (const q of s.move) { if (S.live && !S.live[q.node]) continue; const o = V.offsetAt(q.node), p = add(q.p, o), v = q.v.map(x => x*f*L); if (norm(v) > .012*L) out.push({from: p, to: add(p, v), col: hex(K.s7), w}); } }
  if (I.drop?.v && S.t === 0) { const {v: u, center: m, size: z} = I.drop, r = .5*u.reduce((q, x, i) => q+Math.abs(x)*z[i], 0); out.push({from: add(m, u, -r-.22*D), to: add(m, u, -r-.01*D), col: hex(K.s7), w: 2.2*w}); }
  const ink = hex(K.ink), dark = c => c.map((x, i) => Math.round(.62*x+.38*ink[i])); for (const q of [...out, ...ring]) q.col = dark(q.col); V.arrows(out, ring); // darker than the loaded face under them
}
// ---- time: loads over the frames, and the largest size of the shown result
function timeLines(s, F) {
  const {info: I, a, T} = s, N = a.X.length/3, over = l => Array.from({length: T}, (_, t) => at(l, t)), L = I.loads.map((l, j) => ({label: loadName(l), color: K.load[Math.min(3, j)], f: over(l)})); if (I.moved) L.push({label: '받침 이동', color: K.s7, f: over(I.moved)});
  if (F && T > 2) { const p = perFrame(F.values, N), size = p.hi.map((v, i) => Math.max(Math.abs(v), Math.abs(p.lo[i]))), m = Math.max(...size) || 1; L.push({label: `${F.title}의 최대 크기`, color: K.ink, f: size.map(v => v/m)}); }
  timeBar({T, dt: I.time?.dt, lines: L, note: '각자의 최댓값에 대한 비율', on: () => { if (isField(S.mode) || s.deformed) paint(); else { arrows(); if (S.pick && !$('#tip').hidden) picked(...S.pick); } }});
}
function tractionAt(k) { // at the shown frame: sum over the loads of (nodal traction at the peak) * (share at this frame)
  const {info: I, a} = S.smp, v = [0, 0, 0]; let any = false; I.loads.forEach((l, j) => { const q = a['tn'+j]; if (!q) return; any = true; const f = at(l); for (let i = 0; i < 3; i++) v[i] += q[3*k+i]*f; }); return any ? v : null;
}
export function picked(p, x, y) {
  S.pick = p ? [p, x, y] : null; const s = S.smp; if (!p || !s) return tip(null);
  const {info: I, a} = s, N = a.X.length/3, k = p.node, e = p.element, X = [0, 1, 2].map(i => a.X[3*k+i]), len = v => Math.hypot(v[3*k], v[3*k+1], v[3*k+2]), rows = [['절점', `${int(k)}  (${X.map(v => num(v, 4)).join(', ')}) m`], ['요소', `${int(e)}, 파트 ${a.part[e]}`], ['요소 크기 / 품질', `${si(a.h[e], 'm')} / ${num(a.q[e])}`]];
  // results at this node, read once per sample
  const want = [...(s.U3 ? U : []), ...(I.vars.some(v => v.name === 'von_mises_stress') ? ['von_mises_stress'] : []), ...(S.mode.startsWith('v:') ? [S.mode.slice(2)] : [])];
  if (want.every(n => s.fields.has(n))) {
    const val = n => { const v = s.fields.get(n); return v[Math.min(S.t, v.length/N-1)*N+k]; }, frame = s.T > 2 ? ` (frame ${S.t})` : '';
    if (s.U3) { const u = U.map(val); rows.push(['변위 크기', si(norm(u), 'm')+frame], ['변위 x, y, z', u.map(q => si(q, 'm')).join(', ')]); }
    if (s.fields.has('von_mises_stress')) rows.push(['von Mises 응력', si(val('von_mises_stress'), 'Pa')]);
    if (S.mode.startsWith('v:') && S.mode.slice(2) !== 'von_mises_stress') { const v = I.vars.find(q => q.name === S.mode.slice(2)); rows.push([v.ko || v.name, si(val(v.name), v.unit, 5)]); }
  } else field(s, want).then(() => { if (S.smp === s && S.pick?.[0] === p) picked(p, x, y); }, () => {});
  if (a.hold[k]) rows.push(['고정', ['', 'x', 'y', 'x·y', 'z', 'x·z', 'y·z', 'x·y·z'][a.hold[k]]]); if (I.moved && len(a.mv)) rows.push(['지정 변위(최대)', si(len(a.mv), 'm')]); const m = len(a.tr), v = m ? tractionAt(k) : null, z = q => si(Math.abs(q) < 1e-5*m ? 0 : q, 'Pa'); if (v) rows.push(...v.map((q, i) => ['traction '+'xyz'[i], z(q)]), ['traction 크기', z(norm(v))+(s.T > 2 ? ` (frame ${S.t})` : '')]);
  if (m && (!v || s.T > 2)) rows.push(['traction 최대', si(m, 'Pa')]); if (!m) rows.push(['traction', '없음']); if (a.dT) rows.push(['온도 변화', num(a.dT[k])+' K']);
  tip(rows, x, y);
}
// ---- right panel
function histRows(h, T) { // parameters of a time history: steps, and seconds
  if (!h) return []; const st = v => T ? `${num(v)} step (${si(v*T.dt, 's')})` : `${num(v)} step`, hz = r => T?.fd ? `, ${si(r*T.fd, 'Hz')}` : '', o = [['이력', two(HIST[h.kind], h.kind)]], P = {start: ['시작', st], rise: ['올리는 시간', st], first: ['첫 단계의 비율', pct], down: ['내리기 시작', st], fall: ['내리는 시간', st], left: ['남기는 비율', pct], second: ['두 번째 시작', st], width: ['pulse 폭', st], again: ['두 번째 크기', pct], mean: ['평균 하중의 비율', pct], ratio: ['하중 주파수', v => `주 진동수의 ${num(v)}배${hz(v)}`], from_: ['sweep 처음', v => `${num(v)}배${h.ratio ? hz(v*h.ratio) : ''}`], to: ['sweep 끝', v => `${num(v)}배${h.ratio ? hz(v*h.ratio) : ''}`], growth: ['증가율', num], decay: ['감소율', num], waves: ['성분', v => `${v.length}개: `+v.map(q => `${num(q[0])}배 × ${num(q[1])}`).join(', ')], times: ['정한 시점', v => `${v.length}개`], seat: ['유지하는 하중', pct]};
  for (const [k, [t, f]] of Object.entries(P)) if (h[k] != null) o.push([t, f(h[k])]); return o;
}
export const fileList = (files, i) => files.map(q => `<div class="path"><code><span class="en">${esc(q[0])}</span><br>${esc(q[1])}${q[0] === '데이터셋' ? ` , data/${i}` : ''}</code><button data-copy="${esc(q[1])}">경로 복사</button></div>`).join('');
export const attrTable = a => `<div class="scroll"><table>${Object.entries(a).map(([k, v]) => `<tr><th>${esc(k)}</th><td>${esc(typeof v === 'number' ? +v.toPrecision(6) : v)}</td></tr>`).join('')}</table></div>`;
// smallest and largest value of every result, over all frames
function results(s) {
  const fill = o => { const el = $('#results'); if (!el || S.smp !== s) return; const rows = o.vars.filter(v => v.role === '결과'); el.innerHTML = rows.length ? `<div class="scroll"><table class="res"><tr><th>변수 (누르면 3D에 표시)</th><th>최소</th><th>최대</th></tr>${rows.map(v => `<tr><td><button class="link" data-mode="v:${esc(v.name)}" data-tip="${esc(v.name)}">${esc(v.ko || v.name)}</button></td><td>${si(v.min, v.unit)}</td><td>${si(v.max, v.unit)}</td></tr>`).join('')}</table></div><div class="en">모든 frame, 모든 절점에서의 값입니다.</div>` : '<div>결과 변수가 없습니다.</div>'; };
  if (s.table) fill(s.table); else json('/api/vars', s.q).then(o => { s.table = o; fill(o); }, e => { if ($('#results')) $('#results').textContent = '결과를 읽지 못했습니다: '+e.message; });
}
export function panel() {
  const s = S.smp, {info: I, a} = s, M = I.mesh, T = I.time, r = S.rows[S.sel], col = k => r?.[S.col[k]], at_ = k => S.col[k], own = S.rows.map((q, i) => i).filter(i => S.rows[i][at_('shape')] === I.shape), swatch = k => `<i class="sw" style="background:${k}"></i>`; let h = `<h2>${two(I.kind_ko, I.kind)}</h2><div class="sub">${esc(I.shape)}</div>`;
  h += I.warn.map(w => `<div class="warn">${esc(w)}</div>`).join(''); if (own.length > 1) h += `<div class="cases" aria-label="같은 형상의 표본">${own.map(i => { const q = S.rows[i]; return `<button data-i="${i}" class="${i === S.sel ? 'on' : ''}">${esc(q[at_('case_ko')] || q[at_('load')] || '-')}${q[at_('history')] ? ' · '+esc(histKo(q[at_('history')])) : ''}</button>`; }).join('')}</div>`;
  const it = I.item, sol = I.solver;
  h += sec('해석', dl([...sol.settings.map(q => [esc(q[0]), esc(q[1])]), ['분할', SPLIT[col('split')] || esc(col('split'))], ['강도비', I.attrs.strength_ratio != null && `${num(I.attrs.strength_ratio)} <span class="en">(최대 응력 / 재료 강도)</span>`], ['최대 변위', I.attrs.max_disp != null && `${si(I.attrs.max_disp, 'm')} <span class="en">(크기의 ${pct(I.attrs.max_disp/M.D)})</span>`]])+(sol.runs.length ? `<div class="scroll"><table><tr><th>계산</th><th>increment</th><th>iteration</th><th>계산 시간</th></tr>${sol.runs.map((q, i) => `<tr><td>${i+1}${q.ok ? '' : ' (미완료)'}</td><td>${int(q.increments)}</td><td>${int(q.iterations)}</td><td>${num(q.seconds)} s</td></tr>`).join('')}</table></div>` : ''));
  h += sec('결과', '<div id="results" class="en">읽는 중</div>');
  if (T) h += sec('시간 진행', dl([['저장 간격 Δt', si(T.dt, 's')], ['frame', `${int(T.frames)}개 (0 포함)`], ['전체 시간', si(T.total, 's')], ['해석 간격', T.substeps && (T.substeps > 1 ? `${si(T.dt/T.substeps, 's')} (Δt를 ${T.substeps}개로 나눔)` : 'Δt와 같음')], ['1차 진동수 f₁', T.f1 && si(T.f1, 'Hz')], ['하중이 주로 일으키는 진동수', T.fd && si(T.fd, 'Hz')], ['Δt·f₁', T.dt_f1 != null && `${num(T.dt_f1)}${T.dt_f1 ? ` <span class="en">(1차 주기당 ${num(1/T.dt_f1)} frame)</span>` : ''}`], ['감쇠비 ζ', T.zeta != null && num(T.zeta)], ['Rayleigh α', T.alpha != null && (Array.isArray(T.alpha) ? T.alpha.slice(0, 2).map(v => num(v)).join(' – ') : num(T.alpha))+' 1/s'], ['Rayleigh β', T.beta != null && (Array.isArray(T.beta) ? T.beta.slice(0, 2).map(v => si(v, 's')).join(' – ') : si(T.beta, 's'))]]));
  h += sec('Mesh', dl([['절점', `${int(M.nodes)} <span class="en">(꼭짓점 ${int(M.corners)})</span>`], ['요소', `${int(M.cells)}`], ['표면 삼각형', int(M.faces)], ['edge', M.edges && int(M.edges)], ['크기 x × y × z', (u => M.size.map(v => num(v/u[0])).join(' × ')+' '+u[1])(STEP.m.find(q => Math.max(...M.size) >= q[0]) || STEP.m[2])], ['부피', si(M.volume, 'm³')], ['요소 크기', `${si(M.h[0], 'm')} – ${si(M.h[2], 'm')} <span class="en">(중앙값 ${si(M.h[1], 'm')})</span>`], ['최소 품질', `${num(M.min_quality ?? M.q[0])} <span class="en">${M.min_quality != null ? '(mesh 생성 기록)' : '(꼭짓점 기준)'}</span>`], ['목표 절점 수', M.node_target && int(M.node_target)], ['펴서 고친 요소', M.straightened ? int(M.straightened)+'개' : null], ['부피 오차', M.volume_error > 1e-6 ? pct(M.volume_error) : null], ['단면 두께 t', M.t && si(M.t, 'm')], ['요소 출처', esc(M.how)]])+histo(a.h, {log: 1, lo: M.h[0], hi: M.h[2], label: '요소 크기 (log)', f: v => si(v, 'm')})+histo(a.q, {lo: 0, hi: 1, label: '요소 품질 (꼭짓점 기준)', f: v => num(v, 2)}));
  h += sec(`재료 (파트 ${I.parts.length}개)`, I.parts.map((p, i) => `<div class="item"><b>${I.parts.length > 1 ? swatch(i < 8 ? K.parts[i] : K.body)+p.id+'. ' : ''}<span>${two(p.card_ko, p.card) || '재료 이름 없음'}</span></b>${dl([['위치', esc([...new Set(p.body.filter(Boolean))].join(', '))], ['E, ν', p.youngs_modulus && `${si(p.youngs_modulus, 'Pa')}, ${num(p.poisson_ratio)}`], ['밀도', p.density && `${num(p.density)} kg/m³`], ['강도', p.strength && si(p.strength, 'Pa')], ['열팽창 계수', p.thermal_expansion && `${num(p.thermal_expansion)} 1/K`], ['항복 응력', p.yield_strength && si(p.yield_strength, 'Pa')], ['경화 계수', p.hardening_modulus && si(p.hardening_modulus, 'Pa')], ['neo-Hooke c10, d1', p.hyperelastic_c10 && `${si(p.hyperelastic_c10, 'Pa')}, ${num(p.hyperelastic_d1)} 1/Pa`], ['Rayleigh α, β', I.parts.length > 1 && p.rayleigh_beta && `${num(p.rayleigh_alpha)} 1/s, ${si(p.rayleigh_beta, 's')}`], ['요소, 질량', `${int(p.cells)}개${p.mass ? ', '+si(p.mass, 'kg') : ''}`]])}</div>`).join(''));
  if (I.held) h += sec('지지 조건', dl([['지지', two(I.held.ko, I.held.name)], ...I.held.masks.map(q => [`${swatch(q[0] === 'x·y·z' ? K.s1 : K.partial)} 고정 ${q[0]}`, int(q[1])+' 절점']), ['고정 면적', I.held.area > 0 ? si(I.held.area, 'm²') : null]])); else h += sec('지지 조건', '<div>고정한 절점이 없습니다.</div>');
  const m = I.moved, d = m?.detail; if (m) h += `<div class="item"><b>${swatch(K.s7)}<span>받침 이동: ${two(movedKo(m.what), m.what)}</span></b>${dl([['최대 변위', `${si(m.amount, 'm')} <span class="en">(크기의 ${pct(m.rel)})</span>`], ['방향', m.dir ? dirText(m.dir) : '절점마다 다름'], ['회전 포함', d && (d.rock || d.turn || d.twist) ? '예' : null], ['이동하는 절점', int(m.nodes)], ...histRows(m.hist, T)])}</div>`;
  h += sec(`하중 (${I.loads.length}개)`, I.loads.map((l, j) => `<div class="item"><b>${swatch(K.load[Math.min(3, j)])}<span>${two(l.ko, l.name) || TYPE[l.type]}</span></b>${dl([['형식', TYPE[l.type] || esc(l.type)], ['크기', l.type === 'sum' ? null : l.type === 'rot' ? `${num(l.amount*30/Math.PI)} rpm (${num(l.amount)} rad/s)` : `${si(l.amount, AMOUNT[l.type] || '')}${l.type === 'g' ? ` (${num(l.amount/9.80665)} g)` : ''}`], ['방향', l.dir && ({rot: '축 '}[l.type] || '')+dirText(l.dir)], ['합력', l.force && `${si(norm(l.force), 'N')}${norm(l.force) > 0 && norm(l.force) > 1e-6*(l.traction || 0)*(l.area || 0) ? ', '+dirText(unit(l.force)) : ''}`], ['모멘트 합', l.moment && norm(l.moment) > 1e-4*norm(l.force || [0, 0, 0])*M.D && `${si(norm(l.moment), 'N·m')}, 축 ${dirText(unit(l.moment))}`], ['하중 면적', l.area && si(l.area, 'm²')], ['최대 traction', l.traction && si(l.traction, 'Pa')], ['조합 비율', l.weight != null && I.loads.length > 1 && num(l.weight)], ...histRows(l.hist, T)])}</div>`).join('') || (I.drop ? '' : '<div>표면 하중이 없습니다.</div>'));
  if (I.drop) { const q = I.drop; h += sec('낙하', dl([['떨어지는 물체', two(q.body_name, '') || (q.body != null ? `body ${q.body+1}` : '')], ['충돌 속도', q.speed && `${num(q.speed)} m/s <span class="en">(높이 ${si(q.speed**2/19.6133, 'm')}에 해당)</span>`], ['방향', Array.isArray(q.v) && dirText(unit(q.v))], ['회전 속도', q.spin && `${num(norm(q.spin))} rad/s, 축 ${dirText(unit(q.spin))}`], ['바닥판', q.floor && `${esc(q.floor)}, 마찰 계수 ${num(q.mu)}`], ['낙하 자세', q.down && `원래 형상의 ${dirText(q.down)} 방향이 아래`]])); }
  if (I.contact) h += sec(`접촉 (${I.contact.pairs.length}쌍)`, dl([['마찰 계수 μ', Array.isArray(I.contact.mu) ? I.contact.mu.slice(0, 2).map(v => num(v)).join(' – ') : num(I.contact.mu)]])+`<div class="scroll"><table><tr><th>slave / master</th><th>면적</th><th>삼각형</th><th>접촉 강성 K</th></tr>${I.contact.pairs.map(q => `<tr><td>${esc(q.slave || '-')} / ${esc(q.master || '-')}</td><td>${q.area ? si(q.area, 'm²') : '–'}</td><td>${q.faces.map(int).join(' / ')}</td><td>${q.stiffness ? num(q.stiffness/1e9)+' GPa/m' : '–'}</td></tr>`).join('')}</table></div>`);
  if (I.thermal) h += sec('온도', dl([['온도 변화', I.thermal.range[0] === I.thermal.range[1] ? num(I.thermal.range[0])+' K' : `${num(I.thermal.range[0])} – ${num(I.thermal.range[1])} K`], ['종류', typeof I.thermal.text === 'string' && esc(I.thermal.text)]]));
  h += sec('파일', fileList(I.files, I.i)+`<details><summary>저장된 metadata</summary>${attrTable(I.attrs)}</details>`);
  const keep = S.shape === I.shape ? $('#right').scrollTop : 0, inner = S.shape === I.shape ? $('.cases')?.scrollTop : null; S.shape = I.shape; $('#right').innerHTML = h; results(s); $('#right').scrollTop = keep; const cs = $('.cases'), b = $('.cases .on'); if (cs && b) { cs.scrollTop = inner ?? 0; if (b.offsetTop-cs.offsetTop < cs.scrollTop || b.offsetTop-cs.offsetTop+b.offsetHeight > cs.scrollTop+cs.clientHeight) cs.scrollTop = b.offsetTop-cs.offsetTop-40; }
}
export function restyle() { if (!S.smp) return; controls(); panel(); S.smp.timeKey = null; S.smp.range = {}; paint(); }
