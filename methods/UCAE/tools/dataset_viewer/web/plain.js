// 3D page of a sample whose rows hold no analysis conditions: any variable on its mesh, grid or point cloud.
import {$, S, K, esc, num, si, int, hex, ramp, rampCss, key, scale, json, dl, sec} from './util.js';
import {V, sceneColors, field, magnitude, frameOfMax, perFrame, range, painter, legendOf, cutPlane, deformFactor, timeBar, tip, busy} from './scene.js';
import {fileList, attrTable} from './cond.js';

const bare = n => n.replace(/\([^()]*\)$/, '');
const ROLES = ['결과', '조건', '파트', '좌표'];
// groups of variables that are the components of one vector
export function vectors(vars) {
  const by = new Map(vars.map(v => [bare(v.name).toLowerCase(), v])), out = [], used = new Set();
  const take = (base, keys) => { const q = keys.map(k => by.get(k.toLowerCase())).filter(Boolean); if (q.length < 2 || q.some(v => used.has(v.name) || v.unit !== q[0].unit || v.role !== q[0].role)) return; q.forEach(v => used.add(v.name)); out.push({base, names: q.map(v => v.name), unit: q[0].unit, role: q[0].role}); };
  for (const v of vars) {
    const b = bare(v.name); let m;
    if ((m = b.match(/^(.+)_x$/i)) && !/_[xyz]$/i.test(m[1])) take(m[1], ['x', 'y', 'z'].map(c => m[1]+'_'+c));
    else if ((m = b.match(/^(.*[^_])x$/i)) && m[1].toLowerCase() !== 'n') take(m[1], ['x', 'y', 'z'].map(c => m[1]+c));
    else if (b === 'u') take('속도', ['u', 'v', 'w']);
  }
  return out;
}
const vecLabel = q => `|${q.base}| 크기`;
// what the colour mode shows: the names to read, and how to make one value per frame and node from them
function chosen(s) {
  if (S.pmode === 'solid') return null;
  if (S.pmode.startsWith('m:')) { const q = s.vecs.find(v => v.base === S.pmode.slice(2)); return {names: q.names, title: vecLabel(q), unit: q.unit, role: q.role, mag: q.base}; }
  const v = s.info.vars.find(v => v.name === S.pmode.slice(2)); return {names: [v.name], title: v.ko || v.name, unit: v.unit, role: v.role};
}
function valuesOf(s, c) { if (!c.mag) return s.fields.get(c.names[0]); let m = s.mags.get(c.mag); if (!m) s.mags.set(c.mag, m = magnitude(c.names.map(n => s.fields.get(n)))); return m; }
const has = (s, mode) => mode === 'solid' || (mode?.startsWith('m:') ? s.vecs.some(v => v.base === mode.slice(2)) : s.info.vars.some(v => 'v:'+v.name === mode));
function first(s) { // the first result; a vector as its size (normals: a component)
  const v = s.info.vars.find(v => v.role === '결과') || s.info.vars.find(v => v.role !== '좌표'); if (!v) return 'solid';
  const q = s.vecs.find(q => q.names.includes(v.name)); return q ? 'm:'+q.base : 'v:'+v.name;
}
export function show(s, old) {
  const {info: I, a} = s, same = old && old.info.view === 'plain' && old.q.ds === s.q.ds; V.setMesh(a);
  s.vecs = vectors(I.vars); s.mags = new Map(); s.range = {}; s.T = I.mesh.frames || 1; S.t = s.T-1; s.timeKey = null;
  s.disp = s.vecs.find(q => /^(u|displacement|disp)$/i.test(q.base) && q.unit === 'm')?.names || null;
  if (!has(s, S.pmode)) S.pmode = first(s);
  const flat = I.mesh.size[2] < 1e-3*I.mesh.D;
  if (I.draw === 'grid3') { if (!S.autoCut && $('#cut').value === '') { S.autoCut = true; $('#cut').value = '2'; $('#cutat').value = 500; $('#slab').checked = true; } }
  else if (S.autoCut) resetCut();
  if (!same) V.look(I.draw === 'grid2' || flat ? 'z' : 'iso');
  controls(); panel(); paint();
}
export function resetCut() { S.autoCut = false; $('#cut').value = ''; $('#slab').checked = false; }
export function controls() {
  const s = S.smp, I = s.info, o = (v, t) => `<option value="${esc(v)}">${esc(t)}</option>`;
  $('#mode').innerHTML = ROLES.map(r => { const vec = s.vecs.filter(q => q.role === r && r !== '좌표'), vars = I.vars.filter(v => v.role === r); return vars.length ? `<optgroup label="${r}">${vec.map(q => o('m:'+q.base, vecLabel(q))).join('')}${vars.map(v => o('v:'+v.name, v.ko || v.name)).join('')}</optgroup>` : ''; }).join('')+o('solid', '단색');
  $('#mode').value = S.pmode; $('#apartl').hidden = true; $('#parts').innerHTML = '';
}
const PART = 12;
export function paint() {
  const s = S.smp; if (!s) return; const {info: I, a} = s, X = a.X, N = X.length/3, c = chosen(s), wantDef = s.disp && (S.deform ?? 'auto') !== 'off';
  const need = [...(c ? c.names : []), ...(wantDef ? s.disp : [])];
  if (need.some(n => !s.fields.has(n))) { busy(true); field(s, need).then(() => { if (S.smp === s) { busy(false); paint(); } }, e => { busy(false); $('#legend').innerHTML = `<div class="warn">값을 읽지 못했습니다: ${esc(e.message)}</div>`; }); return; }
  const values = c && valuesOf(s, c);
  if (s.timeKey !== S.pmode) { if (!s.touched) S.t = values && s.T > 2 ? frameOfMax(values, N) : s.T-1; S.t = Math.min(S.t, s.T-1); s.timeKey = S.pmode; timeLines(s, c, values); }
  // deformed shape
  let factor = 0, d = null;
  if (s.disp) { if (wantDef) { s.umagv ??= magnitude(s.disp.map(n => s.fields.get(n))); s.umax ??= s.umagv.reduce((p, q) => q > p ? q : p, 0); } factor = deformFactor(s.umax ?? 0, 'auto'); }
  if (factor && wantDef) { const u = s.disp.map(n => s.fields.get(n)), t = Math.min(S.t, u[0].length/N-1)*N; d = new Float32Array(3*N); for (let k = 0; k < N; k++) for (let i = 0; i < u.length; i++) d[3*k+i] = factor*u[i][t+k]; }
  V.def = d;
  // colours
  sceneColors(); const faces = !!a.faces, rgb = new Uint8Array(3*N); let leg = '', R = null, t0 = 0;
  if (!c) { const col = hex(faces ? K.body : K.s1); for (let k = 0; k < N; k++) rgb.set(col, 3*k); }
  else {
    t0 = Math.min(S.t, values.length/N-1)*N;
    let cats = null; if (c.role === '파트' && !c.mag) { s.cats ??= {}; cats = s.cats[S.pmode] ??= (() => { const q = new Set(); for (let i = 0; i < N && q.size <= PART; i++) q.add(values[i]); return q.size <= PART ? [...q].sort((x, y) => x-y) : false; })(); }
    if (cats) { const col = new Map(cats.map((v, i) => [v, hex(i < 8 ? K.parts[i] : K.body)])), none = hex(K.body); for (let k = 0; k < N; k++) rgb.set(col.get(values[t0+k]) || none, 3*k); leg = `<div>${esc(c.title)}</div>`+cats.map((v, i) => key(i < 8 ? K.parts[i] : K.body, num(v))).join(''); }
    else { const clip = $('#clip').checked; R = s.range[S.pmode+clip] ??= range(values, clip); const pt = painter(R); for (let k = 0; k < N; k++) rgb.set(pt(values[t0+k]), 3*k); leg = legendOf(c.title+(d && factor !== 1 ? ` · 변형 ×${num(factor)}` : d ? ' · 변형 (실제 크기)' : ''), R, c.unit); }
  }
  // what is shown
  const cut = cutPlane(), slab = cut && $('#slab').checked, h = a.h; $('#slabl').hidden = !cut;
  const keep = !cut ? null : slab ? k => Math.abs(X[3*k+cut.axis]-cut.at) <= .6*h[k] : k => (X[3*k+cut.axis]-cut.at)*cut.side <= 0; $('#cutside').hidden = !cut || slab;
  $('#arrowsl').hidden = true; $('#psizel').hidden = faces; $('#clipl').hidden = !c; $('#deforml').hidden = !s.disp; $('#bcl').hidden = !I.bc.length;
  $('#edgesl').hidden = !a.edges; $('#edges').checked = a.edges ? S.plainEdges ?? (I.draw === 'mesh' && I.mesh.edges <= 60000) : false; V.edges = $('#edges').checked;
  V.buildPlain({rgb, keep, mode: faces ? 'faces' : 'points', edges: V.edges, size: faces ? 0 : I.mesh.h*1.25*4**((+$('#psize').value-50)/50)});
  const on = V.on, live = on ? k => on[k] : () => true;
  V.showDots = I.bc.length > 0 && $('#bcs').checked;
  if (V.showDots) { const nodes = [], col = []; I.bc.forEach((b, j) => { const q = a['bc'+j], k = hex(K.load[j%4]); for (const n of q) if (live(n)) { nodes.push(n); col.push(k); } leg += key(K.load[j%4], b.name, int(b.nodes)+' 절점'); }); V.dots(nodes, i => col[i]); }
  V.buf.mark.n = 0;
  if (R) { let hi = -1, lo = -1; for (let k = 0; k < N; k++) { if (!live(k)) continue; const x = values[t0+k]; if (!isFinite(x)) continue; if (hi < 0 || x > values[t0+hi]) hi = k; if (lo < 0 || x < values[t0+lo]) lo = k; }
    if (hi >= 0 && values[t0+hi] !== values[t0+lo]) { V.dots(R.div ? [hi, lo] : [hi], hex(K.ink), 'mark'); leg += `<div style="margin-top:4px"></div>`+key(K.ink, `● 최댓값 (절점 ${int(hi)})`, si(values[t0+hi], c.unit))+(R.div ? key(K.ink, `● 최솟값 (절점 ${int(lo)})`, si(values[t0+lo], c.unit)) : ''); }
  }
  $('#legend').innerHTML = leg; V.draw(); if (S.pick && !$('#tip').hidden) picked(...S.pick);
}
function timeLines(s, c, values) {
  let lines = [];
  if (values && s.T > 2) { const p = perFrame(values, s.a.X.length/3); lines = [{label: '최댓값', color: K.s8, f: p.hi}, {label: '평균', color: K.ink2, f: p.mean}, {label: '최솟값', color: K.s1, f: p.lo}]; }
  timeBar({T: s.T, lines, note: c ? `${c.title}${c.unit ? ' ('+c.unit+')' : ''}` : '', on: () => paint()});
}
const SHOWN = 16;
export function picked(p, x, y) {
  S.pick = p ? [p, x, y] : null; const s = S.smp; if (!p || !s) return tip(null);
  const {info: I, a} = s, k = p.node, vars = [...I.vars].sort((u, v) => ROLES.indexOf(u.role)-ROLES.indexOf(v.role)), t = Math.min(S.t, s.T-1), head = [['절점', int(k)], ['좌표', [0, 1, 2].map(i => num(a.X[3*k+i], 4)).join(', ')]], c = chosen(s);
  const draw = data => { const rows = [...head]; if (c?.mag) rows.push([c.title, si(valuesOf(s, c)[t*a.X.length/3+k], c.unit, 5)]); if (data) { rows.push(...vars.filter(v => v.role !== '좌표').slice(0, SHOWN).map(v => [v.ko || v.name, si(data[v.name], v.unit, 5)])); const more = vars.filter(v => v.role !== '좌표').length-SHOWN; if (more > 0) rows.push(['…', `${more}개 더 (변수 표에서 확인)`]); if (s.T > 1) rows.push(['frame', String(t)]); } tip(rows, x, y); };
  s.rowAt ??= new Map(); const id = t+':'+k, got = s.rowAt.get(id);
  if (got) return draw(got);
  draw(null); json('/api/rows', {...s.q, t, node: k, names: I.vars.map(v => v.name).join(',')}).then(o => { const j = o.nodes.indexOf(k); if (j < 0) return; s.rowAt.set(id, Object.fromEntries(o.cols.map((n, i) => [n, o.data[j][i]]))); if (S.smp === s && S.pick?.[0] === p) picked(p, x, y); }, () => {});
}
const show_ = v => typeof v === 'number' ? num(v, 6) : typeof v === 'object' && v ? JSON.stringify(v) : String(v ?? '');
export function panel() {
  const s = S.smp, {info: I} = s, M = I.mesh; let h = `<h2>${esc(I.title)}</h2><div class="sub">${esc(I.shape)} · data/${I.i}</div>`;
  h += sec('값', `<div class="scroll"><table class="res"><tr><th>변수 (누르면 3D에 표시)</th><th>최소</th><th>최대</th></tr>${ROLES.map(r => { const q = I.results.filter(v => v.role === r); return q.length ? `<tr><th colspan="3" class="role">${r}</th></tr>`+q.map(v => `<tr><td><button class="link" data-mode="v:${esc(v.name)}" data-tip="${esc(v.name+(v.unit ? ', 단위 '+v.unit : ''))}">${esc(v.ko || v.name)}</button></td><td>${si(v.min, v.unit)}</td><td>${si(v.max, v.unit)}</td></tr>`).join('') : ''; }).join('')}</table></div>${I.results.some(v => v.nan) ? `<div class="warn">값이 없는 칸(NaN)이 있습니다: ${I.results.filter(v => v.nan).map(v => esc(v.name)+' '+int(v.nan)+'개').join(', ')}</div>` : ''}<div class="en">모든 frame, 모든 절점에서의 값입니다.</div>`);
  h += sec('Mesh', dl([['절점', int(M.nodes)], ['edge', int(M.edges)], ['frame', int(M.frames)], ['크기 x × y × z', M.size.map(v => num(v)).join(' × ')], ['절점 간격', `${num(M.h)} <span class="en">(edge 길이의 중앙값)</span>`], ['표시 방법', esc(M.how)], ['data_type', esc(M.data_type)], ['격자', M.grid_shape && M.grid_shape.join(' × ')], ['edge 설명', esc(M.edges_note)]]));
  h += sec('경계 조건', I.bc.length ? `<div class="scroll"><table><tr><th>이름</th><th>절점</th><th>값 (최소 – 최대)</th></tr>${I.bc.map(b => `<tr><td>${esc(b.name)}</td><td>${int(b.nodes)}</td><td>${b.min == null ? '–' : num(b.min)+' – '+num(b.max)}</td></tr>`).join('')}</table></div>` : '');
  h += sec('상수', I.constants.length ? dl(I.constants.map(q => [esc(q.name), esc([show_(q.value), q.unit && q.unit !== '-' ? q.unit : ''].join(' '))+(Object.keys(q).filter(k => !['name', 'value', 'unit'].includes(k)).length ? ` <span class="en">${esc(Object.entries(q).filter(([k]) => !['name', 'value', 'unit'].includes(k)).map(([k, v]) => k+': '+show_(v)).join(', '))}</span>` : '')])) : '');
  h += sec('물리 정보', Object.keys(I.physics).length ? dl(Object.entries(I.physics).map(([k, v]) => [esc(k), esc(show_(v))])) : '');
  h += sec('파일', fileList(I.files, I.i)+(Object.keys(I.attrs).length ? `<details open><summary>저장된 metadata</summary>${attrTable(I.attrs)}</details>` : '')+(I.source ? `<div class="en">출처: ${esc(I.source)}</div>` : ''));
  S.shape = null; $('#right').innerHTML = h; $('#right').scrollTop = 0;
}
export function restyle() { if (!S.smp) return; controls(); panel(); S.smp.timeKey = null; S.smp.range = {}; paint(); }
