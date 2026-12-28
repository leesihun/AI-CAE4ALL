// The dataset viewer: choice of dataset and sample, the list with its filters, the tabs, and the controls of the 3D page.
import {$, S, K, esc, int, palette, get, json, binary} from './util.js';
import {V, sceneColors, stop, busy, tip} from './scene.js';
import * as cond from './cond.js';
import * as plain from './plain.js';
import {showTable, showTree, resetTables} from './tables.js';
import {summary} from './summary.js';

const page = () => S.smp?.info.view === 'plain' ? plain : cond;
const c = (r, k) => r[S.col[k]];
let sets = [];
async function start() {
  palette(); try { sets = await json('/api/datasets'); } catch (e) { $('#note').textContent = '서버에 연결하지 못했습니다: '+e.message; return; }
  if (!sets.length) { $('#note').textContent = '데이터셋 파일이 없습니다.'; return; }
  const h = new URLSearchParams(location.hash.slice(1)), want = h.get('ds') || $('#ds').value, d = sets.find(q => q.id === want) || sets[0], groups = {};
  for (const q of sets) (groups[q.state !== '완료' ? '작업 폴더의 결과' : q.kind === 'plain' ? '일반 데이터셋' : '구조 해석 (조건 있음)'] ??= []).push(q);
  $('#ds').innerHTML = Object.entries(groups).map(([g, l]) => `<optgroup label="${g}">${l.map(q => `<option value="${esc(q.id)}">${esc(q.state !== '완료' ? `${q.title} (${q.id.split(':')[0]}, ${q.state})` : q.title === q.group ? q.title : `${q.title} (${q.group})`)}</option>`).join('')}</optgroup>`).join(''); $('#ds').value = d.id;
  const t = h.get('tab'); if (['one', 'table', 'tree', 'sum'].includes(t)) S.tab = t; tab(S.tab);
  await openSet(d, h.get('ds') === d.id ? [h.get('file'), +h.get('i')] : null);
}
async function openSet(d, want) {
  const tk = ++S.token; S.ds = d; S.rows = []; S.view = []; S.sel = -1; S.cur = null; S.hidden = new Set(); clearSample(); resetTables(); S.smp = null; list();
  $('#note').textContent = '목록을 읽는 중입니다. 처음 여는 데이터셋은 1분쯤 걸릴 수 있습니다.';
  // while the files are being read the server answers 202 with its progress
  let r; try { r = await (await get('/api/index', {ds: d.id}, undefined, p => { if (tk === S.token && p.total) $('#note').textContent = `목록을 읽는 중입니다. ${int(p.done)} / ${int(p.total)}`; })).json(); } catch (e) { if (tk === S.token) $('#note').textContent = '목록을 읽지 못했습니다: '+e.message; return; }
  if (tk !== S.token) return;
  S.files = r.files; S.col = Object.fromEntries(r.cols.map((q, i) => [q, i])); S.rows = r.rows; $('#note').textContent = d.note; filters(); apply(); if (S.tab === 'sum') summary();
  if (!S.view.length) { $('#right').innerHTML = '<p class="sub">아직 저장된 결과가 없습니다. 해석이 끝나면 새로 고침을 누르세요.</p>'; return; }
  const k = want && want[0] ? S.rows.findIndex(q => S.files[q[0]] === want[0] && q[1] === want[1]) : -1; select(k < 0 ? S.view[0] : k, true);
}
// ---- filters and list
const FILT = [['#f-kind', '종류', r => c(r, 'kind'), r => c(r, 'kind_ko') || c(r, 'kind')], ['#f-split', '분할', r => c(r, 'split'), r => ({train: '학습용', val: '검증용 (학습 중)', infer: '검증용 (_infer 파일)', '-': '아직 나누지 않음'})[c(r, 'split')] || c(r, 'split')], ['#f-mat', '재료', r => c(r, 'materials'), null], ['#f-moved', '받침 이동', r => c(r, 'moved'), null], ['#f-hist', '시간 이력', r => c(r, 'history') === 'none' ? '' : c(r, 'history') || '', null]];
function filters() {
  for (const [q, name, key, lab] of FILT) {
    const n = new Map(), t = new Map(); for (const r of S.rows) for (const k of [key(r)].flat()) { n.set(k, (n.get(k) || 0)+1); if (lab) t.set(k, lab(r)); }
    const e = $(q), l = [...n].sort((a, b) => b[1]-a[1]), was = e.value; e.hidden = l.length < 2 || l.length > 400;
    e.innerHTML = `<option value="*">${name} 전체</option>`+(e.hidden ? '' : l.map(([k, m]) => `<option value="${esc(k)}">${esc(lab ? t.get(k) : q === '#f-hist' ? cond.histKo(k) || '없음' : q === '#f-moved' ? cond.movedKo(k) : k)} (${m.toLocaleString()})</option>`).join('')); e.value = !e.hidden && n.has(was) ? was : '*';
  }
  $('#find').placeholder = S.ds.kind === 'plain' ? '이름, metadata 검색' : '종류, 하중, 재료 검색';
  // for a plain dataset: the extra values that differ between samples, to show in the list
  S.show = []; if (S.ds.kind === 'plain') { const keys = Object.keys(c(S.rows[0] || [], 'extra') || {}); S.show = keys.filter(k => k !== 'filename_id' && !/^num_|^geom_/.test(k) && S.rows.some(r => c(r, 'extra')?.[k] !== c(S.rows[0], 'extra')?.[k])).slice(0, 3); }
}
const haystack = r => [c(r, 'kind'), c(r, 'kind_ko'), c(r, 'load'), c(r, 'case_ko'), c(r, 'support'), c(r, 'support_ko'), c(r, 'materials').join(' '), c(r, 'shape'), c(r, 'history'), cond.histKo(c(r, 'history')), ...Object.entries(c(r, 'extra') || {}).map(q => q.join(' '))].join(' ').toLowerCase();
function apply() {
  const f = FILT.map(([q, , key]) => [$(q).value, key]).filter(q => q[0] !== '*' && q[0] !== ''), w = $('#find').value.trim().toLowerCase().split(/\s+/).filter(Boolean); S.view = [];
  S.rows.forEach((r, i) => { for (const [v, key] of f) if (![key(r)].flat().includes(v)) return; if (w.length) { const t = haystack(r); if (!w.every(x => t.includes(x))) return; } S.view.push(i); }); list();
}
const H = 52;
const short = v => typeof v === 'number' ? +v.toPrecision(4) : v;
function rowText(r) {
  if (S.ds.kind !== 'plain') { const more = [c(r, 'case_ko') || c(r, 'load'), c(r, 'history') && cond.histKo(c(r, 'history')), [...new Set(c(r, 'materials'))].join(', ')].filter(Boolean); return [`<b>${esc(c(r, 'kind_ko') || c(r, 'kind'))}</b> <span class="en">#${esc(String(c(r, 'shape')).split('__').pop())}</span>`, more.join(' · ')]; }
  const more = [`절점 ${int(c(r, 'nodes'))}`, c(r, 'frames') > 1 ? `frame ${c(r, 'frames')}` : '', ...(S.show || []).map(k => c(r, 'extra')?.[k] != null ? `${k} ${short(c(r, 'extra')[k])}` : '')].filter(Boolean);
  return [`<b>${esc(c(r, 'shape'))}</b> <span class="en">data/${r[1]}</span>`, more.join(' · ')];
}
function list() {
  const L = $('#list'); $('#pad').style.height = S.view.length*H+'px'; $('#count').textContent = `${S.view.length.toLocaleString()} / ${S.rows.length.toLocaleString()} 표본`; const a = Math.max(0, Math.floor(L.scrollTop/H)-3), b = Math.min(S.view.length, a+Math.ceil(L.clientHeight/H)+7); let h = '';
  for (let j = a; j < b; j++) { const i = S.view[j], [top, more] = rowText(S.rows[i]); h += `<div class="row${i === S.sel ? ' on' : ''}" role="option" aria-selected="${i === S.sel}" style="top:${j*H}px" data-j="${i}"><div>${top}</div><div title="${esc(more)}">${esc(more)}</div></div>`; } $('#pad').innerHTML = h;
}
function step(d) { if (!S.view.length) return; let j = S.view.indexOf(S.sel); j = j < 0 ? 0 : Math.min(S.view.length-1, Math.max(0, j+d)); select(S.view[j], true); }
let timer; function select(i, scroll) {
  if (i < 0) return; S.sel = i; const L = $('#list'), j = S.view.indexOf(i); if (scroll && j >= 0) { if (j*H < L.scrollTop) L.scrollTop = j*H; else if ((j+1)*H > L.scrollTop+L.clientHeight) L.scrollTop = (j+1)*H-L.clientHeight; } list();
  const r = S.rows[i]; S.cur = {ds: S.ds.id, file: S.files[r[0]], i: r[1]}; hash();
  clearTimeout(timer); timer = setTimeout(current, 90);
}
function hash() { if (S.cur) history.replaceState(null, '', '#'+new URLSearchParams({...S.cur, tab: S.tab})); }
// ---- what the shown tab needs
function current() {
  if (!S.cur) return;
  if (S.tab === 'one') { if (S.smp?.key !== [S.cur.ds, S.cur.file, S.cur.i].join('\n')) load(); else { list(); V.draw(); } }
  else if (S.tab === 'table') showTable(); else if (S.tab === 'tree') showTree();
}
let ctl; async function load() {
  ctl?.abort(); ctl = new AbortController(); const q = {...S.cur}, me = ctl, w = setTimeout(() => busy(true), 150);
  try {
    const s = await binary('/api/sample', q, me.signal); if (me !== ctl) return; const old = S.smp;
    s.q = q; s.key = [q.ds, q.file, q.i].join('\n'); s.fields = new Map(); S.smp = s; S.pick = null; tip(null); stop(); if (s.info.view !== 'plain' && S.autoCut) plain.resetCut();
    page().show(s, old);
  } catch (e) { if (e.name !== 'AbortError' && me === ctl) { console.error(e.stack || e); clearSample(); S.smp = null; $('#right').innerHTML = `<div class="warn">이 표본을 읽지 못했습니다: ${esc(e.message)}</div>`; } } finally { clearTimeout(w); if (me === ctl) busy(false); }
}
function clearSample() { ctl?.abort(); stop(); $('#right').innerHTML = ''; $('#time').hidden = true; $('#legend').innerHTML = ''; tip(null); S.pick = null; V.a = null; V.draw(); }
function tab(name) {
  S.tab = name; for (const b of document.querySelectorAll('nav button')) b.classList.toggle('on', b.dataset.tab === name);
  for (const q of ['#mid', '#right']) $(q).hidden = name !== 'one'; $('#left').hidden = name === 'sum'; $('#sum').hidden = name !== 'sum'; $('#table').hidden = name !== 'table'; $('#tree').hidden = name !== 'tree';
  if (name !== 'one') stop(); if (name === 'sum') { if (S.rows.length) summary(); } else list();
  hash(); current();
}
const clearAll = () => { for (const [q] of FILT) $(q).value = '*'; $('#find').value = ''; apply(); };
// ---- events
addEventListener('error', e => { $('#note').textContent = '오류: '+e.message; }); addEventListener('unhandledrejection', e => { $('#note').textContent = '오류: '+(e.reason?.message || e.reason); });
document.documentElement.dataset.theme = localStorage.cvTheme || (matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light'); palette();
V.onpick = (p, x, y) => { if (S.smp) page().picked(p, x, y); }; window.CV = {S, V};
$('#ds').onchange = e => openSet(sets.find(q => q.id === e.target.value)); $('#reload').onclick = () => start();
for (const b of document.querySelectorAll('nav button')) b.onclick = () => tab(b.dataset.tab);
$('#theme').onclick = () => { localStorage.cvTheme = document.documentElement.dataset.theme = K.dark ? 'light' : 'dark'; palette(); sceneColors(); if (S.smp && S.tab === 'one') page().restyle(); else if (S.smp) S.smp.key = null; V.draw(); };
$('#find').oninput = apply; for (const [q] of FILT) $(q).onchange = apply; $('#clear').onclick = clearAll; $('#list').onscroll = list; new ResizeObserver(list).observe($('#list'));
$('#pad').onclick = e => { const r = e.target.closest('.row'); if (r) select(+r.dataset.j); };
addEventListener('keydown', e => { if (/INPUT|SELECT|TEXTAREA/.test(e.target.tagName) || $('#left').hidden || e.ctrlKey || e.metaKey || e.altKey) return; const d = {ArrowDown: 1, ArrowUp: -1, PageDown: 10, PageUp: -10}[e.key]; if (d) { e.preventDefault(); step(d); } });
const paint = () => { if (S.smp) page().paint(); };
let due; const soon = () => { due ??= requestAnimationFrame(() => { due = null; paint(); }); };
function setMode(m) { if (!S.smp) return; if (S.smp.info.view === 'plain') S.pmode = m; else S.mode = m; $('#mode').value = m; paint(); }
$('#mode').onchange = e => setMode(e.target.value);
$('#cut').onchange = () => { S.autoCut = false; paint(); }; $('#cutside').onclick = () => { S.side = -(S.side || 1); paint(); };
$('#edges').onchange = e => { if (S.smp?.info.view === 'plain') S.plainEdges = e.target.checked; else S.condEdges = e.target.checked; paint(); };
$('#arrows').onchange = e => { S.arrows = e.target.checked; paint(); };
$('#deform').onchange = e => { S.deform = e.target.value; if (S.smp) S.smp.timeKey = null; paint(); };
for (const q of ['#clip', '#slab', '#bcs']) $(q).onchange = paint;
$('#cutat').oninput = soon; $('#apart').oninput = soon; $('#psize').oninput = soon;
$('#parts').onchange = e => { const p = +e.target.dataset.p; if (e.target.checked) S.hidden.delete(p); else S.hidden.add(p); paint(); };
document.querySelectorAll('.views button').forEach(b => { b.onclick = () => V.look(b.dataset.v); });
$('#right').onclick = async e => {
  const b = e.target.closest('button'); if (!b) return;
  if (b.dataset.i) select(+b.dataset.i, true);
  if (b.dataset.mode) setMode(b.dataset.mode);
  if (b.dataset.copy) { await navigator.clipboard.writeText(b.dataset.copy); b.textContent = '복사됨'; setTimeout(() => { b.textContent = '경로 복사'; }, 1200); }
};
$('#sum').onclick = e => { const b = e.target.closest('button'); if (!b) return; if ('all' in b.dataset) { clearAll(); return summary(); } if (b.dataset.go === 'find') $('#find').value = b.dataset.v; else if (b.dataset.go) $(b.dataset.go).value = b.dataset.v; else return; apply(); if (S.view.length) select(S.view[0], true); tab('one'); };
start();
