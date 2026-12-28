// Two pages on the chosen sample's file: the variables as tables (statistics, node values), and the structure of the .h5.
import {$, S, esc, num, int, bytes, json, binary, histo, extent} from './util.js';

const ROLE_ORDER = ['좌표', '결과', '조건', '파트'];
const cellText = v => v === null || v === undefined ? '–' : typeof v === 'number' ? (Number.isInteger(v) && Math.abs(v) < 1e15 ? String(v) : String(+v.toPrecision(7))) : String(v);
const opt = (v, t, on) => `<option value="${esc(v)}"${String(v) === String(on) ? ' selected' : ''}>${esc(t)}</option>`;
const fail = (e, el) => { el.innerHTML = `<div class="warn">읽지 못했습니다: ${esc(e.message)}</div>`; };
// ---------------------------------------------------------------- variables
// kept between samples of one dataset: chosen columns and sorting
const T_ = {ds: null, key: null, stats: 'all', frame: null, cols: null, sort: '', desc: false, offset: 0, hist: '', vars: [], T: 1, N: 0};
const q_ = () => ({ds: S.cur.ds, file: S.cur.file, i: S.cur.i});
let ticket = 0;
export async function showTable() {
  const E = $('#table'); if (!S.cur) { E.innerHTML = '<p>표본을 고르면 변수 표가 나옵니다.</p>'; return; }
  const key = [S.cur.ds, S.cur.file, S.cur.i].join('\n'); if (T_.key === key && E.firstChild) return;
  if (T_.ds !== S.cur.ds) Object.assign(T_, {ds: S.cur.ds, cols: null, sort: '', desc: false, hist: '', stats: 'all'});
  Object.assign(T_, {key, offset: 0, frame: null});
  const tk = ++ticket; E.innerHTML = '<p class="en">읽는 중입니다.</p>';
  let o; try { o = await json('/api/vars', {...q_(), t: T_.stats === 'all' ? '' : T_.stats}); } catch (e) { if (tk === ticket) { T_.key = null; fail(e, E); } return; } if (tk !== ticket) return;
  T_.T = o.T; T_.N = o.N; T_.vars = o.vars; T_.frame = o.T-1; const names = o.vars.map(v => v.name);
  if (!T_.cols || T_.cols.some(n => !names.includes(n))) T_.cols = [...names.slice(0, 3), ...o.vars.filter(v => v.role === '결과').slice(0, 6).map(v => v.name)];
  if (!names.includes(T_.sort)) T_.sort = '';
  E.innerHTML = `<div class="card"><h3>변수 <span class="en">data/${S.cur.i}/nodal_data · 변수 ${o.vars.length}개 × frame ${int(o.T)}개 × 절점 ${int(o.N)}개</span></h3>
<div class="tools"><label>통계를 낼 범위 <select id="t-stats">${opt('all', '모든 frame', T_.stats === 'all' ? 'all' : '')}${opt('one', 'frame 하나', T_.stats === 'all' ? '' : 'one')}</select></label><input id="t-st" type="number" min="0" max="${o.T-1}" value="${T_.stats === 'all' ? o.T-1 : Math.min(+T_.stats, o.T-1)}" aria-label="frame 번호"${T_.stats === 'all' ? ' hidden' : ''}><span class="en">변수 이름을 누르면 값의 분포가 나옵니다.</span></div>
<div class="scroll" id="t-vars"></div><div id="t-hist"></div></div>
<div class="card"><h3>절점 값 <span class="en">한 frame의 값을 절점별로</span></h3>
<details class="pick"><summary>보여줄 변수 고르기 <span class="en" id="t-ncol"></span></summary><div id="t-cols">${o.vars.map(v => `<label data-tip="${esc(v.ko || v.name)}"><input type="checkbox" value="${esc(v.name)}"${T_.cols.includes(v.name) ? ' checked' : ''}> ${esc(v.name)}</label>`).join('')}</div><button id="t-all">모두</button> <button id="t-none">좌표만</button></details>
<div class="tools"><label>frame <input id="t-frame" type="number" min="0" max="${o.T-1}" value="${T_.frame}"></label><label>절점 번호로 이동 <input id="t-node" type="number" min="0" max="${o.N-1}" placeholder="0 – ${o.N-1}"></label><span class="pager"><button data-page="first">처음</button><button data-page="prev">이전</button><span id="t-at"></span><button data-page="next">다음</button><button data-page="last">끝</button></span></div>
<div class="scroll" id="t-rows"></div></div>`;
  stats(); rows();
}
function stats() {
  $('#t-vars').innerHTML = `<table class="data"><tr><th>#</th><th>변수</th><th>뜻</th><th>단위</th><th>역할</th><th>최소</th><th>최대</th><th>평균</th><th>표준편차</th><th>NaN</th><th>0인 값</th><th data-tip="파일의 metadata/normalization_params에 저장된 값">저장된 평균</th><th data-tip="파일의 metadata/normalization_params에 저장된 값">저장된 표준편차</th></tr>${T_.vars.map((v, j) => `<tr class="${v.name === T_.hist ? 'on' : ''}"><td>${j}</td><td class="t"><button class="link" data-hist="${esc(v.name)}">${esc(v.name)}</button></td><td class="t">${esc(v.ko)}</td><td class="t">${esc(v.unit)}</td><td class="t">${esc(v.role)}</td><td>${num(v.min, 5)}</td><td>${num(v.max, 5)}</td><td>${num(v.mean, 5)}</td><td>${num(v.std, 5)}</td><td${v.nan ? ' class="bad"' : ''}>${int(v.nan)}</td><td>${int(v.zero)}</td><td>${num(v.norm_mean, 5)}</td><td>${num(v.norm_std, 5)}</td></tr>`).join('')}</table>`;
}
async function hist() {
  const E = $('#t-hist'), n = T_.hist; if (!n) { E.innerHTML = ''; return; } const tk = ticket; E.innerHTML = '<p class="en">읽는 중입니다.</p>';
  let b; try { b = await binary('/api/field', {...q_(), names: n}); } catch (e) { return fail(e, E); } if (tk !== ticket || n !== T_.hist) return;
  const [, T, N] = b.info.shape, t = T_.stats === 'all' ? null : Math.min(+T_.stats, T-1), v = t === null ? b.a.v : b.a.v.subarray(t*N, (t+1)*N), [lo, hi] = extent(v), unit = T_.vars.find(q => q.name === n).unit;
  E.innerHTML = `<div class="one"><b>${esc(n)}</b> <span class="en">${esc(unit)} · ${t === null ? '모든 frame' : 'frame '+t} · 값 ${int(v.length)}개</span>${histo(v, {lo, hi, n: 50, label: n, f: x => num(x), what: '값'}) || `<div class="none">모두 ${num(lo)}</div>`}</div>`;
}
async function rows(node) {
  const E = $('#t-rows'), tk = ticket; $('#t-ncol').textContent = `${T_.cols.length} / ${T_.vars.length}`;
  if (!T_.cols.length) { E.innerHTML = '<p class="en">변수를 하나 이상 고르세요.</p>'; return; }
  const names = T_.vars.map(v => v.name).filter(n => T_.cols.includes(n)); let o;
  try { o = await json('/api/rows', {...q_(), t: T_.frame, names: names.join(','), sort: names.includes(T_.sort) ? T_.sort : '', desc: T_.desc ? 1 : 0, offset: T_.offset, ...(node === undefined ? {} : {node})}); } catch (e) { return fail(e, E); } if (tk !== ticket) return;
  T_.offset = o.offset; $('#t-at').textContent = `${int(o.offset+1)} – ${int(o.offset+o.nodes.length)} / ${int(o.total)}`;
  const arrow = n => T_.sort === n ? (T_.desc ? ' ▼' : ' ▲') : '';
  E.innerHTML = `<table class="data"><tr><th><button class="link" data-sort="">절점${T_.sort === '' ? (T_.desc ? ' ▼' : ' ▲') : ''}</button></th>${o.cols.map(n => { const v = T_.vars.find(q => q.name === n); return `<th data-tip="${esc((v.ko || v.name)+(v.unit ? ', 단위 '+v.unit : ''))}"><button class="link" data-sort="${esc(n)}">${esc(n)}${arrow(n)}</button></th>`; }).join('')}</tr>${o.nodes.map((k, r) => `<tr class="${k === node ? 'on' : ''}"><th>${k}</th>${o.data[r].map(v => `<td>${v === null ? '–' : num(v, 6)}</td>`).join('')}</tr>`).join('')}</table>`;
  if (node !== undefined) E.querySelector('tr.on')?.scrollIntoView({block: 'center'});
}
$('#table').addEventListener('click', e => {
  const b = e.target.closest('button'); if (!b) return;
  if (b.dataset.hist !== undefined) { T_.hist = T_.hist === b.dataset.hist ? '' : b.dataset.hist; stats(); hist(); }
  else if (b.dataset.sort !== undefined) { const n = b.dataset.sort; T_.desc = T_.sort === n ? !T_.desc : false; T_.sort = n; T_.offset = 0; rows(); }
  else if (b.dataset.page) { const last = Math.floor((T_.N-1)/100)*100; T_.offset = {first: 0, prev: Math.max(0, T_.offset-100), next: Math.min(last, T_.offset+100), last}[b.dataset.page]; rows(); }
  else if (b.id === 't-all' || b.id === 't-none') { T_.cols = T_.vars.map(v => v.name).filter((n, j) => b.id === 't-all' || j < 3); $('#t-cols').querySelectorAll('input').forEach(c => { c.checked = T_.cols.includes(c.value); }); T_.offset = 0; rows(); }
});
$('#table').addEventListener('change', async e => {
  const q = e.target;
  if (q.closest('#t-cols')) { T_.cols = [...$('#t-cols').querySelectorAll('input:checked')].map(c => c.value); rows(); }
  else if (q.id === 't-frame') { T_.frame = q.value = Math.max(0, Math.min(T_.T-1, Math.round(+q.value || 0))); rows(); }
  else if (q.id === 't-node') { if (q.value !== '') rows(Math.max(0, Math.min(T_.N-1, Math.round(+q.value)))); }
  else if (q.id === 't-stats' || q.id === 't-st') {
    const one = $('#t-stats').value === 'one', st = $('#t-st'); st.hidden = !one; st.value = Math.max(0, Math.min(T_.T-1, Math.round(+st.value || 0))); T_.stats = one ? st.value : 'all'; const tk = ticket;
    try { const o = await json('/api/vars', {...q_(), t: one ? st.value : ''}); if (tk !== ticket) return; T_.vars = o.vars; stats(); hist(); } catch (x) { fail(x, $('#t-vars')); }
  }
});
// ---------------------------------------------------------------- the file
const F_ = {ds: null, file: null, i: null, nodes: new Map(), open: new Set(), pick: '', val: null};
const getTree = (path, offset = 0, find = '') => json('/api/tree', {ds: F_.ds, file: F_.file, path, offset, find});
const join = (p, n) => p ? p+'/'+n : n;
async function load(path, offset = 0, find = '') { const o = await getTree(path, offset, find); F_.nodes.set(path, o); return o; }
export async function showTree(file) {
  const E = $('#tree'); if (!S.cur) { E.innerHTML = '<p>표본을 고르면 파일 구조가 나옵니다.</p>'; return; }
  const want = file || S.cur.file; if (F_.ds === S.cur.ds && F_.file === want && F_.i === S.cur.i && E.firstChild) return;
  const same = F_.ds === S.cur.ds && F_.file === want; Object.assign(F_, {ds: S.cur.ds, file: want, i: S.cur.i});
  if (!same) { F_.nodes = new Map(); F_.open = new Set(); F_.pick = ''; }
  const tk = F_.ds+F_.file+F_.i; if (!same || !E.firstChild) E.innerHTML = '<p class="en">읽는 중입니다.</p>';
  try {
    const root = await load(''); if (root.children.some(c => c.name === 'data')) { F_.open.add('data'); const d = await load('data', 0, want === S.cur.file ? String(S.cur.i) : ''); const i = want === S.cur.file ? String(S.cur.i) : d.children[0]?.name;
      if (i !== undefined) { for (const q of [...F_.open]) if (/^data\/\d+$/.test(q) && q !== 'data/'+i) F_.open.delete(q); F_.open.add('data/'+i); await load('data/'+i);
        // the same dataset of the new sample stays chosen
        const m = F_.pick.match(/^data\/\d+(\/.*)?$/); if (m) F_.pick = 'data/'+i+(m[1] || ''); else if (!F_.pick) F_.pick = `data/${i}/nodal_data`; } }
  } catch (e) { return fail(e, E); }
  if (tk !== F_.ds+F_.file+F_.i) return;
  if (!same || !$('#f-file')) E.innerHTML = `<div class="tools"><label>파일 <select id="f-file">${S.files.map(f => opt(f, f, want)).join('')}</select></label><span class="en" id="f-size"></span></div><div class="files"><div id="f-tree" class="card"></div><div id="f-detail" class="card"></div></div>`;
  $('#f-file').value = want; $('#f-size').textContent = `파일 크기 ${bytes(F_.nodes.get('').size)}`; drawTree(); detail(F_.pick);
}
const chip = c => c.type === 'group' ? `묶음 · ${int(c.n)}개` : c.type === 'link' ? `link → ${c.target}` : `${c.shape.length ? c.shape.map(int).join(' × ') : '값 하나'} · ${c.dtype}`;
function branch(path) {
  const o = F_.nodes.get(path); if (!o) return '<li class="en">읽는 중</li>';
  let h = o.children.map(c => { const p = join(path, c.name), open = F_.open.has(p), g = c.type === 'group'; return `<li><button class="node${p === F_.pick ? ' on' : ''}" data-path="${esc(p)}" data-group="${g ? 1 : ''}"><span class="tw">${g ? (open ? '▾' : '▸') : ''}</span><span class="nm">${esc(c.name)}</span><span class="en">${esc(chip(c))}</span></button>${g && open ? `<ul>${branch(p)}</ul>` : ''}</li>`; }).join('');
  if (o.n > o.children.length) h += `<li class="pager"><button data-more="${esc(path)}" data-off="${Math.max(0, o.offset-50)}"${o.offset ? '' : ' disabled'}>이전</button><span class="en">${int(o.offset+1)} – ${int(o.offset+o.children.length)} / ${int(o.n)}</span><button data-more="${esc(path)}" data-off="${o.offset+50}"${o.offset+o.children.length < o.n ? '' : ' disabled'}>다음</button></li>`;
  return h;
}
function drawTree() { const E = $('#f-tree'), keep = E.scrollTop; E.innerHTML = `<ul class="root"><li><button class="node${F_.pick === '' ? ' on' : ''}" data-path="" data-group="1"><span class="tw">▾</span><span class="nm">/</span><span class="en">${esc(F_.file.split(/[\\/]/).pop())}</span></button><ul>${branch('')}</ul></li></ul>`; E.scrollTop = keep; }
const attrRows = a => Object.entries(a).map(([k, v]) => { let t = v; if (typeof v === 'string' && /^\s*[{[]/.test(v)) { try { t = JSON.stringify(JSON.parse(v), null, 2); } catch {} } else if (Array.isArray(v)) t = JSON.stringify(v); return `<tr><th>${esc(k)}</th><td class="t">${typeof t === 'string' && t.includes('\n') ? `<pre>${esc(t)}</pre>` : esc(cellText(t))}</td></tr>`; }).join('');
let pickNo = 0;
async function detail(path) {
  const E = $('#f-detail'), tk = ++pickNo; if (!E) return; let o;
  try { o = await getTree(path); } catch (e) { return fail(e, E); } if (tk !== pickNo) return;
  const d = o.type === 'dataset';
  E.innerHTML = `<h3>/${esc(path)} <span class="en">${d ? 'dataset' : `group · 항목 ${int(o.n)}개`}</span></h3>`
    +(d ? `<table class="info"><tr><th>shape</th><td class="t">${o.shape.length ? o.shape.map(int).join(' × ') : '값 하나 (scalar)'}</td></tr><tr><th>dtype</th><td class="t">${esc(o.dtype)}</td></tr><tr><th>압축</th><td class="t">${o.compression ? esc(o.compression)+(o.level != null ? ` (level ${o.level})` : '') : '없음'}</td></tr><tr><th>chunk</th><td class="t">${o.chunks ? o.chunks.join(' × ') : '없음 (연속 저장)'}</td></tr><tr><th>크기</th><td class="t">${bytes(o.bytes)}${o.stored && o.stored !== o.bytes ? ` <span class="en">(파일에서 ${bytes(o.stored)})</span>` : ''}</td></tr></table>` : '')
    +`<h4>attribute <span class="en">${Object.keys(o.attrs).length}개</span></h4>${Object.keys(o.attrs).length ? `<div class="scroll"><table class="info">${attrRows(o.attrs)}</table></div>` : '<div class="en">없음</div>'}`
    +(d ? '<h4>내용</h4><div id="f-values"></div>' : '');
  if (d) { F_.val = {path, lead: [], r: 0, c: 0}; values(); }
}
async function values() {
  const E = $('#f-values'), v = F_.val, tk = pickNo; if (!E) return; let o;
  try { o = await json('/api/values', {ds: F_.ds, file: F_.file, path: v.path, lead: v.lead.join(','), r: v.r, c: v.c}); } catch (e) { return fail(e, E); } if (tk !== pickNo || v !== F_.val) return;
  v.lead = o.lead; v.r = o.rows[0] ?? 0; v.c = o.cols[0] ?? 0; const n = o.shape.length, ax = k => o.axes?.[k] ?? `축 ${k}`, rowAxis = n < 2 ? (n ? ax(0) : '') : ax(o.turned ? n-1 : n-2), colAxis = n < 2 ? '' : ax(o.turned ? n-2 : n-1);
  const leads = o.lead.map((x, k) => `<label>${esc(ax(k))} ${k === 0 && o.lead_names ? `<select data-lead="${k}">${o.lead_names.map((s, j) => opt(j, `${j}. ${s}`, x)).join('')}</select>` : `<input type="number" data-lead="${k}" min="0" max="${o.shape[k]-1}" value="${x}">`}</label>`).join('');
  const pager = (name, at, len, total, step) => total > len || at ? `<span class="pager"><span class="en">${esc(name)}</span><button data-v="${step === 100 ? 'r' : 'c'}" data-to="${Math.max(0, at-step)}"${at ? '' : ' disabled'}>이전</button><span class="en">${int(at)} – ${int(at+len-1)} / ${int(total)}</span><button data-v="${step === 100 ? 'r' : 'c'}" data-to="${at+step}"${at+len < total ? '' : ' disabled'}>다음</button><input type="number" data-jump="${step === 100 ? 'r' : 'c'}" min="0" max="${total-1}" placeholder="번호"></span>` : '';
  const head = o.cols.map(c => o.col_names?.[c] ?? (n < 2 ? '값' : c));
  E.innerHTML = `<div class="tools">${leads}${n >= 1 ? pager(rowAxis || '행', v.r, o.rows.length, o.total[0], 100) : ''}${n >= 2 ? pager(colAxis || '열', v.c, o.cols.length, o.total[1], 24) : ''}</div>`
    +(n >= 2 ? `<div class="en">행: ${esc(rowAxis)}, 열: ${esc(colAxis)}</div>` : '')
    +`<div class="scroll vals"><table class="data">${n ? `<tr><th>${esc(rowAxis)}</th>${o.row_names ? '<th>변수</th>' : ''}${head.map(c => `<th>${esc(c)}</th>`).join('')}</tr>` : ''}${o.data.map((q, r) => `<tr>${n ? `<th>${o.rows[r]}</th>` : ''}${o.row_names ? `<td class="t">${esc(o.row_names[o.rows[r]] ?? '')}</td>` : ''}${q.map(x => `<td${typeof x === 'string' ? ' class="t"' : ''}>${esc(cellText(x))}</td>`).join('')}</tr>`).join('')}</table></div>`;
}
$('#tree').addEventListener('click', async e => {
  const b = e.target.closest('button'); if (!b) return;
  try {
    if (b.classList.contains('node')) {
      const p = b.dataset.path, again = F_.pick === p; F_.pick = p;
      if (b.dataset.group && p) { if (F_.open.has(p) && again) F_.open.delete(p); else { F_.open.add(p); if (!F_.nodes.has(p)) await load(p); } }
      drawTree(); detail(p);
    } else if (b.dataset.more !== undefined) { await load(b.dataset.more, +b.dataset.off); drawTree(); }
    else if (b.dataset.to !== undefined) { F_.val[b.dataset.v] = +b.dataset.to; values(); }
  } catch (x) { fail(x, $('#f-detail')); }
});
$('#tree').addEventListener('change', e => {
  const q = e.target;
  if (q.id === 'f-file') showTree(q.value);
  else if (q.dataset.lead !== undefined) { F_.val.lead[+q.dataset.lead] = +q.value || 0; values(); }
  else if (q.dataset.jump && q.value !== '') { F_.val[q.dataset.jump] = +q.value; values(); }
});
export function resetTables() { T_.key = null; F_.i = null; $('#table').innerHTML = ''; $('#tree').innerHTML = ''; ticket++; pickNo++; }
