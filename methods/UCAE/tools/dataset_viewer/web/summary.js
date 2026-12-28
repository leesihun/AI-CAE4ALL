// Summary of a dataset, after the filters of the list.
import {$, S, esc, num, si, int, histo, SPLIT} from './util.js';
import {histKo, movedKo} from './cond.js';

const TOP = 200;
function bars(title, rows, go) { const mx = Math.max(...rows.map(q => q[1])), more = rows.length-TOP; return `<div class="card"><h3>${esc(title)} <span class="en">${int(rows.length)}가지</span></h3><div class="more">${rows.slice(0, TOP).map(([t, n, k]) => `<button class="hb" ${go ? `data-go="${esc(go)}" data-v="${esc(k)}"` : ''} data-tip="${esc(`${t}: ${int(n)} 표본`)}"><span class="name">${esc(t)}</span><span><i style="width:${100*n/mx}%"></i></span><span class="n">${int(n)}</span></button>`).join('')}${more > 0 ? `<div class="none">많은 것부터 ${TOP}가지만 보여줍니다. 나머지 ${int(more)}가지</div>` : ''}</div></div>`; }
function hist(title, v, u, log = true) {
  v = v.filter(x => x != null && typeof x === 'number' && isFinite(x)); if (!v.length) return ''; let lo = Infinity, hi = -Infinity; for (const x of v) { lo = Math.min(lo, x); hi = Math.max(hi, x); } if (log && lo <= 0) log = false; const f = x => u ? si(x, u, 2) : num(x, 3), s = histo(v, {log, lo, hi, n: 30, label: log ? 'log 축' : '', f, what: '표본'}); return `<div class="card"><h3>${esc(title)}</h3>${s || `<div class="none">모두 ${f(lo)}</div>`}</div>`;
}
const counted = (R, g, lab) => { const n = new Map(); for (const r of R) for (const k of new Set([g(r)].flat())) n.set(k, (n.get(k) || 0)+1); return [...n].sort((a, b) => b[1]-a[1]).map(([k, m]) => [lab ? lab(k) : k, m, k]); };
const tiles = q => `<div class="tiles">${q.map(([t, n]) => `<div><b>${int(n)}</b>${esc(t)}</div>`).join('')}</div>`;
export function summary() {
  const R = S.view.map(i => S.rows[i]); if (!R.length) { $('#sum').innerHTML = '<p>표본이 없습니다.</p>'; return; }
  const c = (r, k) => r[S.col[k]], col = k => R.map(r => c(r, k)), filtered = S.view.length === S.rows.length ? '' : '<p>목록의 필터가 적용된 결과입니다. <button data-all>필터 지우기</button></p>';
  const split = bars('분할', counted(R, r => c(r, 'split'), k => SPLIT[k] || k), '#f-split');
  if (S.ds.kind === 'plain') {
    const extras = col('extra'), keys = [...new Set(extras.flatMap(e => Object.keys(e || {})))]; let cards = split+hist('절점 수', col('nodes'), '')+(new Set(col('frames')).size > 1 ? hist('frame 수', col('frames'), '', false) : '');
    for (const k of keys) { const v = extras.map(e => e?.[k]).filter(x => x != null && x !== ''); if (!v.length) continue; if (v.every(x => typeof x === 'number')) { if (new Set(v).size > 1) cards += hist(k, v, ''); } else { const n = new Set(v).size; if (n > 1 && n <= TOP) cards += bars(k, counted(R, r => c(r, 'extra')?.[k] ?? '없음'), 'find'); } }
    const same = keys.filter(k => new Set(extras.map(e => e?.[k])).size === 1);
    if (same.length) cards += `<div class="card"><h3>모든 표본에서 같은 값</h3><table class="info">${same.map(k => `<tr><th>${esc(k)}</th><td class="t">${esc(extras[0]?.[k])}</td></tr>`).join('')}</table></div>`;
    $('#sum').innerHTML = tiles([['표본', R.length], ['형상', new Set(col('shape')).size], ['가장 큰 절점 수', col('nodes').reduce((a, b) => Math.max(a, b), 0)], ['frame', col('frames').reduce((a, b) => Math.max(a, b), 0)]])+filtered+`<div class="grid">${cards}</div>`; return;
  }
  const ko = new Map(R.map(r => [c(r, 'kind'), c(r, 'kind_ko') || c(r, 'kind')])), ks = new Map(R.map(r => [c(r, 'support'), c(r, 'support_ko')])), kl = new Map(R.map(r => [c(r, 'load'), c(r, 'case_ko')])), T = R.some(r => c(r, 'dt') != null), h = R.some(r => c(r, 'history'));
  $('#sum').innerHTML = tiles([['표본', R.length], ['형상', new Set(col('shape')).size], ['종류', ko.size], ['재료', new Set(col('materials').flat()).size], ['접촉이 있는 표본', R.filter(r => c(r, 'contact')).length]])+filtered+`<div class="grid">${bars('종류', counted(R, r => c(r, 'kind'), k => ko.get(k)), '#f-kind')}${bars('재료', counted(R, r => c(r, 'materials')), '#f-mat')}${bars('지지 조건', counted(R, r => c(r, 'support') || '없음', k => ks.get(k) || k), 'find')}${bars('하중', counted(R, r => c(r, 'load') || '없음', k => kl.get(k) || k), 'find')}${bars('받침 이동', counted(R, r => c(r, 'moved'), movedKo), '#f-moved')}${h ? bars('시간 이력', counted(R, r => c(r, 'history'), histKo), '#f-hist') : ''}${split}${hist('절점 수', col('nodes'), '')}${hist('요소 수', col('cells'), '')}${hist('강도비 (최대 응력 / 재료 강도)', col('strength'), '')}${hist('최대 변위', col('max_disp'), 'm')}${T ? hist('저장 간격 Δt', col('dt'), 's')+hist('Δt·f₁', col('dt_f1'), '')+hist('1차 진동수 f₁', col('f1'), 'Hz')+hist('감쇠비 ζ', col('zeta'), '') : ''}</div>`;
}
