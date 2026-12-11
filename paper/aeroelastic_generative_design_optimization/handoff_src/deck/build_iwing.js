// Academic deck: aeroelastic generative design optimisation, imaginary wing derived from the internal MUAV (M201A) model.
// LOCAL ONLY: the MUAV model and every number derived from it are internal data (MSC/ZAERO licensed, not to be taken outside).
// usage: node build_iwing.js <out.pptx>     (figures + flutter_summary.json in ./figs/iwing, made by the iwing scratch scripts)
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");
const SKILL = "C:/Users/Lee/.claude/skills/synced/7b680b7d-299e-4901-b0f3-68253bb94d4f_41ebe329-e057-435b-8575-470d21ea1adf/pptx";
const { applyTheme } = require(SKILL + "/scripts/apply_theme.js");
const OUT = process.argv[2];
const FIG = path.join(__dirname, "figs", "iwing");
const FS = JSON.parse(fs.readFileSync(path.join(FIG, "flutter_summary.json"), "utf8"));

const THEME = {
  name: "Aeroelastic GDO",
  headFontFace: "Malgun Gothic",
  bodyFontFace: "Malgun Gothic",
  colors: {
    dk1: "1A2230", lt1: "FFFFFF", dk2: "0F2A3D", lt2: "F2F5F7",
    accent1: "2E6F8E", accent2: "D98A1C", accent3: "4F8A4C", accent4: "C0533A",
    accent5: "6E7B88", accent6: "A9CADB", hlink: "2E6F8E", folHlink: "6E7B88",
  },
};
const HEX = THEME.colors;

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5 in
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "AI 기반 생성형 설계를 이용한 항공기 날개 구조의 공탄성 최적설계";
pres.subject = "Aeroelastic generative design optimisation of an imaginary wing derived from the internal MUAV model (internal, not for distribution)";
const C = pres.SchemeColor;
const K = { gen: C.accent3, ai: C.accent2, calc: C.accent1, tool: C.accent5, con: C.accent4, ink: C.text1, navy: C.text2, muted: C.accent5 };
const KH = { gen: HEX.accent3, ai: HEX.accent2, calc: HEX.accent1, tool: HEX.accent5, con: HEX.accent4 };
const FOOT = "AI 기반 생성형 설계를 이용한 날개 구조 공탄성 최적설계  |  가상 날개 (MUAV 기반)  |  사내 자료, 외부 반출 금지";

// ------------------------------------------------------------------ layouts
pres.defineSlideMaster({
  title: "TITLE",
  background: { color: C.text2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 1.6, w: 11.7, h: 1.9, fontSize: 34, bold: true, color: C.background1, valign: "bottom", align: "left", margin: 0, lineSpacingMultiple: 1.1 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 3.7, w: 11.7, h: 0.9, fontSize: 16, color: C.accent6, valign: "top", align: "left", margin: 0, italic: true }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: C.background1 },
  objects: [
    { placeholder: { options: { name: "kicker", type: "body", x: 0.6, y: 0.32, w: 9.0, h: 0.3, fontSize: 12, bold: true, color: C.accent1, valign: "middle", align: "left", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.62, w: 12.1, h: 0.62, fontSize: 26, bold: true, color: C.text2, valign: "middle", align: "left", margin: 0 }, text: "" } },
    { line: { x: 0.6, y: 1.32, w: 12.13, h: 0, line: { color: "D5DBE1", width: 0.75 } } },
    { text: { text: FOOT, options: { x: 0.6, y: 7.06, w: 10, h: 0.25, fontSize: 9, color: C.accent5, margin: 0 } } },
  ],
  slideNumber: { x: 12.23, y: 7.06, w: 0.5, h: 0.25, fontSize: 9, color: C.accent5, align: "right", margin: 0 },
});

// ------------------------------------------------------------------ helpers (as in build.js)
let nObj = 0;
const nm = (p) => `${p}-${++nObj}`;

// mini markup: **bold**, _{sub}, ^{sup}
function runs(str, base = {}) {
  const out = [];
  for (const seg of str.split(/(\*\*[^*]+\*\*)/)) {
    if (!seg) continue;
    const b = seg.startsWith("**");
    const body = b ? seg.slice(2, -2) : seg;
    for (const tok of body.split(/(_\{[^}]*\}|\^\{[^}]*\})/)) {
      if (!tok) continue;
      const o = Object.assign({}, base, b ? { bold: true } : {});
      if (tok.startsWith("_{")) out.push({ text: tok.slice(2, -1), options: Object.assign(o, { subscript: true }) });
      else if (tok.startsWith("^{")) out.push({ text: tok.slice(2, -1), options: Object.assign(o, { superscript: true }) });
      else out.push({ text: tok, options: o });
    }
  }
  out.slice(1).forEach((r) => { delete r.options.bullet; delete r.options.align; });
  return out;
}
function paras(items, base = {}) {
  const out = [];
  items.forEach((it, i) => {
    const t = typeof it === "string" ? it : it.t;
    const o = Object.assign({}, base, typeof it === "string" ? {} : it.o);
    const r = runs(t, o);
    if (i < items.length - 1) r[r.length - 1].options.breakLine = true;
    out.push(...r);
  });
  return out;
}
const cell = (str, o = {}) => ({ text: runs(str), options: o });
const bul = (arr) => arr.map((t) => ({ t, o: { bullet: { indent: 13 } } }));
function tx(s, content, o) {
  const opts = Object.assign({ isTextBox: true, margin: 0, color: K.ink, fontSize: 14, valign: "top", objectName: nm("text") }, o);
  s.addText(typeof content === "string" ? runs(content) : content, opts);
}
function pngSize(f) { const b = fs.readFileSync(f); return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) }; }
function fit(s, name, x, y, w, h, align = "center", valign = "middle", alt = "") {
  const f = path.join(FIG, name); const p = pngSize(f); const r = p.w / p.h;
  let ww = w, hh = w / r; if (hh > h) { hh = h; ww = h * r; }
  const xx = align === "left" ? x : align === "right" ? x + w - ww : x + (w - ww) / 2;
  const yy = valign === "top" ? y : valign === "bottom" ? y + h - hh : y + (h - hh) / 2;
  s.addImage({ path: f, x: xx, y: yy, w: ww, h: hh, altText: alt || name, objectName: nm("img") });
  return { x: xx, y: yy, w: ww, h: hh };
}
function eq(s, name, x, y, scale = 0.72) {
  const f = path.join(FIG, name + ".png"); const p = pngSize(f);
  const w = p.w / 300 * scale, h = p.h / 300 * scale;
  s.addImage({ path: f, x, y, w, h, altText: name, objectName: nm("eq") });
  return { w, h };
}
function rect(s, x, y, w, h, fill, line) {
  s.addShape(pres.shapes.RECTANGLE, { x, y, w, h, fill: fill ? { color: fill } : { type: "none" }, line: line ? { color: line, width: 1 } : { type: "none" }, objectName: nm("rect") });
}
function rrect(s, x, y, w, h, fill, line, rad = 0.06) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: rad, fill: fill ? { color: fill } : { type: "none" }, line: line ? { color: line, width: 1.25 } : { type: "none" }, objectName: nm("card") });
}
function hline(s, x, y, w, color = "E3E8EC") {
  s.addShape(pres.shapes.LINE, { x, y, w, h: 0, line: { color, width: 0.75 }, objectName: nm("rule") });
}
function num(s, n, x, y, color, d = 0.42) {
  s.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color }, line: { type: "none" }, objectName: nm("num") });
  tx(s, String(n), { x, y, w: d, h: d, fontSize: d >= 0.42 ? 15 : 12, bold: true, color: C.background1, align: "center", valign: "middle" });
}
function tag(s, label, x, y, w, color) {
  rrect(s, x, y, w, 0.32, color, null, 0.16);
  tx(s, label, { x, y, w, h: 0.32, fontSize: 11.5, bold: true, color: C.background1, align: "center", valign: "middle" });
}
function arrowR(s, x, y, w, color = HEX.accent5) {
  s.addShape(pres.shapes.LINE, { x, y, w, h: 0, line: { color, width: 1.75, endArrowType: "triangle" }, objectName: nm("arrow") });
}
function content(section, kicker, title) {
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: section });
  s.addText(kicker, { placeholder: "kicker" });
  s.addText(title, { placeholder: "title" });
  return s;
}
const TB = () => ({ fontSize: 12, color: HEX.dk1, border: { type: "solid", pt: 0.75, color: "D5DBE1" }, valign: "middle", margin: [0.04, 0.08, 0.04, 0.08] });
const TH = (t) => ({ text: t, options: { bold: true, color: "FFFFFF", fill: { color: HEX.dk2 } } });
const TS = (o = {}) => Object.assign(TB(), { fontSize: 10.5, margin: [0.02, 0.06, 0.02, 0.06] }, o);
const LB = (t, c = HEX.dk1) => ({ text: t, options: { bold: true, color: c } });

// ------------------------------------------------------------------ imaginary-wing helpers
const TBD = "추후 결정";
const tbd = (extra = "") => ({ text: [{ text: TBD, options: { bold: true, color: HEX.accent4 } }].concat(extra ? [{ text: "  " + extra, options: { color: HEX.accent5 } }] : []), options: {} });
const ZSUF = { 0.003: "_z03", 0.01: "_z10" };
const run = (tag, cond, z) => FS[`${tag}_${cond}${z ? ZSUF[z] : ""}`];
let pending = 0;
// first oscillatory flutter of a run; a 0 Hz crossing is the static (divergence) root, shown in the V_D column
function oscF(r) {
  if (!r || r.VF == null) return null;
  if (r.fF >= 0.5) return { V: r.VF, f: r.fF, branch: r.mode, weak: !!r.weak };
  return (r.cross || []).find((c) => c.f >= 0.5) || null;
}
function vfText(r) {
  if (!r) { pending++; return "—"; }
  const c = oscF(r);
  if (!c) return "400까지 없음";
  return `${c.V.toFixed(1)}${c.weak ? "*" : ""}  (${c.f.toFixed(1)} Hz, 가지 ${c.branch})`;
}
const vdText = (r) => (!r ? "—" : r.VD == null ? "400까지 없음" : r.VD.toFixed(0));
const vfCell = (r, o = {}) => {
  const t = vfText(r);
  const c = oscF(r);
  const low = c && c.branch === 2;   // in-plane bending branch
  return { text: t, options: Object.assign({ color: low ? HEX.accent4 : HEX.dk1 }, o) };
};
// structural mass (density x volume, incl. 1.41 kg on clamp grids) and fixed masses [kg]
const M_STRUCT = 236.71, M_NSM = 52.49, M_MLG = 64.9;
// slide 13 reading notes (written from the finished sweep)
const IW_NOTES_13 = [
  "힌지 30 → 50 Hz (ζ 0.003, MFDW 고고도): 첫 플러터 159 → 180 m/s. 잠그면 조종면 가지가 사라지고 75 Hz대 가지가 251 m/s에서 불안정해진다",
  "감쇠 0은 면내 굽힘 가지(모드 2)가 먼저 불안정한 경우가 많고 MTOW 고고도에 약한 교차(*)가 있다. ζ 0.003에서는 약한 교차가 모두 사라지고 모드 2는 MFDW s = 0.25에서만 첫 불안정",
  "발산 속도는 힌지가 단단할수록 낮다 (MFDW 고고도 483 → 430 → 358 m/s). 고고도 ζ 0.003 V_{F}: MFDW 159, LLDW 154, MTOW 159 m/s",
];

// ================================================================== 1. title
pres.addSection({ title: "표지" });
{
  const s = pres.addSlide({ masterName: "TITLE", sectionTitle: "표지" });
  tx(s, "Aeroelastic Generative Design Optimisation", { x: 0.8, y: 1.1, w: 8, h: 0.35, fontSize: 13, bold: true, color: C.accent6 });
  s.addText("AI 기반 생성형 설계를 이용한\n항공기 날개 구조의 공탄성 최적설계", { placeholder: "title" });
  s.addText("Aeroelastic generative design optimisation of a UAV wing structure using a graph-network surrogate and exact differentiable physics", { placeholder: "body" });
  s.addShape(pres.shapes.LINE, { x: 0.8, y: 4.85, w: 1.2, h: 0, line: { color: HEX.accent2, width: 2.5 }, objectName: nm("rule") });
  tx(s, paras(["발표자 이름  ·  소속", "2026. 12", "사내 자료 (MUAV 모델 기반) — 외부 반출 금지"]), { x: 0.8, y: 5.05, w: 5.0, h: 1.1, fontSize: 14, color: C.background1, paraSpaceAfter: 4 });
  fit(s, "model_plan.png", 5.9, 4.95, 7.0, 2.2, "right", "middle", "Imaginary wing plan view: wing box, four control surfaces, hinge line, actuators, root clamp, main landing gear mass, DLM panels");
  s.addNotes("MUAV 날개에서 만든 가상 날개의 외형과 조종면은 고정하고, 내부 날개 박스를 생성형 모델로 설계하는 공탄성 최적설계 연구입니다. MUAV 모델과 이 자료의 모든 수치는 사내 자료이며 외부로 내보내지 않습니다.");
}

// ================================================================== 2. background
pres.addSection({ title: "서론" });
{
  const s = content("서론", "01  연구 배경", "공탄성 제약이 중량을 결정하지만, 레이아웃 탐색은 비용이 크다");
  const cols = [
    [KH.con, "공탄성 제약이 사이징을 좌우", ["고종횡비 날개에서는 플러터·발산·돌풍 하중이 구조 두께 분포를 좌우한다 [2]", "조종면이 있는 날개는 힌지 강성과 조종면 질량이 플러터 모드를 바꾼다"]],
    [KH.tool, "설계 1회 평가가 비싸다", ["FE 모드 해석 + DLM (이중격자법) 비정상 공력 + p-k 반복", "질량(연료) 조건마다 반복", "레이아웃 탐색에 필요한 수천 회 평가가 어렵다"]],
    [KH.calc, "기존 연구는 레이아웃 고정", ["고정된 리브·스파 배치에서 패널 두께만 기울기 기반으로 사이징 [1]", "리브·스파 배치를 공탄성 제약과 함께 탐색한 사례는 제한적 [2]"]],
  ];
  cols.forEach(([col, head, body], i) => {
    const x = 0.6 + i * 4.1, y = 1.65, w = 3.93, h = 3.25;
    rrect(s, x, y, w, h, HEX.lt2, null);
    num(s, i + 1, x + 0.25, y + 0.25, col);
    tx(s, head, { x: x + 0.8, y: y + 0.25, w: w - 0.95, h: 0.42, fontSize: 16, bold: true, color: col, valign: "middle" });
    tx(s, paras(bul(body), { fontSize: 13 }), { x: x + 0.3, y: y + 0.95, w: w - 0.55, h: h - 1.1, paraSpaceAfter: 8, lineSpacingMultiple: 1.1 });
  });
  rrect(s, 0.6, 5.15, 12.13, 1.65, "FBEFEC", null);
  tx(s, "연구 공백", { x: 0.9, y: 5.3, w: 2.0, h: 0.35, fontSize: 15, bold: true, color: K.con });
  tx(s, paras([
    "리브·스파 **레이아웃까지 포함한 설계공간**에서 공탄성·강도 제약을 동시에 만족하는 경량 날개 박스를 탐색하는 효율적 방법이 부족하다.",
    "V_{F}·최대응력 같은 스칼라를 직접 회귀하는 대리모델은 제약 간 물리적 일관성과 설계 민감도를 보장하기 어렵다.",
  ], { fontSize: 14 }), { x: 0.9, y: 5.7, w: 11.6, h: 1.02, paraSpaceAfter: 4, lineSpacingMultiple: 1.1 });
  s.addNotes("세 가지 배경: 공탄성 제약의 중요성, 평가 비용, 레이아웃 고정의 한계. 아래 상자가 이 연구가 메우려는 공백입니다. V_F는 플러터 속도입니다.");
}

// ================================================================== 3. objective
{
  const s = content("서론", "02  연구 목표 및 기여", "외형은 고정하고, 날개 박스의 레이아웃과 두께를 함께 생성한다");
  rrect(s, 0.6, 1.62, 12.13, 1.2, HEX.dk2, null);
  tx(s, paras([
    "MUAV 날개에서 만든 **가상 날개**의 외형(OML)·조종면·힌지축을 고정한 채, 내부 날개 박스(리브·스파 레이아웃 + 복합재 적층 두께)를 생성형 모델로 설계하여",
    "**공탄성·강도 제약 하에서 구조 질량을 최소화**한다.  제약의 종류와 한계값은 추후 결정.",
  ], { fontSize: 15.5, color: "FFFFFF" }), { x: 0.95, y: 1.62, w: 11.5, h: 1.2, valign: "middle", lineSpacingMultiple: 1.15 });
  const items = [
    [KH.ai, "변위장을 학습하고, 제약은 정확한 식으로 계산", "MGN (MeshGraphNets 그래프 신경망)은 고유진동수 f, 모드형상 Φ (힌지 회전 포함), 트림 변위 u만 예측한다. 응력·좌굴·플러터·발산·돌풍·질량은 PyTorch에서 정확한 식으로 계산하여 제약 간 일관성과 기울기를 확보한다."],
    [KH.gen, "레이아웃까지 포함한 생성형 탐색", "리브 수·위치·각도, 스파 위치, 패널 영역별 적층 두께를 하나의 설계로 생성하고, 연속 변수는 기울기로 안내하며 이산 변수(리브 수)는 샘플링·선택으로 다룬다."],
    [KH.con, "동일 FE 예산에서 기존 방법과 비교", "파라메트릭 레이아웃 + 베이지안 최적화(내부 기울기 사이징)와 같은 FE 호출 수로 비교하고, 최종 후보는 FE + FLAAP으로 재검증한다."],
  ];
  items.forEach(([col, head, body], i) => {
    const y = 3.15 + i * 1.27;
    num(s, i + 1, 0.6, y + 0.02, col, 0.5);
    tx(s, head, { x: 1.35, y, w: 11.3, h: 0.4, fontSize: 16, bold: true, color: col, valign: "middle" });
    tx(s, runs(body, { fontSize: 13 }), { x: 1.35, y: y + 0.45, w: 11.3, h: 0.75, lineSpacingMultiple: 1.1 });
  });
  s.addNotes("기여 1이 핵심입니다. 스칼라를 직접 배우지 않고 모드와 변위장을 배운 뒤 제약은 정확한 식으로 계산합니다. 제약의 종류와 한계값(필요 속도, 하중 케이스, 허용치)은 아직 정하지 않았으며 협의 후 결정합니다. FLAAP은 사내 공탄성 해석 프로그램입니다.");
}

// ================================================================== 4. imaginary wing
pres.addSection({ title: "문제 정의" });
{
  const s = content("문제 정의", "03  해석 대상", "가상 날개: MUAV (M201A) 오른쪽 날개만 떼어 뿌리를 고정한 모델");
  fit(s, "model_plan.png", 0.6, 1.42, 12.13, 3.35, "center", "middle", "Imaginary wing plan view: wing box shells, control surfaces 1-4, hinge line, four actuator rods, root clamp at BL 465, main landing gear mass, DLM aero panels");
  const stats = [["3,978", "절점"], ["4,391", "쉘 요소 (CQUAD4 4,298 · CTRIA3 93)"], ["229", "복합재 적층 속성 (PCOMP)"], ["4", "조종면 (공통 힌지축)"], ["354.1 kg", "FE 총질량, 연료 0 (MFDW)"]];
  stats.forEach(([v, l], i) => {
    const x = 0.6 + i * 2.45;
    tx(s, v, { x, y: 4.85, w: 2.3, h: 0.58, fontSize: 28, bold: true, color: K.navy });
    tx(s, l, { x, y: 5.43, w: 2.35, h: 0.32, fontSize: 11.5, color: K.muted });
  });
  hline(s, 0.6, 5.9, 12.13, "D5DBE1");
  tx(s, paras([
    "스팬 y = 0.465 – 12.651 m  ·  뿌리 BL 465 (y = 0.465 m) 절점 31개 6자유도 고정  ·  로드 (CROD) 1,905 · 보 (CBAR) 71  ·  공력: 원본 ZAERO 덱의 DLM 패널 10면",
    "**자료: 사내 MUAV M201A Nastran·ZAERO 모델 (MSC/ZAERO 라이선스 사내 자료, 외부 반출 금지).**  실제 기체 설계가 아닌 연구용 가상 날개이며, 원본과 다른 점은 다음 장에 적는다.",
  ], { fontSize: 12 }), { x: 0.6, y: 6.0, w: 12.1, h: 0.95, color: K.ink, paraSpaceAfter: 5 });
  s.addNotes("가상 날개는 MUAV M201A 전기체 모델에서 오른쪽 날개만 떼어낸 것입니다. 동체 쪽은 뿌리 BL 465 단면에서 6자유도 고정으로 대체했습니다. 조종면 4개는 모두 같은 힌지축(절점 690001 → 690012)을 씁니다. 빨간 선이 액추에이터 로드, 검은 삼각형이 주 착륙장치 질량, 점선이 DLM 공력 패널입니다.");
}

// ================================================================== 5. build rules
{
  const s = content("문제 정의", "03  모델 구성 규칙", "원본 덱에서 날개만 떼어내며 무엇을 유지·변경·제거했는가");
  const G = HEX.accent3, O = HEX.accent2, R = HEX.accent4;
  const rows = [
    [TH("구분"), TH("항목"), TH("처리")],
    [LB("유지", G), "날개 박스 쉘 (스킨·스파·리브), 로드·보, 조종면 1–4", "원본 그대로 (y ≥ 0.465 m), RBE2 40개 포함"],
    [LB("유지", G), "주 착륙장치 (MLG) 질량", "64.9 kg, 원래 절점 691001"],
    [LB("변경", O), "재료 밀도", "원본 RHO = 0 → 알루미늄 2,780, CFRP 1,600 kg/m³"],
    [LB("변경", O), "조종면 잠금 RBE2 (690405–690428)", "제거 → 조종면이 힌지축으로 회전"],
    [LB("변경", O), "액추에이터 로드 4개 (690301–690304)", "힌지 회전 30 Hz 기준으로 축강성 EA 재설정 (가정)"],
    [LB("변경", O), "질량 (CONM2 점질량)", "구조 = 밀도×체적, 나머지 = 비구조 질량 (NSM) + 연료"],
    [LB("제거", R), "뒷전 솔리드 충전재 (CHEXA·CPENTA, MAT9)", "RHO = 0. 쉘·로드·보 모델로 한정"],
    [LB("제거", R), "동체 안쪽 carry-through (y < 0.465 m), 동체 연결 60001·60002", "뿌리 6자유도 고정으로 대체"],
  ];
  s.addTable(rows, Object.assign({ x: 0.6, y: 1.5, w: 8.0, colW: [0.8, 3.55, 3.65], rowH: 0.42, objectName: nm("table") }, TS({ fontSize: 11 })));
  rrect(s, 8.85, 1.5, 3.88, 3.75, HEX.lt2, null);
  tx(s, "경계조건과 단위", { x: 9.05, y: 1.62, w: 3.5, h: 0.32, fontSize: 14, bold: true, color: K.navy });
  tx(s, paras(bul([
    "뿌리 BL 465 단면 절점 31개, 6자유도 고정",
    "원본 단위 mm·kg·N (PARAM WTMASS 0.001). FLAAP에는 길이 0.001, 질량 1000 배율로 입력",
    "공력: 원본 ZAERO 덱의 패널과 스플라인 절점 집합 사용, 대칭면 거울상 포함",
  ]), { fontSize: 11.5 }), { x: 9.05, y: 2.02, w: 3.5, h: 3.1, paraSpaceAfter: 6, lineSpacingMultiple: 1.05 });
  rrect(s, 0.6, 5.45, 12.13, 1.45, "F3EEF8", null);
  tx(s, "약어", { x: 0.85, y: 5.55, w: 1.5, h: 0.3, fontSize: 13, bold: true, color: "7B4F9E" });
  tx(s, paras([
    "**MFDW · LLDW · MTOW**: 원본 덱의 세 질량 조건 이름. 연료 0 / 74.6 / 400.2 kg (MTOW = 최대이륙중량)",
    "**NSM**: 비구조 질량 (non-structural mass)  ·  **MLG**: 주 착륙장치  ·  **CFRP**: 탄소섬유 강화 복합재  ·  **CONM2 / RBE2**: Nastran 점질량 / 강체 연결 카드",
    "**BL**: 기체 중심면에서의 가로 거리 (butt line, mm)  ·  **PCOMP**: Nastran 적층 복합재 속성  ·  **OML**: 외형 (outer mould line)",
  ], { fontSize: 11 }), { x: 0.85, y: 5.88, w: 11.7, h: 0.98, paraSpaceAfter: 3 });
  s.addNotes("원본 덱은 구조 밀도가 0이고 모든 질량이 CONM2 점질량으로 들어 있습니다. 가상 날개에서는 구조 질량을 밀도×체적으로 만들고, 원본 질량과의 차이를 비구조 질량으로 넣습니다. 조종면 잠금 RBE2를 지우면 조종면은 액추에이터 로드로만 힌지 회전이 구속됩니다. 뒷전 솔리드는 밀도가 0인 충전재로, 이 모델에서는 쉘·로드·보만 남겼습니다.");
}

// ================================================================== 6. mass method
{
  const s = content("문제 정의", "03  질량 재구성 ① 방법", "구조는 밀도×체적, 나머지는 원본 질량과의 차이 (NSM)로 넣는다");
  eq(s, "eq_nsm", 0.6, 1.52, 0.62);
  fit(s, "strip_mass.png", 0.45, 2.2, 7.1, 4.75, "left", "top", "Per 1 m spanwise strip: structural mass from density x volume against the original MFDW CONM2 mass");
  tx(s, paras(bul([
    "원본 덱: 구조 밀도 0, 질량은 모두 CONM2 점질량 (자유 절점 MFDW 286.45 kg, MTOW 686.67 kg)",
    "**구조 질량** = 요소별 밀도×체적 (알루미늄 2,780, CFRP 1,600 kg/m³)",
    "**NSM** = 원본 MFDW CONM2 − 구조 질량. 날개 박스는 1 m 스팬 띠, 조종면은 면별로 계산하고, 띠 안에서는 원본 MFDW CONM2에 비례해 나눈다. 위치는 공간에 고정",
    "구조가 원본보다 무거운 띠는 NSM 0 → 총 1.34 kg 초과 (조종면 1: 0.106 kg)",
    "**연료** = MTOW − MFDW CONM2, 절점별 (400.22 kg). LLDW 연료 74.63 kg",
    "MLG 64.9 kg은 원래 점질량 그대로",
  ]), { fontSize: 12 }), { x: 7.8, y: 2.2, w: 4.93, h: 4.75, paraSpaceAfter: 7, lineSpacingMultiple: 1.05 });
  s.addNotes("j는 1 m 스팬 띠 또는 조종면 하나입니다. 원본 MFDW 질량은 구조와 장비가 섞인 값이므로, 그 띠의 구조 질량을 빼면 장비·배선 같은 비구조 질량이 남습니다. 설계가 바뀌어도 비구조 질량과 연료는 원본 좌표에 고정하고 구조 질량만 밀도×체적으로 다시 계산합니다.");
}

// ================================================================== 7. mass result
{
  const s = content("문제 정의", "03  질량 재구성 ② 결과", "재구성 질량은 원본과 자유 절점 기준 +1.34 kg (+0.18 %) 차이");
  fit(s, "mass_makeup.png", 0.45, 1.45, 6.9, 2.9, "left", "top", "Mass make-up of the three mass cases: structure, NSM, MLG, fuel");
  const rows = [
    [TH("구성"), TH("질량 [kg]"), TH("내역")],
    [LB("구조 (밀도×체적)", HEX.accent1), "236.71", "날개 박스 219.74 (뿌리 고정 절점 1.41 포함) · 조종면 1–4: 4.75 / 5.38 / 3.53 / 3.31"],
    [LB("NSM", HEX.accent2), "52.49", "날개 박스 43.70 · 조종면 1–4: 0 / 2.86 / 1.58 / 4.35"],
    [LB("MLG"), "64.90", "원래 절점 691001"],
    [LB("연료"), "0 / 74.63 / 400.22", "MFDW / LLDW / MTOW"],
    [LB("FE 총질량"), LB("354.10 / 428.74 / 754.32"), "MFDW / LLDW / MTOW"],
  ];
  s.addTable(rows, Object.assign({ x: 7.55, y: 1.5, w: 5.18, colW: [1.35, 1.25, 2.58], rowH: 0.5, objectName: nm("table") }, TS({ fontSize: 10.5 })));
  hline(s, 0.6, 4.55, 12.13, "D5DBE1");
  tx(s, "원본 덱과의 비교 (MTOW)", { x: 0.6, y: 4.68, w: 6, h: 0.32, fontSize: 14, bold: true, color: K.ai });
  const cmp = [
    [TH(""), TH("원본 덱"), TH("가상 날개"), TH("차이")],
    ["자유 절점 질량", "751.57", "752.91", "+1.34 (NSM 0 띠의 초과분)"],
    ["고정 절점 질량", "10.23", "1.41", "동적 해석에 기여하지 않음"],
    [LB("FE 총질량"), LB("761.80"), LB("754.32"), "—"],
  ];
  s.addTable(cmp, Object.assign({ x: 0.6, y: 5.08, w: 7.0, colW: [1.7, 1.3, 1.3, 2.7], rowH: 0.36, objectName: nm("table") }, TS({ fontSize: 11 })));
  rrect(s, 7.85, 4.68, 4.88, 2.2, HEX.lt2, null);
  tx(s, paras(bul([
    "원본 덱은 조종면이 잠겨 있고 구조 밀도가 0 (질량은 MTOW CONM2 + MLG)",
    "가상 날개의 질량 분포는 원본과 거의 같고, 바뀐 것은 **구조 질량이 요소에 실렸다**는 점: 두께가 바뀌면 질량도 바뀐다",
  ]), { fontSize: 11.5 }), { x: 8.05, y: 4.82, w: 4.5, h: 1.95, paraSpaceAfter: 6, lineSpacingMultiple: 1.05 });
  s.addNotes("단위 kg. 자유 절점은 뿌리 고정 절점을 뺀 나머지입니다. 원본 덱의 CONM2 중 10.23 kg이 뿌리 고정 절점에 있고, 재구성 모델은 고정 절점에 구조 질량 1.41 kg만 있습니다. 고정 절점의 질량은 모드·플러터 해석에 들어가지 않습니다.");
}

// ================================================================== 8. hinge stiffness
{
  const s = content("문제 정의", "03  조종면 힌지 강성 (가정)", "액추에이터 로드 축강성을 힌지 회전 30 Hz 기준으로 정했다");
  eq(s, "eq_hinge", 0.6, 1.52, 0.72);
  tx(s, "I_{h}: 조종면 (구조 + NSM)의 힌지축 관성모멘트,  L: 로드 길이,  a: 힌지축에서 로드까지의 팔 길이", { x: 0.6, y: 1.98, w: 12.1, h: 0.3, fontSize: 11, color: K.muted });
  const A = [
    ["1", "0.2199", "7,812", "353,983", "487", "103.7", "798,803", "303"],
    ["2", "0.3414", "12,130", "213,297", "351", "141.2", "2.06 × 10⁶", "391"],
    ["3", "0.1501", "5,332", "116,539", "398", "134.9", "1.66 × 10⁶", "529"],
    ["4", "0.1599", "5,683", "147,459", "450", "131.7", "1.39 × 10⁶", "470"],
  ];
  const rows = [[TH("조종면"), TH("I_h [kg·m²]"), TH("k_θ [N·m/rad]"), TH("EA [N]"), TH("L [mm]"), TH("a [mm]"), TH("원본 k_θ"), TH("원본 f [Hz]")]].concat(A);
  s.addTable(rows, Object.assign({ x: 0.6, y: 2.4, w: 7.6, colW: [0.8, 1.05, 1.15, 1.0, 0.8, 0.8, 1.1, 0.9], rowH: 0.36, objectName: nm("table") }, TS({ fontSize: 11, align: "center" })));
  tx(s, "원본 k_θ, f: 원본 액추에이터 로드 강성으로 계산한 힌지 회전 강성과 진동수", { x: 0.6, y: 4.3, w: 7.6, h: 0.28, fontSize: 10, color: K.muted });
  rrect(s, 8.45, 2.4, 4.28, 2.15, HEX.lt2, null);
  tx(s, "왜 다시 정했나", { x: 8.65, y: 2.5, w: 3.9, h: 0.3, fontSize: 13.5, bold: true, color: K.ai });
  tx(s, paras(bul([
    "원본은 잠금 RBE2를 지워도 로드가 매우 강해 힌지 회전이 303–529 Hz → 사실상 잠김",
    "실제 서보·액추에이터 강성 자료가 없다 → f_{h}를 **공칭값**으로 정하고 민감도로 확인한다",
  ]), { fontSize: 11.5 }), { x: 8.65, y: 2.88, w: 3.95, h: 1.6, paraSpaceAfter: 5 });
  hline(s, 0.6, 4.75, 12.13, "D5DBE1");
  const st = [["19.9 – 26.2 Hz", "날개 박스를 강체로 둔 FE의 조종면 모드 (5개): 19.88 / 23.41 / 23.57 / 25.11 / 26.24"], ["30 Hz", "공칭 목표값 f_{h}. 결합·조종면 유연성으로 실제 모드는 더 낮다"]];
  st.forEach(([v, l], i) => {
    const y = 4.9 + i * 0.72;
    tx(s, v, { x: 0.6, y, w: 2.9, h: 0.6, fontSize: 24, bold: true, color: K.navy, valign: "middle" });
    tx(s, runs(l, { fontSize: 11.5 }), { x: 3.55, y, w: 4.6, h: 0.6, valign: "middle" });
  });
  rrect(s, 8.45, 4.9, 4.28, 1.95, "FBEFEC", null);
  tx(s, "공칭값 30 Hz의 근거와 한계", { x: 8.65, y: 5.0, w: 3.9, h: 0.3, fontSize: 13.5, bold: true, color: K.con });
  tx(s, paras([
    "기체에 통용되는 단일 값은 없다. 공개 자료는 조종면 회전 15–30 Hz를 매개변수 사례로, 트림탭 액추에이터는 50 Hz 이상을 목표로 든다. **30 Hz를 공칭값, 50 Hz와 잠금을 민감도로 둔다.** 실제 서보 강성은 확인이 필요하다",
  ], { fontSize: 11 }), { x: 8.65, y: 5.36, w: 3.95, h: 1.45, lineSpacingMultiple: 1.03 });
  s.addNotes("k_θ는 힌지 회전 강성입니다. 로드 축강성 EA를 팔 길이 a에서 회전 강성으로 바꾸면 k_θ = EA a² / L이므로 EA = k_θ L / a²로 로드 강성을 정했습니다. 원본 로드는 힌지 회전이 300–530 Hz로 사실상 잠금과 같았습니다. 공개 자료는 조종면 회전 진동수를 설계별로 날개 모드와 분리해 정한다고 하며 (FAA AC 23.629-1B: 제어계 강성, 힌지선 관성, 연결 강성이 정함), 1965년 보고서(DTIC AD0633021)는 15, 20, 30 cps를 매개변수 사례로, 트림탭 액추에이터는 50 cps 이상으로 적었습니다. 오래된 자료이고 UAV 전용이 아니므로 하나의 대표값으로 쓰지 않고, 30 Hz를 공칭값으로 두되 50 Hz와 잠금을 민감도로 같이 계산합니다. 30 Hz는 날개 박스 저차 모드(3–12 Hz)보다 충분히 위입니다.");
}

// ================================================================== 9. modes before / after
pres.addSection({ title: "기준 형상 해석" });
{
  const s = content("기준 형상 해석", "04  모드 해석 ① 변경 전후", "잠금을 풀면 19–26 Hz 대역에 조종면 회전 모드가 모인다");
  fit(s, "mode_hist.png", 0.45, 1.42, 6.4, 4.1, "left", "top", "Histogram of natural frequencies, first 20 modes: original deck (control surfaces locked) against imaginary wing, box-dominated and control-surface-dominated modes");
  const F = {
    base: [[2.70, .08], [8.26, .07], [8.51, .07], [20.16, .03], [23.85, .07], [27.43, .15], [35.76, .09], [40.80, .81], [46.02, .52], [54.37, .07], [55.27, .11], [62.08, .79]],
    mtow: [[2.68, .08], [7.92, .08], [8.35, .07], [18.94, .64], [19.85, .24], [22.10, .31], [23.96, .71], [24.20, .37], [24.85, .86], [25.63, .67], [34.87, .26], [35.42, .44]],
    mfdw: [[3.25, .12], [9.58, .12], [11.53, .05], [19.56, .89], [22.02, .69], [23.84, .78], [24.78, .93], [25.65, .89], [28.53, .10], [33.24, .05], [36.04, .98], [44.12, .27]],
  };
  const fc = ([f, sh]) => ({ text: f.toFixed(2), options: sh >= 0.5 ? { bold: true, color: HEX.accent2 } : {} });
  const rows = [[TH("모드"), TH("원본 덱 MTOW (잠금)"), TH("가상 날개 MTOW"), TH("가상 날개 MFDW")]];
  for (let j = 0; j < 12; j++) rows.push([String(j + 1), fc(F.base[j]), fc(F.mtow[j]), fc(F.mfdw[j])]);
  s.addTable(rows, Object.assign({ x: 7.1, y: 1.45, w: 5.63, colW: [0.7, 1.75, 1.59, 1.59], rowH: 0.3, objectName: nm("table") }, TS({ fontSize: 10.5, align: "center" })));
  tx(s, "단위 Hz. 주황 굵은 글씨: 한 조종면이 모드 운동에너지의 50 % 이상", { x: 7.1, y: 5.45, w: 5.63, h: 0.3, fontSize: 10, color: K.muted });
  rrect(s, 0.6, 5.85, 12.13, 1.02, HEX.lt2, null);
  tx(s, paras(bul([
    "날개 박스 저차 모드는 거의 그대로 (MTOW 1차 굽힘 2.70 → 2.68 Hz). 연료가 없는 MFDW에서는 3.25 Hz로 올라간다",
    "원본의 조종면 모드 (40.8 Hz 이상)가 잠금 해제와 힌지 30 Hz 가정으로 19–26 Hz로 내려와, 날개 박스 2·3차 모드 근처에 모인다",
  ]), { fontSize: 12 }), { x: 0.85, y: 5.93, w: 11.7, h: 0.9, paraSpaceAfter: 3 });
  s.addNotes("원본 덱은 조종면이 RBE2로 잠겨 있고 구조 밀도가 0이며 MTOW 점질량을 씁니다. 가상 날개의 MTOW와 비교하면 날개 박스 모드는 거의 같고, 조종면 모드만 크게 내려왔습니다. 운동에너지 비율은 각 모드에서 조종면 절점의 운동에너지를 전체로 나눈 값입니다.");
}

// ================================================================== 10. mode shapes
{
  const s = content("기준 형상 해석", "04  모드 해석 ② 모드형상 (MFDW)", "1·3차 수직 굽힘, 면내 굽힘, 그리고 굽힘 + 조종면 회전");
  fit(s, "modes_plan.png", 0.45, 1.42, 6.8, 5.55, "left", "top", "Plan-view mode shapes of the imaginary wing (MFDW), modes 1, 2, 3 and 9, colored by normalised vertical displacement");
  const rows = [
    [TH("모드"), TH("Hz"), TH("형태")],
    ["1", "3.25", "1차 수직 굽힘"],
    ["2", "9.58", cell("면내 (x 방향) 굽힘. 수직 변위 작음")],
    ["3", "11.53", "2차 수직 굽힘"],
    ["4–8", "19.6 – 25.7", "조종면 회전 지배 (운동에너지 69–93 %)"],
    [LB("9", HEX.accent4), LB("28.53", HEX.accent4), "3차 굽힘 + 조종면 회전"],
    ["10", "33.24", "면내 굽힘 2차"],
    ["11", "36.04", "조종면 회전 지배 (98 %)"],
  ];
  s.addTable(rows, Object.assign({ x: 7.45, y: 1.5, w: 5.28, colW: [0.7, 1.2, 3.38], rowH: 0.36, objectName: nm("table") }, TS({ fontSize: 11 })));
  rrect(s, 7.45, 4.6, 5.28, 2.28, "FBEFEC", null);
  tx(s, "플러터와의 연결", { x: 7.65, y: 4.7, w: 4.9, h: 0.3, fontSize: 13.5, bold: true, color: K.con });
  tx(s, paras(bul([
    "구조 감쇠 0, s = 1: **모드 9 가지**가 첫 플러터 (다음 장)",
    "구조를 가볍게 하면 **모드 2 (면내 굽힘) 가지**가 감쇠 0에서 먼저 불안정해진다 (슬라이드 12)",
  ]), { fontSize: 11.5 }), { x: 7.65, y: 5.08, w: 4.95, h: 1.75, paraSpaceAfter: 6, lineSpacingMultiple: 1.05 });
  s.addNotes("색은 정규화한 수직 변위 u_z입니다. 모드 2는 시위 방향(x) 면내 굽힘이라 수직 변위가 작아 그림에서 색이 옅습니다. 가지 번호는 속도 0에서의 모드 번호입니다.");
}

// ================================================================== 11. flutter baseline
{
  const b0 = run("mfdw_s100", "M047", 0), b1 = run("mfdw_s100", "M030SL", 0);
  const c0 = run("mfdw_s100", "M047", 0.003), c1 = run("mfdw_s100", "M030SL", 0.003);
  const s = content("기준 형상 해석", "04  플러터·발산 진단 ① 기준 가상 날개",
    b0 ? `MFDW, 감쇠 0: 조종면 모드 ${b0.mode} 가지가 ${b0.VF.toFixed(0)} m/s에서 불안정` : "기준 가상 날개 플러터");
  fit(s, "vg_base.png", 0.45, 1.42, 6.3, 5.55, "left", "top", "V-g and V-f diagram of the imaginary wing, MFDW, M 0.468, density 0.3805, zero structural damping");
  const rows = [
    [TH("항목"), TH("고고도"), TH("해면")],
    ["마하수, 밀도", "M 0.468, ρ 0.3805 kg/m³ (약 10.7 km)", "M 0.30, ρ 1.225 kg/m³"],
    [cell("V_{F}, 감쇠 0 [m/s]"), vfText(b0), vfText(b1)],
    [cell("V_{F}, 감쇠 ζ 0.003 [m/s]"), vfText(c0), vfText(c1)],
    [cell("발산 V_{D} [m/s]"), vdText(b0), vdText(b1)],
  ];
  s.addTable(rows, Object.assign({ x: 7.0, y: 1.5, w: 5.73, colW: [1.55, 2.2, 1.98], rowH: 0.48, objectName: nm("table") }, TS({ fontSize: 10.5 })));
  tx(s, "속도는 모두 진대기속도. FLAAP DLM + p-k, 모드 24개, 기준 반시위 0.669 m, k ≤ 2.5, V = 20 – 400 m/s. 감쇠 ζ: 모드 감쇠비 (임계 감쇠 대비).",
    { x: 7.0, y: 4.0, w: 5.73, h: 0.62, fontSize: 10, color: K.muted });
  rrect(s, 7.0, 4.75, 5.73, 2.1, "FBEFEC", null);
  tx(s, "필요 속도 V_{req}: 추후 결정", { x: 7.2, y: 4.85, w: 5.3, h: 0.34, fontSize: 14, bold: true, color: K.con });
  tx(s, paras(bul([
    "비행 영역과 필요 속도가 정해지지 않아 **여유는 판정하지 않는다.** 이 결과는 진단용이다",
    "첫 불안정은 조종면 회전이 섞인 가지이므로, 힌지 강성 가정 (30 Hz)에 직접 의존한다",
  ]), { fontSize: 11.5 }), { x: 7.2, y: 5.25, w: 5.35, h: 1.55, paraSpaceAfter: 5, lineSpacingMultiple: 1.05 });
  s.addNotes("고고도 조건은 M 0.468, 밀도 0.3805 kg/m³ (약 10.7 km), 해면 조건은 M 0.30, 1.225 kg/m³입니다. 표의 괄호는 플러터 진동수와 가지 번호입니다. 공력은 대칭면 거울상을 포함한 DLM입니다. 비행 영역이 아직 정해지지 않았으므로 이 속도가 충분한지는 말하지 않습니다.");
}

// ================================================================== 12. mass reduction
{
  const s = content("기준 형상 해석", "04  플러터·발산 진단 ② 구조를 가볍게 하면", "구조 배율 s를 줄이면 플러터·발산 속도가 함께 떨어진다");
  fit(s, "vf_scale.png", 0.45, 1.42, 8.6, 3.15, "left", "top", "First flutter speed against structural scale s, MFDW and MTOW, damping 0 and 0.003, high-altitude and sea-level conditions");
  rrect(s, 9.25, 1.45, 3.48, 3.1, HEX.lt2, null);
  tx(s, "s의 뜻 (근사)", { x: 9.45, y: 1.55, w: 3.1, h: 0.3, fontSize: 13, bold: true, color: K.navy });
  tx(s, paras(bul([
    "모든 구조 요소의 탄성계수와 밀도에 같은 배율 s",
    "막 두께를 균일하게 줄인 것에 해당. 굽힘 강성 ∝ t³ 효과와 레이아웃 변화는 없다",
    "NSM·연료·MLG·액추에이터는 그대로",
  ]), { fontSize: 11 }), { x: 9.45, y: 1.92, w: 3.15, h: 2.55, paraSpaceAfter: 5 });
  const S = [1.0, 0.7, 0.5, 0.35, 0.25];
  const rows = [[TH("s"), TH("MFDW 총질량 [kg]"), TH("고고도, 감쇠 0"), TH("고고도, ζ 0.003"), TH("해면, 감쇠 0"), TH("해면, ζ 0.003"), TH("V_D 고고도 / 해면")]];
  S.forEach((sc) => {
    const t = `mfdw_s${String(Math.round(sc * 100)).padStart(3, "0")}`;
    const a = run(t, "M047", 0), b = run(t, "M047", 0.003), c = run(t, "M030SL", 0), d = run(t, "M030SL", 0.003);
    rows.push([sc.toFixed(2), (M_NSM + M_MLG + M_STRUCT * sc).toFixed(1), vfCell(a), vfCell(b), vfCell(c), vfCell(d), `${vdText(a)} / ${vdText(c)}`]);
  });
  s.addTable(rows, Object.assign({ x: 0.6, y: 4.7, w: 12.13, colW: [0.55, 1.45, 2.05, 2.05, 2.05, 2.05, 1.93], rowH: 0.3, objectName: nm("table") }, TS({ fontSize: 10, align: "center" })));
  tx(s, "V_F [m/s, 진대기속도] (플러터 진동수, 가지 번호). 빨간 글씨: 모드 2 (면내 굽힘) 가지. *: 약한 교차. MTOW 결과는 그림.", { x: 0.6, y: 6.62, w: 12.13, h: 0.3, fontSize: 10, color: K.muted });
  s.addNotes("구조 감쇠가 0이면 s가 작아질 때 면내 굽힘 가지(모드 2; MFDW 7.4–9.6 Hz, MTOW 5.1–7.9 Hz)가 먼저 불안정해집니다. 구조 감쇠 ζ = 0.003 (0.3 %, 가정값)을 주면 이 가지는 대부분 첫 불안정에서 빠지고 조종면·힌지 가지가 첫 불안정이 됩니다. 남는 경우는 MFDW s 0.25 해면(모드 2, 69.8 m/s)입니다. MTOW 고고도에서 s 0.7의 V_F가 높은 것(196 m/s)은 임계 가지가 바뀌기 때문입니다 (가지 12, 28 Hz). 그림의 빈 표식은 감쇠가 0을 아주 조금만 넘는 약한 교차이며 ζ 0.003에서는 없습니다. 0.3 %는 문헌에서 표준값으로 확인한 값이 아니라 정한 가정이므로, 플러터 속도가 감쇠에 민감하다는 점을 같이 봐야 합니다. 발산 속도는 s와 함께 떨어집니다 (MFDW 고고도 483 → 170 m/s). s는 질량 감소의 대용 변수일 뿐 실제 설계 변경이 아닙니다.");
}

// ================================================================== 13. hinge stiffness comparison
{
  const s = content("기준 형상 해석", "04  플러터·발산 진단 ③ 힌지 강성과 연료", "첫 플러터는 힌지 강성 가정에 달려 있다 (s = 1)");
  const H = [["f30", "30 Hz (공칭)"], ["f50", "50 Hz"], ["lock", "잠금 (원본 RBE2)"]];
  const rows = [[TH("질량 조건"), TH("힌지"), TH("고고도, 감쇠 0"), TH("고고도, ζ 0.003"), TH("해면, 감쇠 0"), TH("해면, ζ 0.003"), TH("V_D 고고도 / 해면")]];
  const add = (w, wl, h, hl) => {
    const t = `${w}_s100${h === "f30" ? "" : "_" + h}`;
    const a = run(t, "M047", 0), b = run(t, "M047", 0.003), c = run(t, "M030SL", 0), d = run(t, "M030SL", 0.003);
    rows.push([LB(wl), hl, vfCell(a), vfCell(b), vfCell(c), vfCell(d), `${vdText(a)} / ${vdText(c)}`]);
  };
  H.forEach(([h, hl]) => add("mfdw", "MFDW", h, hl));
  H.forEach(([h, hl]) => add("mtow", "MTOW", h, hl));
  add("lldw", "LLDW", "f30", H[0][1]);
  s.addTable(rows, Object.assign({ x: 0.6, y: 1.5, w: 12.13, colW: [1.0, 1.55, 2.0, 2.0, 2.0, 2.0, 1.58], rowH: 0.38, objectName: nm("table") }, TS({ fontSize: 10.5, align: "center" })));
  tx(s, "V_F [m/s, 진대기속도] (플러터 진동수, 가지 번호). 가지 번호: 각 경우 속도 0의 모드 번호. 0 Hz 정적 불안정은 V_D 열에. *: 약한 교차 (g가 0을 아주 조금 넘음).", { x: 0.6, y: 4.68, w: 12.13, h: 0.3, fontSize: 10, color: K.muted });
  rrect(s, 0.6, 5.1, 12.13, 1.78, HEX.lt2, null);
  tx(s, "읽는 법", { x: 0.85, y: 5.2, w: 3, h: 0.3, fontSize: 13.5, bold: true, color: K.ai });
  tx(s, paras(bul(IW_NOTES_13)), { x: 0.85, y: 5.55, w: 11.7, h: 1.28, fontSize: 12, paraSpaceAfter: 4, lineSpacingMultiple: 1.05 });
  s.addNotes("힌지 강성을 30 Hz, 50 Hz 기준으로 바꾸거나 원본처럼 잠갔을 때 첫 플러터가 어떻게 바뀌는지 봅니다. 30 Hz는 일반 자료 범위(15–30 Hz 사례, 트림탭 50 Hz 이상 목표)를 바탕으로 한 공칭값입니다. 잠금 경우 FLAAP가 보고하는 0 Hz 정적 불안정(고고도 358, 해면 206 m/s)은 V_D 열에 적었고, 표의 V_F는 그 뒤의 첫 진동 플러터입니다. 실제 액추에이터 강성이 정해지면 그 값 하나로 다시 계산합니다.");
}

// ================================================================== 14. design variables
pres.addSection({ title: "설계 문제" });
{
  const s = content("설계 문제", "05  설계변수", "설계변수: 리브·스파 레이아웃과 적층 두께 (범위는 추후 결정)");
  const rows = [
    [TH("구분"), TH("변수"), TH("범위")],
    [{ text: "레이아웃", options: { rowspan: 3, bold: true, color: HEX.accent3 } }, cell("리브 수 N_{r}"), tbd()],
    [cell("리브 위치·각도 θ_{i}"), tbd()],
    [cell("스파 위치 (x/c 제어점)"), tbd()],
    [{ text: "사이징", options: { rowspan: 3, bold: true, color: HEX.accent1 } }, cell("스킨 적층 두께 t (패널 영역별)"), tbd()],
    ["스파 웹·리브 두께", tbd()],
    ["적층 각·순서 (PCOMP)", tbd("원본 유지 여부")],
  ];
  s.addTable(rows, Object.assign({ x: 0.6, y: 1.5, w: 7.1, colW: [1.2, 3.4, 2.5], rowH: 0.46, objectName: nm("table") }, TB(), { fontSize: 12.5 }));
  fit(s, "model_plan.png", 0.6, 4.95, 7.1, 1.95, "left", "middle", "Imaginary wing plan view");
  rrect(s, 7.95, 1.5, 4.78, 2.95, HEX.lt2, null);
  tag(s, "고정 (설계 대상 아님)", 8.15, 1.63, 2.2, K.tool);
  tx(s, paras(bul([
    "외형 (OML)과 DLM 공력 패널",
    "조종면 1–4 형상, 힌지축 (690001 → 690012), 액추에이터 장착점",
    "액추에이터 강성 (결정 후 고정)",
    "뿌리 고정 BL 465",
  ]), { fontSize: 12 }), { x: 8.15, y: 2.08, w: 4.4, h: 2.3, paraSpaceAfter: 5 });
  rrect(s, 7.95, 4.6, 4.78, 2.28, "F3EEF8", null);
  tag(s, "레이아웃이 바뀔 때 질량", 8.15, 4.73, 2.4, "7B4F9E");
  tx(s, paras(bul([
    "구조 질량: 새 요소의 밀도×체적",
    "NSM·연료·MLG: 원본 좌표에 고정하고 새 구조 절점에 다시 연결 (연결 방식은 리메셔와 함께 구현 예정)",
  ]), { fontSize: 12 }), { x: 8.15, y: 5.18, w: 4.4, h: 1.65, paraSpaceAfter: 5 });
  s.addNotes("변수의 종류만 정했고, 범위와 이산화(패널 영역 나누는 법, 적층 두께 단위)는 추후 결정합니다. 조종면과 힌지축은 외형과 함께 고정하므로 조종면 모드의 특성은 액추에이터 강성이 정해지면 크게 바뀌지 않습니다.");
}

// ================================================================== 15. optimisation problem
{
  const s = content("설계 문제", "05  최적화 문제", "목적함수는 정했고, 제약의 한계값과 조건은 추후 결정");
  eq(s, "eq_opt", 0.6, 1.5, 0.8);
  const L = (t, c) => ({ text: t, options: { bold: true, color: c } });
  const rows = [
    [TH("제약"), TH("형태"), TH("한계값 · 조건"), TH("계산 경로")],
    [L("플러터", HEX.accent4), cell("g(V) < 0,  V ≤ V_{req}, 질량 조건 MFDW·LLDW·MTOW, 구조 감쇠 ζ = 0.003 (가정)"), tbd("V_req, 마하·고도"), "MGN f, Φ → DLM → p-k"],
    [L("발산", HEX.accent4), cell("q_{D} > q_{req}"), tbd("q_req"), cell("f, Φ → Q_{hh}(0) 고유값")],
    [L("강도", HEX.accent4), cell("KS(적층 파손지수) ≤ 1"), tbd("하중 케이스, 파손 기준, 허용치"), cell("트림 변위 u_{n} → 적층 응력")],
    [L("좌굴", HEX.accent4), cell("KS(N / N_{cr}) ≤ 1"), tbd("패널 정의"), cell("u_{n} → 패널 하중")],
    [L("돌풍", HEX.accent4), "1-cos 이산 돌풍", tbd("돌풍 속도, 길이 H"), cell("u_{1g} + 모드 중첩")],
    [L("조종면 효율", HEX.accent5), "역전 속도 > V_req (후보)", tbd("포함 여부"), "정적 공탄성"],
    [L("목적함수", HEX.accent1), "구조 질량 m 최소화", "NSM·연료·MLG 고정", cell("정확식 Σ ρ_{e} t_{e} A_{e}")],
  ];
  s.addTable(rows, Object.assign({ x: 0.6, y: 2.12, w: 12.13, colW: [1.45, 4.0, 3.68, 3.0], rowH: 0.42, objectName: nm("table") }, TB(), { fontSize: 11.5 }));
  rrect(s, 0.6, 5.72, 12.13, 1.15, "FBEFEC", null);
  tx(s, paras([
    "**한계값과 하중 조건은 협의 후 결정한다.** 슬라이드 11–13의 플러터 결과는 진단용이며 여유 판정이 아니다.",
    "진단에서 나온 결정 항목: 필요 속도 V_{req}, 액추에이터 강성 (힌지 f_{h}). 구조 감쇠는 ζ = 0.003 (0.3 %)으로 가정한다.",
  ], { fontSize: 13 }), { x: 0.85, y: 5.72, w: 11.7, h: 1.15, valign: "middle", paraSpaceAfter: 4, lineSpacingMultiple: 1.1 });
  s.addNotes("KS는 Kreisselmeier–Steinhauser 집계 함수로, 여러 제약 값을 미분 가능한 하나의 최대값 근사로 묶습니다. 조종면 효율(역전)은 가상 날개에 조종면이 있으므로 후보로 적었고, 넣을지는 추후 결정합니다. 트림 변위 u_n은 하중 케이스별 정적 공탄성 평형 상태의 절점 변위입니다.");
}

// ================================================================== 16. framework
pres.addSection({ title: "제안 방법" });
{
  const s = content("제안 방법", "06  제안 프레임워크", "생성형 모델 · MGN 대리모델 · 정확 미분 물리의 닫힌 설계 루프");
  fit(s, "framework_iw.png", 0.6, 1.42, 12.13, 5.58, "center", "top", "Framework: generative model, remesher, MeshGraphNets surrogate, exact differentiable physics and optimisation online; data generation, training and verification offline");
  s.addNotes("위쪽이 온라인 설계 루프, 아래쪽이 오프라인 데이터 생성·학습·검증입니다. 빨간 점선이 제약 기울기로 생성 모델을 안내하는 경로입니다. 그림의 TBD는 추후 결정 항목입니다.");
}

// ================================================================== 17. MGN I/O
{
  const s = content("제안 방법", "06  MGN 대리모델 입출력", "MGN은 스칼라가 아니라 모드와 변위장을 예측한다");
  const cy = 1.6, ch = 3.25;
  rrect(s, 0.6, cy, 4.0, ch, null, HEX.accent5);
  tag(s, "입력: 구조 그래프 G", 0.85, cy + 0.2, 2.3, K.tool);
  tx(s, paras([
    "**노드**  좌표, 부재 유형 (스킨·스파·리브·조종면), 뿌리 고정, NSM·연료·MLG 질량, 힌지·액추에이터 연결",
    "**요소 / 엣지**  적층 두께 t, 적층 각, 상대 위치 벡터",
    "**전역**  질량 조건 (MFDW · LLDW · MTOW)",
  ], { fontSize: 12 }), { x: 0.85, y: cy + 0.65, w: 3.55, h: ch - 0.85, paraSpaceAfter: 7, lineSpacingMultiple: 1.08 });
  tx(s, "비정상 공력은 입력도 출력도 아니다: 외형이 고정이라 설계와 무관하므로 한 번만 정확히 계산한다", { x: 0.85, y: cy + ch - 0.85, w: 3.55, h: 0.75, fontSize: 10.5, color: K.muted, valign: "bottom" });
  arrowR(s, 4.7, cy + ch / 2, 0.5);
  rrect(s, 5.3, cy, 2.75, ch, "FDF4E8", HEX.accent2);
  tx(s, "MeshGraphNets", { x: 5.3, y: cy + 0.25, w: 2.75, h: 0.4, fontSize: 16, bold: true, color: K.ai, align: "center" });
  tx(s, paras(["인코더", "메시지 전달 × L", "디코더 (노드별)"], { fontSize: 12.5, align: "center" }), { x: 5.3, y: cy + 0.9, w: 2.75, h: 1.2, paraSpaceAfter: 6 });
  tx(s, "[3]", { x: 5.3, y: cy + ch - 0.45, w: 2.75, h: 0.3, fontSize: 10, color: K.muted, align: "center" });
  arrowR(s, 8.15, cy + ch / 2, 0.5);
  rrect(s, 8.75, cy, 3.98, ch, null, HEX.accent2);
  tag(s, "출력", 9.0, cy + 0.2, 1.0, K.ai);
  tx(s, paras([
    "**f_{1} … f_{n}**  고유진동수 (조종면 모드 포함, n ≈ 24)",
    "**Φ_{1} … Φ_{n}**  모드형상 (6자유도, 힌지 회전 포함)",
    "**u_{n}**  트림 변위 (하중 케이스 추후 결정)",
  ], { fontSize: 12 }), { x: 9.0, y: cy + 0.65, w: 3.55, h: 1.65, paraSpaceAfter: 7, lineSpacingMultiple: 1.08 });
  fit(s, "fw_mode1.png", 9.0, cy + 2.4, 3.55, 0.75, "center", "middle", "Example mode shape output");
  tx(s, "학습 손실", { x: 0.6, y: 5.07, w: 3, h: 0.32, fontSize: 14, bold: true, color: K.navy });
  eq(s, "eq_loss", 0.6, 5.45, 0.62);
  tx(s, "변형률 항 B(û − u)로 응력 민감 성분 강조, 모드는 MAC (모드 일치도)로 정렬 후 비교", { x: 0.6, y: 6.1, w: 6.6, h: 0.6, fontSize: 11, color: K.muted });
  rrect(s, 7.45, 5.0, 5.28, 1.85, HEX.lt2, null);
  tx(s, "왜 변위를 배우는가", { x: 7.7, y: 5.12, w: 4.8, h: 0.32, fontSize: 14, bold: true, color: K.ai });
  tx(s, paras(bul([
    "응력·좌굴·돌풍이 같은 u, Φ에서 계산되어 제약끼리 일관됨",
    "가지가 바뀌며 불연속한 V_{F}를 직접 회귀하지 않음 (p-k가 처리, 슬라이드 12)",
    "조종면 모드가 몰린 19–26 Hz 대역도 Φ로 그대로 표현",
  ]), { fontSize: 12 }), { x: 7.7, y: 5.5, w: 4.9, h: 1.3, paraSpaceAfter: 4 });
  s.addNotes("입력은 리메셔가 만든 그래프, 출력은 모드와 트림 변위입니다. 가상 날개에서는 구조를 가볍게 하면 첫 플러터 가지가 조종면 가지에서 면내 굽힘 가지로 바뀌어 V_F가 불연속하게 변하므로, V_F를 직접 회귀하지 않는 이유가 더 분명합니다.");
}

// ================================================================== 18. exact differentiable physics
{
  const s = content("제안 방법", "06  정확 미분 물리 계층", "예측된 f, Φ, u로부터 모든 제약을 정확한 식으로 계산한다");
  const rowsP = [
    [KH.calc, "응력 · 좌굴", ["eq_stress", "eq_stress_g"], "B_{e}: CQUAD4 변형률-변위 행렬,  T·Q: 적층 (PCOMP) 변환·강성,  FI: 적층 파손지수,  KS 집계 [6]"],
    [KH.con, "플러터 · 발산", ["eq_flutter", "eq_flutter_g"], "Q_{aa}(k): DLM 공력영향계수 [4], 외형 고정이므로 1회 계산 후 재사용,  G: 구조-공력 스플라인,  p-k [5]"],
    [KH.ai, "돌풍", ["eq_gust", "eq_gust_s"], "η_{i}(t): 모드 좌표 응답,  σ_{1g}: u_{1g}에서 계산한 1 g 기준 응력"],
    [KH.gen, "질량", ["eq_mass"], "근사 없는 정확식, 대리모델을 거치지 않음. NSM·연료·MLG는 고정값"],
  ];
  let y = 1.5;
  const hgt = [1.22, 1.38, 1.35, 0.8];
  rowsP.forEach(([col, lab, eqs, note], i) => {
    num(s, i + 1, 0.6, y + 0.02, col, 0.42);
    tx(s, lab, { x: 1.15, y, w: 2.1, h: 0.45, fontSize: 15, bold: true, color: col, valign: "middle" });
    let ey = y + 0.03;
    eqs.forEach((e) => { const r = eq(s, e, 3.35, ey, 0.66); ey += r.h + 0.1; });
    tx(s, runs(note, { fontSize: 11 }), { x: 3.35, y: ey + 0.02, w: 9.3, h: 0.3, color: K.muted });
    if (i < rowsP.length - 1) hline(s, 0.6, y + hgt[i] - 0.08, 12.13);
    y += hgt[i];
  });
  rrect(s, 0.6, 6.42, 12.13, 0.48, HEX.dk2, null);
  tx(s, "모든 연산이 미분 가능  →  ∂(m, g_{F}, g_{D}, g_{σ}, g_{b}, g_{G}) / ∂(t, 절점좌표)  →  생성 모델 안내", { x: 0.85, y: 6.42, w: 11.7, h: 0.48, fontSize: 13, bold: true, color: "FFFFFF", valign: "middle" });
  s.addNotes("공력 행렬은 외형이 고정이라 한 번만 계산합니다. 모드만 바뀌므로 일반화 공력 행렬은 행렬곱으로 즉시 갱신됩니다. 조종면이 외형의 일부이므로 힌지 회전도 같은 스플라인으로 공력 패널에 전달됩니다.");
}

// ================================================================== 19. optimisation loop
{
  const s = content("제안 방법", "06  최적화 루프와 검증", "생성 → 예측 → 정확 평가 → 기울기 안내, 최종 후보는 고충실도로 검증");
  const steps = [
    [KH.gen, "생성", "z → 설계 x\n리브 수: 다중 샘플"],
    [KH.tool, "리메싱", "x → 쉘 메쉬 (조종면·힌지 유지)\n→ 그래프 G"],
    [KH.ai, "예측", "MGN\n→ f, Φ, u_{n}"],
    [KH.calc, "정확 평가", "m, g_{j}와\n기울기 계산"],
    [KH.con, "안내 · 선택", "연속 변수: 기울기 안내\n이산 변수: 선택"],
  ];
  const w = 2.15, gap = 0.345, y = 1.8;
  steps.forEach(([col, head, body], i) => {
    const x = 0.6 + i * (w + gap);
    rrect(s, x, y, w, 2.05, null, col);
    num(s, i + 1, x + w / 2 - 0.22, y - 0.22, col, 0.44);
    tx(s, head, { x, y: y + 0.35, w, h: 0.4, fontSize: 16, bold: true, color: col, align: "center" });
    tx(s, paras(body.split("\n"), { fontSize: 12, align: "center" }), { x: x + 0.1, y: y + 0.85, w: w - 0.2, h: 1.1, paraSpaceAfter: 3 });
    if (i < steps.length - 1) arrowR(s, x + w + 0.04, y + 1.02, gap - 0.08);
  });
  const xa = 0.6 + w / 2, xb = 0.6 + 4 * (w + gap) + w / 2, yl = 4.15;
  s.addShape(pres.shapes.LINE, { x: xa, y: y + 2.05, w: 0, h: yl - y - 2.05, line: { color: HEX.accent4, width: 1.5, dashType: "dash", beginArrowType: "triangle" }, objectName: nm("loop") });
  s.addShape(pres.shapes.LINE, { x: xa, y: yl, w: xb - xa, h: 0, line: { color: HEX.accent4, width: 1.5, dashType: "dash" }, objectName: nm("loop") });
  s.addShape(pres.shapes.LINE, { x: xb, y: y + 2.05, w: 0, h: yl - y - 2.05, line: { color: HEX.accent4, width: 1.5, dashType: "dash" }, objectName: nm("loop") });
  tx(s, "수렴까지 반복", { x: 5.4, y: yl + 0.05, w: 2.5, h: 0.3, fontSize: 11, color: K.con, align: "center" });
  const cards = [
    [KH.con, "후보 선택", ["제약 만족 설계 중 질량 순 top-k", "리브 수별 최선 후보 유지"]],
    [KH.tool, "고충실도 검증", ["top-k를 FE + FLAAP으로 재해석", "모든 제약 여유를 대리모델 없이 확인", "질량 조건 3개 (MFDW · LLDW · MTOW) 모두"]],
    [KH.ai, "능동 재학습", ["오차 큰 설계를 데이터에 추가", "MGN 재학습 후 루프 재실행"]],
  ];
  cards.forEach(([col, head, body], i) => {
    const x = 0.6 + i * 4.1;
    rrect(s, x, 4.7, 3.93, 2.15, HEX.lt2, null);
    tx(s, head, { x: x + 0.25, y: 4.85, w: 3.5, h: 0.35, fontSize: 15, bold: true, color: col });
    tx(s, paras(bul(body), { fontSize: 12.5 }), { x: x + 0.25, y: 5.3, w: 3.5, h: 1.45, paraSpaceAfter: 6, lineSpacingMultiple: 1.05 });
  });
  s.addNotes("생성 모델의 구체적 구조(확산·플로우 등)는 기울기 안내가 가능한 구조 중에서 선정할 예정입니다.");
}

// ================================================================== 20. comparison design
pres.addSection({ title: "검증 계획" });
{
  const s = content("검증 계획", "07  비교 설계", "동일한 FE 예산에서 파라메트릭 레이아웃 + 베이지안 최적화와 비교");
  const B = (t) => ({ text: t, options: { bold: true } });
  const rows = [
    [TH("항목"), TH("제안 방법"), TH("기준 방법")],
    [B("설계 표현"), "생성형 레이아웃 (리브 수·위치·각도, 스파 위치) + 적층 두께", "파라메트릭 레이아웃 (변수 수 추후 결정) + 적층 두께"],
    [B("탐색"), "생성 샘플링 + 제약 기울기 안내", "베이지안 최적화 (외부 루프) + 기울기 사이징 (내부 루프)"],
    [B("평가"), "MGN + 정확 미분 물리, top-k만 FE + FLAAP", "매 평가마다 FE + FLAAP"],
    [B("FE 예산"), cell("학습 데이터 생성 + 검증 포함 총 N_{FE}회"), cell("동일 N_{FE}회")],
  ];
  s.addTable(rows, Object.assign({ x: 0.6, y: 1.6, w: 12.13, colW: [1.7, 5.3, 5.13], rowH: 0.5, objectName: nm("table") }, TB(), { fontSize: 13 }));
  tx(s, "평가 지표", { x: 0.6, y: 4.38, w: 3, h: 0.35, fontSize: 15, bold: true, color: K.navy });
  const m = [
    [KH.gen, "최종 질량", "FE + FLAAP 재검증 후의 구조 질량"],
    [KH.con, "제약 만족", "모든 질량 조건의 여유 (한계값 추후 결정)"],
    [KH.tool, "계산 비용", "FE 호출 수, 소요 시간"],
    [KH.ai, "대리모델 정확도", "f 오차, MAC, u 오차, 재계산한 V_{F} 오차"],
  ];
  m.forEach(([col, h, b], i) => {
    const x = 0.6 + i * 3.08;
    rrect(s, x, 4.85, 2.9, 1.95, HEX.lt2, null);
    num(s, i + 1, x + 0.22, 5.03, col, 0.4);
    tx(s, h, { x: x + 0.75, y: 5.03, w: 2.05, h: 0.4, fontSize: 14, bold: true, color: col, valign: "middle" });
    tx(s, runs(b, { fontSize: 12 }), { x: x + 0.22, y: 5.6, w: 2.5, h: 1.05, lineSpacingMultiple: 1.1 });
  });
  s.addNotes("공정한 비교를 위해 대리모델 학습 데이터 생성에 쓴 FE 호출도 예산에 포함합니다.");
}

// ================================================================== 21. status
pres.addSection({ title: "진행 현황" });
{
  const s = content("진행 현황", "08  진행 현황 및 향후 계획", "가상 날개 모델과 진단은 완료, 제약 결정이 다음 단계");
  const cols = [
    [KH.gen, "완료", [
      "가상 날개 구축 (MUAV M201A 오른쪽 날개, 뿌리 고정)",
      "질량 재구성: 밀도×체적 + NSM + 연료 (원본 대비 +1.34 kg)",
      "조종면 잠금 해제, 힌지 30 Hz 공칭값 (50 Hz, 잠금은 민감도)",
      "구조 감쇠 ζ = 0.003 (0.3 %) 가정 적용",
      "모드 해석 변경 전후 비교",
      "플러터·발산 진단 (구조 배율, 힌지 강성, 연료)",
    ]],
    [KH.con, "결정 필요", [
      "제약 종류와 한계값 (V_{req}, 하중 케이스, 허용치)",
      "실제 액추에이터 강성 (30 Hz는 가정)",
      "설계변수 범위, 패널 영역 구분",
    ]],
    [KH.tool, "예정", [
      "레이아웃 리메셔 (조종면·힌지 유지)",
      "학습 데이터 생성 및 MGN 학습",
      "생성 모델 구조 선정",
      "기준 방법 (파라메트릭 + 베이지안 최적화) 비교",
    ]],
  ];
  cols.forEach(([col, head, body], i) => {
    const x = 0.6 + i * 4.1, y = 1.62, w = 3.93, h = 3.75;
    rrect(s, x, y, w, h, null, "D5DBE1");
    tag(s, head, x + 0.25, y + 0.22, 1.3, col);
    tx(s, paras(bul(body), { fontSize: 12.5 }), { x: x + 0.25, y: y + 0.8, w: w - 0.5, h: h - 1.0, paraSpaceAfter: 7, lineSpacingMultiple: 1.05 });
  });
  rrect(s, 0.6, 5.62, 12.13, 1.25, HEX.dk2, null);
  tx(s, "요약", { x: 0.9, y: 5.75, w: 2, h: 0.35, fontSize: 14, bold: true, color: HEX.accent6 });
  tx(s, paras([
    "고정 외형·조종면 안에서 리브·스파 레이아웃과 적층 두께를 함께 설계하는 공탄성 생성설계",
    "MGN은 모드·변위장을 예측하고, 모든 제약은 정확 미분 물리로 계산 → 동일 FE 예산에서 기준 방법과 비교",
  ], { fontSize: 13, color: "FFFFFF" }), { x: 0.9, y: 6.1, w: 11.6, h: 0.7, paraSpaceAfter: 2 });
  s.addNotes("다음 단계는 제약과 액추에이터 강성을 정하는 것입니다. 이 값들이 정해지면 기준 가상 날개의 여유를 판정하고, 리메셔와 데이터 생성으로 넘어갑니다.");
}

// ================================================================== 22. references
{
  const s = content("진행 현황", "참고문헌", "참고문헌");
  const refs = [
    "Kenway, G. K. W., Martins, J. R. R. A., \"Multipoint high-fidelity aerostructural optimization of a transport aircraft configuration,\" Journal of Aircraft, 51(1), 144–160, 2014.",
    "Jonsson, E., Riso, C., Lupp, C. A., Cesnik, C. E. S., Martins, J. R. R. A., Epureanu, B. I., \"Flutter and post-flutter constraints in aircraft design optimization,\" Progress in Aerospace Sciences, 109, 100537, 2019.",
    "Pfaff, T., Fortunato, M., Sanchez-Gonzalez, A., Battaglia, P. W., \"Learning mesh-based simulation with graph networks,\" ICLR, 2021.",
    "Albano, E., Rodden, W. P., \"A doublet-lattice method for calculating lift distributions on oscillating surfaces in subsonic flows,\" AIAA Journal, 7(2), 279–285, 1969.",
    "Hassig, H. J., \"An approximate true damping solution of the flutter equation by determinant iteration,\" Journal of Aircraft, 8(11), 885–889, 1971.",
    "Kreisselmeier, G., Steinhauser, R., \"Systematic control design by optimizing a vector performance index,\" IFAC Proceedings Volumes, 12(7), 113–117, 1979.",
  ];
  tx(s, refs.map((r, i) => ({ text: `[${i + 1}]  ${r}`, options: { breakLine: i < refs.length - 1, fontSize: 12, color: HEX.dk1 } })),
    { x: 0.6, y: 1.55, w: 12.1, h: 5.35, paraSpaceAfter: 10, lineSpacingMultiple: 1.05 });
}

(async () => {
  if (pending) console.log(`note: ${pending} flutter cells pending ("—")`);
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
