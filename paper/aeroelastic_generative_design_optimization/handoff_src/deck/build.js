// Academic deck: aeroelastic generative design optimisation of the uCRM-9 wingbox.
// usage: node build.js <out.pptx>     (figures in ./figs/out, made by figs.py / pv_figs.py / pv_modes.py / framework.py / eqs.py)
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");
const SKILL = "C:/Users/Lee/.claude/skills/synced/7b680b7d-299e-4901-b0f3-68253bb94d4f_41ebe329-e057-435b-8575-470d21ea1adf/pptx";
const { applyTheme } = require(SKILL + "/scripts/apply_theme.js");
const OUT = process.argv[2];
const FIG = path.join(__dirname, "figs", "out");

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
pres.subject = "Aeroelastic generative design optimisation of the uCRM-9 wingbox";
const C = pres.SchemeColor;
const K = { gen: C.accent3, ai: C.accent2, calc: C.accent1, tool: C.accent5, con: C.accent4, ink: C.text1, navy: C.text2, muted: C.accent5 };
const KH = { gen: HEX.accent3, ai: HEX.accent2, calc: HEX.accent1, tool: HEX.accent5, con: HEX.accent4 };
const FOOT = "AI 기반 생성형 설계를 이용한 날개 구조 공탄성 최적설계  |  uCRM-9";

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
    { text: { text: FOOT, options: { x: 0.6, y: 7.06, w: 9, h: 0.25, fontSize: 9, color: C.accent5, margin: 0 } } },
  ],
  slideNumber: { x: 12.23, y: 7.06, w: 0.5, h: 0.25, fontSize: 9, color: C.accent5, align: "right", margin: 0 },
});

// ------------------------------------------------------------------ helpers
let nObj = 0;
const nm = (p) => `${p}-${++nObj}`;

// mini markup: **bold**, _{sub}, ^{sup}
// pptxgenjs opens a new paragraph at any run carrying bullet/align, so only a paragraph's first run keeps them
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
// list of paragraphs -> one runs array; each item is a string or {t, o} (paragraph options)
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
// table cell with sub/superscript markup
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
// equations rendered at 22 pt / 300 dpi; scale 0.72 -> ~16 pt on the slide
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

// ================================================================== 1. title
pres.addSection({ title: "표지" });
{
  const s = pres.addSlide({ masterName: "TITLE", sectionTitle: "표지" });
  tx(s, "Aeroelastic Generative Design Optimisation", { x: 0.8, y: 1.1, w: 8, h: 0.35, fontSize: 13, bold: true, color: C.accent6 });
  s.addText("AI 기반 생성형 설계를 이용한\n항공기 날개 구조의 공탄성 최적설계", { placeholder: "title" });
  s.addText("Aeroelastic generative design optimisation of a transport wingbox using a graph-network surrogate and exact differentiable physics", { placeholder: "body" });
  s.addShape(pres.shapes.LINE, { x: 0.8, y: 4.85, w: 1.2, h: 0, line: { color: HEX.accent2, width: 2.5 }, objectName: nm("rule") });
  tx(s, paras(["발표자 이름  ·  소속", "2026. 12"]), { x: 0.8, y: 5.05, w: 5.0, h: 0.8, fontSize: 14, color: C.background1, paraSpaceAfter: 4 });
  fit(s, "wingbox.png", 5.9, 4.95, 7.0, 2.1, "right", "middle", "uCRM-9 wingbox finite-element model, upper skin cut away inboard");
  s.addNotes("uCRM-9 외형은 고정하고 내부 윙박스를 생성형 모델로 설계하는 공탄성 최적설계 연구입니다.");
}

// ================================================================== 2. background
pres.addSection({ title: "서론" });
{
  const s = content("서론", "01  연구 배경", "공탄성 제약이 중량을 결정하지만, 레이아웃 탐색은 비용이 크다");
  const cols = [
    [KH.con, "공탄성 제약이 사이징을 지배", ["고종횡비·후퇴익에서 플러터와 돌풍 하중이 윙박스 두께 분포를 결정", "인증 요건: 1.15 V_{D}까지 플러터 없음 (CS 25.629), 이산 돌풍 (CS 25.341) [7]"]],
    [KH.tool, "설계 1회 평가가 비싸다", ["FE 모드 해석 + DLM 비정상 공력 + p-k 반복", "하중배수별 정적 공탄성 트림 + 돌풍 응답", "레이아웃 탐색에 필요한 수천 회 평가가 어려움"]],
    [KH.calc, "기존 연구는 레이아웃 고정", ["고정된 리브·스파 배치에서 패널 두께만 기울기 기반으로 사이징 [1, 2]", "리브 수·각도, 스파 위치를 공탄성 제약과 함께 탐색한 사례는 제한적 [3]"]],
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
    "리브·스파 **레이아웃까지 포함한 설계공간**에서 플러터·발산·기동·돌풍 제약을 동시에 만족하는 경량 윙박스를 탐색하는 효율적 방법이 부족하다.",
    "V_{F}·최대응력 같은 스칼라를 직접 회귀하는 대리모델은 제약 간 물리적 일관성과 설계 민감도를 보장하기 어렵다.",
  ], { fontSize: 14 }), { x: 0.9, y: 5.7, w: 11.6, h: 1.02, paraSpaceAfter: 4, lineSpacingMultiple: 1.1 });
  s.addNotes("세 가지 배경: 공탄성 제약의 중요성, 평가 비용, 레이아웃 고정의 한계. 아래 상자가 이 연구가 메우려는 공백입니다.");
}

// ================================================================== 3. objective + contributions
{
  const s = content("서론", "02  연구 목표 및 기여", "외형은 고정하고, 내부 윙박스의 레이아웃과 사이징을 함께 생성한다");
  rrect(s, 0.6, 1.62, 12.13, 1.2, HEX.dk2, null);
  tx(s, paras([
    "uCRM-9 외형(OML)을 고정한 채 내부 윙박스(리브·스파 레이아웃 + 보강 패널 치수)를 생성형 모델로 설계하여,",
    "**플러터·발산·기동(2.5 g / −1 g)·돌풍 제약 하에서 구조 질량을 최소화**한다.",
  ], { fontSize: 16, color: "FFFFFF" }), { x: 0.95, y: 1.62, w: 11.5, h: 1.2, valign: "middle", lineSpacingMultiple: 1.15 });
  const items = [
    [KH.ai, "변위장을 학습하고, 제약은 정확한 식으로 계산", "MGN은 고유진동수 f, 모드형상 Φ, 트림 변위 u만 예측한다. 응력·좌굴·플러터·발산·돌풍·질량은 PyTorch에서 정확한 식으로 계산하여 제약 간 일관성과 기울기를 확보한다."],
    [KH.gen, "레이아웃까지 포함한 생성형 탐색", "리브 수·각도, 스파 제어점, 패널 치수(t, h_{s}, t_{s})를 하나의 설계로 생성하고, 연속 변수는 기울기로 안내하며 이산 변수(리브 수)는 샘플링·선택으로 다룬다."],
    [KH.con, "동일 FE 예산에서 기존 방법과 비교", "파라메트릭 레이아웃 6변수 + 베이지안 최적화(내부 기울기 사이징)와 같은 FE 호출 수로 비교하고, 최종 후보는 FE + FLAAP으로 재검증한다."],
  ];
  items.forEach(([col, head, body], i) => {
    const y = 3.15 + i * 1.27;
    num(s, i + 1, 0.6, y + 0.02, col, 0.5);
    tx(s, head, { x: 1.35, y, w: 11.3, h: 0.4, fontSize: 16, bold: true, color: col, valign: "middle" });
    tx(s, runs(body, { fontSize: 13 }), { x: 1.35, y: y + 0.45, w: 11.3, h: 0.75, lineSpacingMultiple: 1.1 });
  });
  s.addNotes("기여 1이 핵심입니다. 스칼라를 직접 배우지 않고 변위장을 배운 뒤 제약은 정확한 식으로 계산합니다.");
}

// ================================================================== 4. uCRM-9 model
pres.addSection({ title: "문제 정의" });
{
  const s = content("문제 정의", "03  해석 대상", "uCRM-9 윙박스 FE 모델 [1]: 외형 고정, 내부 구조가 설계 대상");
  fit(s, "wingbox.png", 0.6, 1.5, 12.13, 2.75, "center", "middle", "uCRM-9 coarse wingbox: spars (teal), ribs (orange), skins (grey), upper skin cut away inboard of y = 19 m");
  const leg = [[HEX.accent1, "스파"], [HEX.accent2, "리브"], ["C9D2DA", "스킨 (y < 19 m 상부 스킨 생략)"]];
  leg.forEach(([c, t], i) => { rect(s, 0.75 + i * 1.6, 4.37, 0.22, 0.14, c, null); tx(s, t, { x: 1.03 + i * 1.6, y: 4.33, w: 3.2, h: 0.28, fontSize: 11, color: K.muted }); });
  const stats = [["23,738", "절점"], ["25,055", "쉘 요소 (CQUADR)"], ["216", "설계 PSHELL (전체 242)"], ["49", "리브 (중앙 박스 5개 포함)"], ["11,958 kg", "쉘 구조 질량 (점질량 제외)"]];
  stats.forEach(([v, l], i) => {
    const x = 0.6 + i * 2.45;
    tx(s, v, { x, y: 4.8, w: 2.3, h: 0.62, fontSize: 30, bold: true, color: K.navy });
    tx(s, l, { x, y: 5.42, w: 2.3, h: 0.32, fontSize: 12, color: K.muted });
  });
  hline(s, 0.6, 5.95, 12.13, "D5DBE1");
  tx(s, paras([
    "반스팬 29.38 m  ·  앞전 후퇴각 37.1°  ·  중앙 박스 (y = 0 – 3.10 m, 리브 00–04) 포함  ·  날개-동체 결합 단면 y = 3.10 m",
    "스파 x/c는 스팬 방향으로 변함: 전방 0.11 (y = 5) → 0.31 (y = 26), 후방 0.62 – 0.70  ·  뒷전 꺾임점 y = 10.87 m",
  ], { fontSize: 13 }), { x: 0.6, y: 6.08, w: 12.1, h: 0.8, color: K.ink, paraSpaceAfter: 4 });
  s.addNotes("Brooks, Kenway, Martins (2018)의 공개 uCRM-9 coarse 윙박스 모델. 모델은 대칭면 y = 0부터 시작하며 동체 안의 중앙 박스(리브 00–04)를 포함합니다. 경계조건과 엔진·연료·앞뒷전 질량은 다음 두 장에서 원본 그대로 보여줍니다. 스파의 x/c는 일정하지 않고 스팬 방향으로 변합니다.");
}

const TS = (o = {}) => Object.assign(TB(), { fontSize: 10.5, margin: [0.02, 0.06, 0.02, 0.06] }, o);
const LB = (t, c = HEX.dk1) => ({ text: t, options: { bold: true, color: c } });

// ================================================================== 4.5 base model choice + scope
{
  const s = content("문제 정의", "03  기준 모델과 범위", "uCRM-9를 유지하고, 모델에 정의되지 않은 것은 범위에서 뺀다");
  tx(s, "검토한 공개 모델", { x: 0.6, y: 1.5, w: 7.3, h: 0.3, fontSize: 13, bold: true, color: K.navy });
  const rows = [
    [TH("모델"), TH("구조 모델"), TH("파일"), TH("판단")],
    [LB("uCRM-9 [1]", HEX.accent3), "쉘 윙박스. 구조 질량이 쉘에 있고, 엔진·연료·앞뒷전은 점질량", "보유. FLAAP 재현 확인\n(모드 10개, 0.41 % 이내)", LB("채택", HEX.accent3)],
    [LB("FERMAT [9]"), "쉘 + 보 스티프너. 질량은 기준축 절점에 집중. 보조익, 파일론(보) 있음", "배포처를 확인하지 못함", "보류"],
    [LB("Embraer 벤치마크 날개 (arXiv:2411.03247)"), "쉘 윙박스, 유연 파일론, 보조익", "공개 표시 없음", "제외"],
    [LB("DC-3 일반 모델 [10]"), "보 모델, 아음속 (M < 0.6)", "공개", "제외 (쉘 윙박스 아님)"],
  ];
  s.addTable(rows, Object.assign({ x: 0.6, y: 1.85, w: 7.3, colW: [1.75, 2.45, 1.95, 1.15], rowH: 0.6, objectName: nm("table") }, TS({ fontSize: 11 })));
  tx(s, "FERMAT은 조종면과 파일론이 있지만 파일을 구하지 못했고, 날개 쉘이 무질량이라 (질량이 기준축 절점에 있음) 레이아웃을 바꿀 때 질량을 다시 나누는 규칙이 따로 필요하다.",
    { x: 0.6, y: 5.0, w: 7.3, h: 0.7, fontSize: 11, color: K.muted });
  const xr = 8.15, wr = 4.58;
  rrect(s, xr, 1.5, wr, 1.85, HEX.lt2, null);
  tag(s, "포함", xr + 0.2, 1.63, 0.8, K.gen);
  tx(s, paras(bul([
    "리브·스파 레이아웃 + 패널 사이징",
    "엔진·앞뒷전 질량 (원본 좌표 고정), 연료 55.0 t (원본 스팬 분포)",
    "제약: 플러터 · 발산 · 강도 · 좌굴 · 돌풍 · 피로",
  ]), { fontSize: 11.5 }), { x: xr + 0.2, y: 2.05, w: wr - 0.4, h: 1.25, paraSpaceAfter: 3 });
  rrect(s, xr, 3.45, wr, 2.3, "FBEFEC", null);
  tag(s, "제외 (한계로 명시)", xr + 0.2, 3.58, 1.9, K.con);
  tx(s, paras(bul([
    "조종면 역전: uCRM-9에 조종면 정의 없음",
    "파일론 유연성: 엔진은 원본의 강체 연결 그대로",
    "플랩 트랙·랜딩기어 장착점: 모델에 없음",
    "반대칭·강체 모드: 반날개 모델, 대칭면 고정",
    "연속 난류, 연료 용량 제약",
  ]), { fontSize: 11.5 }), { x: xr + 0.2, y: 4.0, w: wr - 0.4, h: 1.7, paraSpaceAfter: 3 });
  rrect(s, 0.6, 5.85, 12.13, 1.1, HEX.lt2, null);
  tx(s, "천음속 공력", { x: 0.85, y: 5.93, w: 1.5, h: 0.95, fontSize: 14, bold: true, color: K.ai, valign: "middle" });
  tx(s, paras([
    "루프 안은 **DLM** (1회 계산), 최종 후보는 **TSD**로 재확인. FLAAP TSD는 AGARD 445.6 실험 플러터 속도 지수와 −3.5 – +1.1 % 차이 (M 0.50 – 0.96).",
    "uCRM-9: 해석 단면 + 실제 비틀림 가능, 실제 초임계 단면은 미지원. 예비 계산 (얇은 해석 단면): V_{F} DLM 192.6 → TSD 194.3 m/s EAS (+0.9 %).",
  ], { fontSize: 11 }), { x: 2.2, y: 5.93, w: 10.4, h: 0.95, valign: "middle", paraSpaceAfter: 5 });
  s.addNotes("기준 모델을 바꾸는 것을 검토했습니다. FERMAT (Klimmek 2014)은 CRM 기반 전기체 모델로 보조익과 파일론이 정의되어 있지만 FE 파일의 배포처를 확인하지 못했고, 날개 쉘·보 요소가 무질량이며 질량이 하중 기준축 절점에 놓여 있습니다. 논문의 플러터 결과는 M 0.75 해면고도에서 353.4 m/s (반대칭), 359.9 m/s (대칭)로 비행영역 밖입니다. Embraer 벤치마크 날개는 논문에 공개 표시가 없고, DC-3 일반 모델은 보 모델입니다. 그래서 파일을 가지고 있고 재현이 검증된 uCRM-9를 유지하고, 이 모델이 정의하지 않는 것(조종면, 유연 파일론, 플랩 트랙)은 범위에서 빼고 한계로 적습니다. TSD는 고정된 평균 유동 주위로 선형화한 방법이라 한 번 계산한 표를 재사용하는 것이 원리상 가능하지만 FLAAP에 아직 구현되어 있지 않습니다. uCRM-9 TSD 값은 얇은 해석 단면으로 한 예비 계산이며 실제 초임계 단면의 천음속 딥을 대표하지 않습니다.");
}

// ================================================================== 4a. original structure + SPC
{
  const s = content("문제 정의", "03  원본 구성 ① 구조와 경계조건", "원본 구조: 중앙 박스 포함, 뿌리가 아니라 대칭면에서 고정");
  fit(s, "cfg3d.png", 0.6, 1.4, 12.13, 3.1, "center", "middle", "Original uCRM-9 coarse model in 3D: centre box, spars, ribs 00-48, SPC sets, engine, LE/TE device and fuel point masses with their RBE links");
  tx(s, "부재별 면적·질량 (원본 FE, 반날개)", { x: 0.6, y: 4.6, w: 6.3, h: 0.3, fontSize: 12.5, bold: true, color: K.navy });
  const fam = [
    [TH("부재"), TH("면적 [m²]"), TH("질량 [kg]")],
    ["상부 스킨", "100.4", "4,445.6"],
    ["하부 스킨", "101.4", "4,498.1"],
    ["리브 00–48 (49개)", "133.2", "2,192.6"],
    ["전방 / 후방 스파", "22.7 / 18.3", "461.1 / 327.1"],
    ["엔진 마운트", "0.6", "33.9"],
    [LB("합계 (점질량 제외)"), LB("376.6"), LB("11,958")],
  ];
  s.addTable(fam, Object.assign({ x: 0.6, y: 4.95, w: 6.3, colW: [2.6, 1.7, 2.0], rowH: 0.27, objectName: nm("table") }, TS({ align: "left" })));
  tx(s, "경계조건 (BDF의 SPC 카드 그대로)", { x: 7.2, y: 4.6, w: 5.5, h: 0.3, fontSize: 12.5, bold: true, color: K.navy });
  const spc = [
    [TH("구속 자유도"), TH("위치"), TH("절점")],
    [LB("1–6 전부", HEX.accent3), "대칭면 y = 0 (리브 00)", "762"],
    [LB("3 (z)", HEX.accent3), "날개-동체 결합 단면 y = 3.10", "668"],
    [LB("1 (x)", HEX.accent3), "리브 04", "11"],
  ];
  s.addTable(spc, Object.assign({ x: 7.2, y: 4.95, w: 5.53, colW: [1.35, 3.33, 0.85], rowH: 0.27, objectName: nm("table") }, TS()));
  tx(s, paras([
    "y = 3.10은 완전 고정이 아니라 **z만 지지** (동체 프레임 역할). 굽힘은 중앙 박스를 지나 대칭면으로 전달된다.",
    "중앙 박스 (y = 0 – 3.10, 리브 00–04)는 **레이아웃과 SPC를 고정**하고, 두께만 사이징 변수에 넣는다.",
  ], { fontSize: 11 }), { x: 7.2, y: 6.1, w: 5.53, h: 0.85, color: K.ink, paraSpaceAfter: 3 });
  s.addNotes("앞선 버전의 '날개 뿌리 y = 3.10 고정'은 틀렸습니다. 원본 BDF의 SPC는 세 세트입니다: 대칭면 리브 00의 762개 절점 6자유도 고정, y = 3.10 단면 668개 절점 z 지지, 리브 04의 11개 절점 x 지지. 날개 리브 05–47은 약 −29° 기울어져 있고, 05–07은 y = 3.10에서 잘려 있습니다.");
}

// ================================================================== 4b. original non-structural masses
{
  const s = content("문제 정의", "03  원본 구성 ② 비구조 질량과 연결", "엔진·앞뒷전 장치·연료 = 점질량(CONM2) + RBE2/RBE3 연결");
  fit(s, "cfg_plan.png", 0.45, 1.42, 6.6, 5.55, "left", "top", "Plan view of the original model: spars, ribs, SPC lines, engine CONM2 star with RBE2/RBE3 links, LE/TE device masses and per-bay fuel masses");
  s.addChart(pres.charts.BAR, [{ name: "질량", labels: ["쉘 구조", "엔진", "뒷전 장치", "앞전 장치", "연료 20 %", "연료 만재"], values: [11.96, 7.50, 2.47, 1.20, 11.0, 55.0] }], {
    x: 7.15, y: 1.4, w: 5.58, h: 2.35, barDir: "bar", catAxisOrientation: "maxMin", barGapWidthPct: 45,
    chartColors: ["6E7B88", "C0533A", "7B4F9E", "7B4F9E", "6FA8D6", "2E78B5"],
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0", dataLabelFontSize: 10, dataLabelFontFace: "+mn-lt", dataLabelColor: HEX.dk1,
    showLegend: false, showTitle: true, title: "원본 질량 구성 [t], 반날개", titleFontSize: 12, titleFontFace: "+mn-lt", titleColor: HEX.dk2,
    catAxisLabelFontSize: 10.5, catAxisLabelFontFace: "+mn-lt", catAxisLabelColor: HEX.dk1, catAxisLineShow: false,
    valAxisHidden: true, valAxisMaxVal: 64, valAxisMinVal: 0, valGridLine: { style: "none" }, objectName: nm("chart"),
  });
  const rows = [
    [TH("질량"), TH("카드 구성"), TH("붙는 구조 절점")],
    [LB("엔진 7,501 kg", HEX.accent4), "CONM2 13 → RBE2 → RBE3", "전방 스파 ∩ 리브 16·18, 마운트 ∩ 리브 17–18 (8절점, y = 10.3 – 11.5)"],
    [LB("앞전 1,200 kg", "7B4F9E"), "CONM2 9 → RBE3", "전방 스파 ∩ 리브"],
    [LB("뒷전 2,469 kg", "7B4F9E"), "CONM2 9 → RBE3", "후방 스파 ∩ 리브"],
    [LB("연료 55,000 kg", "2E78B5"), "베이당 CONM2 1개 (베이 1–43)", "그 베이의 하부 스킨·스파·리브 (베이 44–48 무연료)"],
  ];
  s.addTable(rows, Object.assign({ x: 7.15, y: 3.85, w: 5.58, colW: [1.45, 1.75, 2.38], objectName: nm("table") }, TS({ fontSize: 10 })));
  rrect(s, 7.15, 6.17, 5.58, 0.72, "F3EEF8", null);
  tx(s, paras([
    "**앞·뒷전 장치(슬랫·플랩)는 구조 요소가 없다.** 점질량으로만 존재한다.",
    "RBE3는 강성 없이 질량·하중만 분배한다. 연결 절점이 바뀌어도 구조 강성은 그대로다.",
  ], { fontSize: 10.5 }), { x: 7.3, y: 6.2, w: 5.35, h: 0.66, valign: "middle", paraSpaceAfter: 2 });
  s.addNotes("모든 질량은 원본 FEM 폴더의 질량 파일(CONM2, RBE2, RBE3 카드)에서 읽은 값입니다. 엔진 13개 점질량은 RBE2로 허브 절점 하나에 묶이고, 이 허브가 RBE3로 날개 절점 8개에 연결됩니다. 연료는 베이마다 점질량 하나씩이며, 20 % 연료 조건은 11,000 kg입니다.");
}

// ================================================================== 4c. original FE lies on the OML
{
  const s = content("문제 정의", "03  원본 구성 ③ 외형과의 일치", "원본 FE 스킨 절점은 IGES 외형 위에 있다 (최대 5 mm)");
  fit(s, "oml_dev.png", 0.6, 1.45, 6.4, 3.4, "left", "top", "Histogram of skin node deviation from the IGES OML, upper and lower skins");
  const st = [["3.98 mm", "상부 스킨 절점 최대 |Δz|  (n = 6,972, p99 2.65 mm)"], ["4.97 mm", "하부 스킨 절점 최대 |Δz|  (n = 7,144, p99 1.78 mm)"], ["0", "외형 바깥으로 나간 절점"]];
  st.forEach(([v, l], i) => {
    const y = 1.6 + i * 1.08;
    tx(s, v, { x: 7.45, y, w: 2.3, h: 0.6, fontSize: 30, bold: true, color: K.navy, valign: "middle" });
    tx(s, l, { x: 9.8, y, w: 2.93, h: 0.6, fontSize: 12, color: K.ink, valign: "middle" });
    if (i < 2) hline(s, 7.45, y + 0.86, 5.28);
  });
  hline(s, 0.6, 4.98, 12.13, "D5DBE1");
  fit(s, "rib_profile.png", 0.6, 5.08, 6.4, 1.9, "left", "middle", "Rib 20: plan position at -29 degrees and its profile, FE nodes against the OML section");
  tx(s, "리브 20 검증", { x: 7.45, y: 5.12, w: 5.2, h: 0.32, fontSize: 14, bold: true, color: K.ai });
  tx(s, paras(bul([
    "FE 리브 절점과 외형 단면의 편차: 최대 1.47 mm",
    "−29° 리브 길이 3.17 m, 유동방향 단면이면 3.92 m",
    "→ 리브 형상은 **실제 리브 각도의 평면으로 외형을 잘라** 얻어야 한다",
  ]), { fontSize: 12 }), { x: 7.45, y: 5.5, w: 5.28, h: 1.45, paraSpaceAfter: 4 });
  s.addNotes("Δz는 각 스킨 절점의 z와, 같은 (x, y)에서 IGES NURBS 외형의 z 차이입니다. 원본 FE도 외형에서 만들어졌다는 뜻이고, 새 레이아웃도 같은 방식으로 외형에서 만들면 원본과 같은 기준이 됩니다.");
}

// ================================================================== 4d. reproduction at delta = 0
{
  const s = content("문제 정의", "03  원본 구성 ④ 재현 검증", "δ = 0이면 외형 기반 재생성이 원본 FE를 0.5 % 이내로 재현");
  const rows = [
    [TH("항목 (y > 3.10)"), TH("원본 FE"), TH("외형 기반 계산"), TH("차이")],
    ["상부 스킨 면적", "81.75 m²", "81.63 m²", "−0.14 %"],
    ["하부 스킨 면적", "82.42 m²", "82.30 m²", "−0.15 %"],
    ["전방 스파 면적", "17.603 m²", "17.604 m²", "+0.01 %"],
    ["후방 스파 면적", "14.323 m²", "14.325 m²", "+0.01 %"],
    ["리브 05–47 면적", "83.30 m²", "83.33 m²", "+0.04 % (리브별 최대 0.50 %)"],
    [LB("날개 구조 질량"), LB("8,468 kg"), LB("8,450 kg"), LB("−0.21 %")],
  ];
  s.addTable(rows, Object.assign({ x: 0.6, y: 1.5, w: 7.5, colW: [2.05, 1.45, 1.6, 2.4], rowH: 0.36, objectName: nm("table") }, TS({ fontSize: 11.5 })));
  fit(s, "repro_ribs.png", 8.35, 1.42, 4.38, 2.95, "center", "top", "Per-rib area: OML-computed against original FE, ribs 05-47");
  hline(s, 0.6, 4.48, 12.13, "D5DBE1");
  fit(s, "fuel_density.png", 0.6, 4.55, 6.6, 2.45, "left", "middle", "Original fuel mass per bay divided by bay volume, bays 1-43");
  tx(s, "연료는 베이 부피에 비례해 들어 있다", { x: 7.45, y: 4.62, w: 5.28, h: 0.32, fontSize: 14, bold: true, color: K.ai });
  tx(s, paras(bul([
    "베이별 연료 질량 / 베이 부피 = 평균 **598 kg/m³** (CV 6.3 %), 베이 8–43은 564 – 653",
    "이 밀도로 다시 배분하면 55,010 kg (원본 55,000 kg)",
    "예외: 베이 5 (457), 6 (693)는 y = 3.10에서 잘린 삼각형 베이",
    "→ 새 레이아웃: 원본의 **스팬 방향 연료 분포를 고정**하고 새 베이로 다시 나눈다 (총 55 t 유지)",
  ]), { fontSize: 11.5 }), { x: 7.45, y: 5.0, w: 5.28, h: 1.95, paraSpaceAfter: 4 });
  s.addNotes("외형 기반 계산은 원본 스파 곡선과 리브 위치를 그대로 넣고 IGES 외형 사이의 면적·부피를 적분한 값입니다. 원본 FE와 0.5 % 이내로 맞으므로, 같은 방법으로 만든 변경안의 수치는 원본과 직접 비교할 수 있습니다. 중앙 박스는 레이아웃이 바뀌지 않으므로 이 비교에서 뺐습니다 (두께는 사이징 변수). 연료가 베이 부피에 거의 비례한다는 사실은 원본 분포를 읽어내는 근거이고, 새 레이아웃에서는 그 스팬 방향 분포 자체를 고정합니다.");
}

// ================================================================== 5. design variables
{
  const s = content("문제 정의", "03  설계변수", "설계변수: 리브·스파 레이아웃과 보강 패널 치수");
  fit(s, "layoutA_plan.png", 0.45, 1.42, 6.4, 5.55, "left", "top", "Original spars and 49 ribs against example layout A: spar control points offset in x/c from the original curves, fixed at y = 3.10, pylon hard-point rib planes fixed in space");
  fit(s, "panel.png", 7.0, 1.5, 5.73, 1.5, "center", "middle", "Stiffened panel: skin thickness t, stiffener height h_s and thickness t_s, pitch b = 0.15 m");
  const rows = [
    [TH("구분"), TH("변수"), TH("범위 / 개수")],
    [{ text: "레이아웃", options: { rowspan: 3, bold: true, color: HEX.accent3 } }, cell("생성 리브 수 N_{r}"), "26 – 58 (+ 파일론 3장)"],
    [cell("리브 각도 θ_{i}"), "−36° – +36°"],
    [cell("스파 오프셋 δ (x/c)"), "전방 ≥ 0, 후방 ≤ 0, 각 3점"],
    [{ text: "사이징", options: { rowspan: 4, bold: true, color: HEX.accent1 } }, "스킨 두께 t", "패널별"],
    [cell("스티프너 높이 h_{s}, 두께 t_{s}"), "패널별"],
    ["스티프너 간격 b", "0.15 m 고정"],
    ["중앙 박스 스킨·스파·리브 두께", "패널별 (레이아웃 고정)"],
  ];
  s.addTable(rows, Object.assign({ x: 7.0, y: 3.1, w: 5.73, colW: [0.95, 2.35, 2.43], rowH: 0.37, objectName: nm("table") }, TB(), { fontSize: 11.5 }));
  tx(s, "δ = 원본 스파 곡선 대비 x/c 오프셋 (y = 3.10에서 0). 부호 제한으로 박스는 원본 안쪽으로만 좁아져 앞·뒷전 장치 공간을 침범하지 않는다. 보강 패널: 블레이드 스티프너 등가(smeared) 모델 [1, 2]. 붉은 점선 = 예시 변경안 A.",
    { x: 7.0, y: 6.14, w: 5.73, h: 0.82, fontSize: 10.5, color: K.muted });
  s.addNotes("스파 오프셋의 부호를 제한합니다: 전방 스파는 뒤로만 (δ ≥ 0), 후방 스파는 앞으로만 (δ ≤ 0) 움직입니다. uCRM-9에는 슬랫·플랩의 외곽선이나 트랙 위치가 없으므로, 장치 공간을 따로 정의하는 대신 원본 박스 바깥으로 나가지 않는다는 규칙 하나로 대신합니다. 엔진 위치의 전방 제어점은 마운트 웹 간격 제약으로 상한이 정해집니다. 스파 위치는 절대 x/c가 아니라 원본 스파 곡선에서의 x/c 오프셋 δ로 정의합니다. 흰 사각형(y = 3.10)은 δ = 0으로 고정되고, 빨간 점 3개(y = 10.87, 20.0, 29.38)가 움직입니다. 원본 스파의 x/c는 스팬 방향으로 변하므로 상수 x/c로 정의하면 δ = 0에서 원본이 재현되지 않습니다. 리브 수 N_r은 생성 리브의 수이고, 파일론 hardpoint 리브 3장은 공간에 고정된 평면이라 N_r과 별도로 항상 존재합니다. 중앙 박스는 레이아웃과 SPC를 고정하고 두께만 사이징합니다. 보강 패널은 Kenway·Martins (2014), Brooks 외 (2018)의 uCRM 구조 최적화와 같이 스티프너를 스킨에 등가로 펴서(smeared) 강성과 질량을 계산하는 방식입니다.");
}

// ================================================================== 5a. layout A vs original: airfoil-bounded
{
  const s = content("문제 정의", "03  원본 대비 변경 ① 에어포일 반영", "스파를 옮기면 웹 높이는 그 위치의 에어포일 두께로 정해진다");
  fit(s, "sections.png", 0.45, 1.42, 6.0, 5.58, "left", "top", "Four airfoil sections at y = 5, 10.87, 18, 26 m: OML, original FE skin and spar webs, variant A spars bounded by the OML, with web heights");
  tx(s, "변경안 A: 전방 δ = 0 / +0.05 / +0.05 / +0.04, 후방 δ = 0 / −0.05 / −0.06 / −0.05  (y = 3.10 / 10.87 / 20.0 / 29.38)",
    { x: 6.75, y: 1.45, w: 5.98, h: 0.5, fontSize: 11, color: K.muted });
  const rows = [
    [TH("y [m]"), TH("전방 x/c"), TH("전방 h [m]"), TH("후방 x/c"), TH("후방 h [m]")],
    ["5.00", "0.110 → 0.122", "0.95 → 1.00", "0.618 → 0.606", "0.98 → 1.00"],
    ["10.87", "0.156 → 0.206", "0.58 → 0.65", "0.703 → 0.653", "0.50 → 0.58"],
    ["18.00", "0.203 → 0.253", "0.46 → 0.49", "0.692 → 0.634", "0.37 → 0.43"],
    ["26.00", "0.307 → 0.351", "0.32 → 0.33", "0.668 → 0.614", "0.25 → 0.28"],
  ];
  s.addTable(rows, Object.assign({ x: 6.75, y: 2.0, w: 5.98, colW: [0.78, 1.33, 1.13, 1.43, 1.31], rowH: 0.34, objectName: nm("table") }, TS({ fontSize: 10.5, align: "center" })));
  tx(s, "원본 → 변경안 A", { x: 6.75, y: 3.75, w: 3, h: 0.25, fontSize: 10, color: K.muted });
  tx(s, paras(bul([
    "스파 위치 = 원본 스파 곡선 x/c + δ(y). 제어점 사이는 보간한다",
    "웹 높이 = 그 (x, y)에서 상·하부 외형 사이 거리. 별도 변수가 아니며 에어포일 두께가 자동 반영된다",
    "두 스파 모두 두꺼운 쪽(약 30 % 시위)으로 이동해 높아진다 (y = 10.87 전방 0.58 → 0.65 m)",
    "스킨은 항상 외형 위에 놓이고 (원본 FE와 같은 방식, ≤ 5 mm), 리브는 새 위치·각도의 평면으로 외형을 잘라 만든다",
  ]), { fontSize: 12 }), { x: 6.75, y: 4.1, w: 5.98, h: 2.85, paraSpaceAfter: 6, lineSpacingMultiple: 1.05 });
  s.addNotes("파란 실선이 원본 FE의 스파 웹, 붉은 점선이 변경안 A의 스파입니다. 변경안 스파는 위아래 끝이 외형 곡선에 정확히 닿도록 잘립니다. 즉 스파·리브를 움직이면 에어포일 형상이 그대로 반영됩니다.");
}

// ================================================================== 5b. layout A vs original: numbers + handling rules
{
  const s = content("문제 정의", "03  원본 대비 변경 ② 수치와 질량 처리", "변경안 A vs 원본: 구조 질량과 질량 연결이 어떻게 바뀌는가");
  const rows = [
    [TH("항목 (y > 3.10)"), TH("원본"), TH("변경안 A"), TH("변화")],
    ["상부 / 하부 스킨 면적", "81.6 / 82.3 m²", "68.6 / 69.2 m²", "−15.9 %"],
    ["전방 / 후방 스파 면적", "17.6 / 14.3 m²", "19.0 / 15.7 m²", "+7.8 / +9.9 %"],
    ["리브 면적 (개수)", "83.3 m² (43)", "60.3 m² (34)", "−27.7 %"],
    [LB("구조 질량, 같은 두께"), LB("8,450 kg"), LB("7,226 kg"), LB("−14.5 %")],
    ["날개 박스 부피", "61.66 m³", "55.03 m³", "−10.8 %"],
    ["연료 질량 (스팬 분포 고정)", "55.0 t (43 베이)", "55.0 t (36 베이)", "0 %"],
  ];
  s.addTable(rows, Object.assign({ x: 0.6, y: 1.5, w: 6.35, colW: [2.45, 1.35, 1.35, 1.2], rowH: 0.5, objectName: nm("table") }, TS({ fontSize: 12 })));
  tx(s, "같은 두께에서 기하만 바꾼 값이다. 강도·플러터는 아직 확인하지 않았다.", { x: 0.6, y: 5.1, w: 6.35, h: 0.3, fontSize: 11, color: K.muted });
  const rules = [
    [TH("대상"), TH("레이아웃이 바뀔 때의 규칙")],
    [LB("중앙 박스·SPC"), "레이아웃·SPC 고정, 두께만 사이징 변수"],
    [LB("엔진", HEX.accent4), "질량·허브·마운트 웹·파일론 리브 평면 3장을 원본 좌표에 고정"],
    [LB("앞·뒷전 장치", "7B4F9E"), "원본 좌표에 고정, 같은 y의 새 스파 절점에 연결"],
    [LB("연료", "2E78B5"), "원본 스팬 방향 분포 고정 (55.0 t), 새 베이로 다시 나눔"],
    [LB("공력"), "외형 고정이므로 그대로, 스플라인만 다시 생성"],
  ];
  s.addTable(rules, Object.assign({ x: 7.15, y: 1.5, w: 5.58, colW: [1.5, 4.08], rowH: 0.58, objectName: nm("table") }, TS({ fontSize: 12 })));
  rrect(s, 0.6, 5.6, 12.13, 1.2, "FBEFEC", null);
  tx(s, "**원본과 같은 비행기를 유지한다**: 엔진·앞뒷전 질량은 원본 좌표에, 연료는 원본 스팬 분포에 고정한다. 레이아웃이 바꾸는 것은 구조와 연결 절점뿐이다.",
    { x: 0.85, y: 5.6, w: 11.7, h: 1.2, fontSize: 14, valign: "middle", lineSpacingMultiple: 1.1 });
  s.addNotes("변경안 A는 스파를 안쪽으로 모으고 리브를 34개로 줄인 예시입니다. 같은 두께에서 구조 질량이 14.5 % 줄어듭니다. 연료는 용량 제약 없이 원본의 스팬 방향 분포를 그대로 쓰므로 총량 55 t이 유지됩니다. 엔진 연결점은 공간에 고정된 리브 평면 위에서만 움직이고(0.28 m), 마운트 웹은 움직이지 않습니다.");
}

// ================================================================== 5c. masses fixed in space
{
  const s = content("문제 정의", "03  원본 대비 변경 ③ 공간에 고정된 질량", "엔진·앞뒷전은 공간에 고정, 연료는 스팬 분포를 고정");
  fit(s, "fixed_masses.png", 0.45, 1.4, 4.3, 5.6, "left", "top", "Zoom on y = 6.3 to 14.6 m: original and variant A spars and ribs, pylon hard-point rib planes, engine mount web, engine hub and LE/TE masses fixed in space with original and re-made RBE3 links");
  tx(s, "엔진: 허브·마운트 웹·파일론 리브 평면 3장을 원본 좌표에 고정", { x: 5.0, y: 1.45, w: 7.73, h: 0.32, fontSize: 14, bold: true, color: K.ai });
  tx(s, paras(bul([
    "엔진 허브·마운트 웹과, 원본 장착점을 지나는 **리브 평면 3장**은 움직이지 않는다. 생성 리브는 그 사이를 채운다",
    "스파가 움직이면 연결점은 고정 평면 위에서만 이동한다 (변경안 A: 0.28 m). 앞·뒷전 질량도 같은 y의 새 스파 절점에 연결한다",
    "전방 스파는 마운트 웹을 넘을 수 없다 → **최소 간격을 기하 제약**으로 둔다 (원본 0.40 m, 변경안 A 0.05 m)",
  ]), { fontSize: 13 }), { x: 5.0, y: 1.9, w: 7.73, h: 2.45, paraSpaceAfter: 9, lineSpacingMultiple: 1.08 });
  hline(s, 5.0, 4.45, 7.73, "D5DBE1");
  tx(s, "연료: 원본의 스팬 방향 분포를 고정", { x: 5.0, y: 4.53, w: 7.73, h: 0.32, fontSize: 14, bold: true, color: K.ai });
  fit(s, "fuel_span.png", 5.0, 4.9, 5.25, 2.05, "left", "middle", "Left: cumulative spanwise fuel mass, original 43 CONM2 and variant A 36 bays on the same curve. Right: fuel CG x/c per bay, original and variant A");
  tx(s, paras(bul([
    "총 55.0 t 그대로, 베이 43 → 36",
    "누적 분포가 같은 곡선 위",
    "시위 방향 위치는 새 박스를 따른다 (전체 CG Δx = −0.01 m)",
    "용량 제약은 두지 않음",
  ]), { fontSize: 11 }), { x: 10.35, y: 4.95, w: 2.38, h: 1.95, paraSpaceAfter: 3 });
  s.addNotes("왼쪽 그림의 회색 선이 원본 RBE3, 붉은 선이 변경안 A의 엔진 RBE3, 보라색 선이 앞뒷전 RBE3입니다. 엔진 허브(별), 13개 엔진 점질량, 마운트 웹(검은 선), 앞뒷전 질량(보라 사각형)은 모두 원본 좌표 그대로입니다. 연료는 원본 베이별 질량을 베이 안에 부피 비례로 펴서 스팬 방향 선밀도 λ(y)를 만들고, 새 레이아웃에서는 각 스팬 위치의 λ(y)dy를 새 박스 단면에 부피 비례로 나눈 뒤 베이별로 합칩니다. 참고: 변경안 A는 바깥쪽 박스가 얇아져 y > 22 m 베이의 환산 밀도가 812–852 kg/m³로 제트 연료 밀도(약 800 kg/m³)를 넘습니다. 용량 제약을 두지 않으므로 연료는 처방된 관성 하중 케이스로 다룹니다.");
}

// ================================================================== 6. constraints
{
  const s = content("문제 정의", "03  최적화 문제", "목적함수와 제약조건");
  eq(s, "eq_opt", 0.6, 1.5, 0.8);
  const L = (t, c) => ({ text: t, options: { bold: true, color: c } });
  const rows = [
    [TH("제약"), TH("조건"), TH("근거"), TH("계산 경로")],
    [L("플러터", HEX.accent4), cell("감쇠 g(V) < 0,  V ≤ 1.15 V_{D} (EAS), 모든 연료 조건"), "CS 25.629", "MGN f, Φ → DLM 일반화 공력 → p-k"],
    [L("발산", HEX.accent4), cell("발산 동압 q_{D} > q(1.15 V_{D})"), "CS 25.629", cell("f, Φ → Q_{hh}(0) 고유값")],
    [L("기동 강도", HEX.accent4), cell("σ_{vM} ≤ σ_{allow} = min(σ_{y}, σ_{ult} / 1.5),  n = +2.5 / −1.0 (제한하중)"), "CS 25.303 · 25.337", cell("트림 변위 u_{n} → σ = D B u_{n}")],
    [L("피로", HEX.accent4), cell("1 g 순항에서 하부 스킨 인장 σ_{1g} ≤ σ_{fat}"), "CS 25.571", cell("u_{1g} → σ (추가 해석 없음)")],
    [L("패널 좌굴", HEX.accent4), cell("σ ≤ σ_{cr}(t, h_{s}, t_{s})"), "보강판 해석식", "u → σ → KS 집계"],
    [L("돌풍", HEX.accent4), cell("1-cos 이산 돌풍, H = 9 – 107 m,  σ_{1g} + Δσ ≤ σ_{allow}"), "CS 25.341", cell("u_{1g} + 모드 중첩")],
    [L("목적함수", HEX.accent1), "구조 질량 m 최소화", "—", cell("정확식 Σ ρ (t + h_{s} t_{s} / b) A")],
  ];
  s.addTable(rows, Object.assign({ x: 0.6, y: 2.12, w: 12.13, colW: [1.45, 5.2, 1.85, 3.63], rowH: 0.4, objectName: nm("table") }, TB()));
  rrect(s, 0.6, 5.5, 12.13, 1.38, HEX.lt2, null);
  tx(s, "트림 변위 u_{n}이란?", { x: 0.9, y: 5.6, w: 4, h: 0.33, fontSize: 14, bold: true, color: K.ai });
  tx(s, paras([
    "정적 공탄성 트림 상태의 변위장: 탄성 날개에서 양력 = n·W가 되도록 받음각을 맞춘 평형 상태에서의 절점 변위.",
    "**u_{2.5g}, u_{−1g}** → 기동 응력·좌굴 제약          **u_{1g}** → 돌풍 응답의 기준 상태 (σ = σ_{1g} + Δσ_{gust})와 피로 제약",
  ], { fontSize: 13 }), { x: 0.9, y: 5.96, w: 11.6, h: 0.85, paraSpaceAfter: 4, lineSpacingMultiple: 1.1 });
  s.addNotes("제약은 uCRM-9 모델로 계산할 수 있는 것만 둡니다. 조종면 역전은 모델에 조종면이 없어 넣지 않았습니다. 강도는 제한하중에서 항복과 극한/1.5 중 작은 값을 허용치로 쓰고, 피로는 이미 계산하는 1 g 변위의 하부 스킨 인장 응력에 상한을 두는 것이라 추가 해석이 없습니다. 허용치 수치(σ_y, σ_ult, σ_fat)는 아직 정하지 않았습니다. 플러터의 비정상 공력은 DLM이며, 천음속 영향은 최종 후보를 TSD로 재확인합니다. 2.5 g와 −1 g 변위는 강도·좌굴 제약에 쓰입니다.");
}

// ================================================================== 7. baseline analysis
pres.addSection({ title: "기준 형상 해석" });
{
  const s = content("기준 형상 해석", "04  기준 형상 공탄성 해석", "기준 uCRM-9 윙박스는 플러터 여유가 −9.5 %로 제약을 만족하지 못한다");
  const freqs = ["1.629", "2.626", "3.814", "4.682"];
  for (let k = 0; k < 4; k++) {
    const y = 1.5 + k * 1.33;
    const hl = k === 1;
    tx(s, hl ? `Mode ${k + 1}  ·  ${freqs[k]} Hz  ·  플러터 모드` : `Mode ${k + 1}  ·  ${freqs[k]} Hz${k === 0 ? "  ·  1차 굽힘" : ""}`,
      { x: 0.6, y, w: 5.8, h: 0.28, fontSize: 12, bold: true, color: hl ? K.con : K.navy });
    fit(s, `mode${k + 1}.png`, 0.6, y + 0.3, 6.0, 0.98, "left", "middle", `Mode ${k + 1} shape, ${freqs[k]} Hz, colored by displacement magnitude`);
  }
  fit(s, "vg.png", 6.95, 1.45, 5.8, 3.95, "center", "top", "V-g and V-f diagram from p-k analysis, mode 2 goes unstable at 192.6 m/s EAS");
  rrect(s, 6.95, 5.5, 5.78, 1.35, "FBEFEC", null);
  tx(s, "−9.5 %", { x: 7.15, y: 5.58, w: 2.0, h: 0.75, fontSize: 34, bold: true, color: K.con, valign: "middle" });
  tx(s, "플러터 여유", { x: 7.15, y: 6.33, w: 2.0, h: 0.3, fontSize: 11, color: K.con });
  tx(s, paras([
    "V_{F} = 192.6 < 1.15 V_{D} = 212.8 m/s EAS",
    "2번 모드 계열, 2.548 Hz에서 불안정",
    "발산: 해석 속도 범위 내 발생하지 않음",
  ], { fontSize: 12 }), { x: 9.25, y: 5.62, w: 3.4, h: 1.15, paraSpaceAfter: 3 });
  tx(s, "FLAAP (DLM + p-k), M 0.85, ρ = 0.3494 kg/m³, 모드 10개. 색: 정규화한 변위 크기, 회색 선: 변형 전 외곽.",
    { x: 0.6, y: 6.82, w: 6.2, h: 0.22, fontSize: 9, color: K.muted });
  s.addNotes("기준 형상만으로도 플러터 제약을 9.5 % 위반합니다. 최적설계는 질량을 줄이면서 이 여유도 회복해야 합니다.");
}

// ================================================================== 8. framework
pres.addSection({ title: "제안 방법" });
{
  const s = content("제안 방법", "05  제안 프레임워크", "생성형 모델 · MGN 대리모델 · 정확 미분 물리의 닫힌 설계 루프");
  fit(s, "framework.png", 0.6, 1.42, 12.13, 5.58, "center", "top", "Framework: generative model, remesher, MeshGraphNets surrogate, exact differentiable physics and optimisation online; data generation, training and verification offline");
  s.addNotes("위쪽이 온라인 설계 루프, 아래쪽이 오프라인 데이터 생성·학습·검증입니다. 빨간 점선이 제약 기울기로 생성 모델을 안내하는 경로입니다.");
}

// ================================================================== 9. MGN I/O
{
  const s = content("제안 방법", "05  MGN 대리모델 입출력", "MGN은 스칼라가 아니라 모드와 변위장을 예측한다");
  const cy = 1.6, ch = 3.25;
  rrect(s, 0.6, cy, 4.0, ch, null, HEX.accent5);
  tag(s, "입력: 구조 그래프 G", 0.85, cy + 0.2, 2.3, K.tool);
  tx(s, paras([
    "**노드**  좌표, 부재 유형, SPC (대칭면 고정 · y = 3.10 z · 리브 04 x), RBE3로 분배된 엔진·앞뒷전·연료 질량",
    "**요소 / 엣지**  t, h_{s}, t_{s}, 상대 위치 벡터",
    "**전역**  연료 조건",
  ], { fontSize: 12.5 }), { x: 0.85, y: cy + 0.7, w: 3.55, h: ch - 0.85, paraSpaceAfter: 8, lineSpacingMultiple: 1.1 });
  tx(s, "비정상 공력은 입력도 출력도 아니다: 외형이 고정이라 설계와 무관하므로 한 번만 정확히 계산한다", { x: 0.85, y: cy + ch - 0.95, w: 3.55, h: 0.8, fontSize: 10.5, color: K.muted, valign: "bottom" });
  arrowR(s, 4.7, cy + ch / 2, 0.5);
  rrect(s, 5.3, cy, 2.75, ch, "FDF4E8", HEX.accent2);
  tx(s, "MeshGraphNets", { x: 5.3, y: cy + 0.25, w: 2.75, h: 0.4, fontSize: 16, bold: true, color: K.ai, align: "center" });
  tx(s, paras(["인코더", "메시지 전달 × L", "디코더 (노드별)"], { fontSize: 12.5, align: "center" }), { x: 5.3, y: cy + 0.9, w: 2.75, h: 1.2, paraSpaceAfter: 6 });
  tx(s, "[4]", { x: 5.3, y: cy + ch - 0.45, w: 2.75, h: 0.3, fontSize: 10, color: K.muted, align: "center" });
  arrowR(s, 8.15, cy + ch / 2, 0.5);
  rrect(s, 8.75, cy, 3.98, ch, null, HEX.accent2);
  tag(s, "출력", 9.0, cy + 0.2, 1.0, K.ai);
  tx(s, paras([
    "**f_{1} … f_{10}**  고유진동수",
    "**Φ_{1} … Φ_{10}**  모드형상 (6자유도, 질량 정규화)",
    "**u_{2.5g}, u_{−1g}, u_{1g}**  트림 변위 (6자유도)",
  ], { fontSize: 12.5 }), { x: 9.0, y: cy + 0.7, w: 3.55, h: 1.6, paraSpaceAfter: 8, lineSpacingMultiple: 1.1 });
  fit(s, "mode1.png", 9.0, cy + 2.4, 3.55, 0.75, "center", "middle", "Example mode shape output");
  tx(s, "학습 손실", { x: 0.6, y: 5.07, w: 3, h: 0.32, fontSize: 14, bold: true, color: K.navy });
  eq(s, "eq_loss", 0.6, 5.45, 0.62);
  tx(s, "변형률 항 B(û − u)로 응력 민감 성분 강조, 모드는 MAC 정렬 후 비교", { x: 0.6, y: 6.1, w: 6.6, h: 0.6, fontSize: 11, color: K.muted });
  rrect(s, 7.45, 5.0, 5.28, 1.85, HEX.lt2, null);
  tx(s, "왜 변위를 배우는가", { x: 7.7, y: 5.12, w: 4.8, h: 0.32, fontSize: 14, bold: true, color: K.ai });
  tx(s, paras(bul([
    "응력·좌굴·돌풍이 같은 u, Φ에서 계산되어 제약끼리 일관됨",
    "모드 교차로 불연속한 V_{F}를 직접 회귀하지 않음 (p-k가 처리)",
    "출력은 모두 정적·고유치 해: 시간적분 없음, 돌풍은 물리 계층의 모드 중첩",
  ]), { fontSize: 12 }), { x: 7.7, y: 5.5, w: 4.9, h: 1.3, paraSpaceAfter: 4 });
  s.addNotes("입력은 리메셔가 만든 그래프, 출력은 모드와 트림 변위입니다. V_F는 보조 라벨로만 씁니다. MGN은 설계에 따라 바뀌는 구조 연산자만 대신합니다. 모드는 순수 구조 문제의 해이고, 트림 변위는 고정된 비행 조건(2.5 g, −1 g)의 정적 공탄성 해입니다. 외형이 고정이므로 비정상 공력(DLM 공력 영향계수)은 설계와 무관하여 한 번만 정확히 계산하고, 플러터·돌풍 응답은 그 위에서 미분 가능한 물리 계층이 계산합니다. 돌풍 응답의 시간 이력도 MGN이 아니라 모드 중첩으로 얻습니다.");
}

// ================================================================== 10. exact differentiable physics
{
  const s = content("제안 방법", "05  정확 미분 물리 계층", "예측된 f, Φ, u로부터 모든 제약을 정확한 식으로 계산한다");
  const rowsP = [
    [KH.calc, "응력 · 좌굴", ["eq_stress", "eq_stress_g"], "B_{e}: CQUADR 변형률-변위 행렬,  KS: Kreisselmeier–Steinhauser 집계 [8]"],
    [KH.con, "플러터 · 발산", ["eq_flutter", "eq_flutter_g"], "Q_{aa}(k): DLM 공력영향계수 [5], 외형 고정이므로 1회 계산 후 재사용,  G: 구조-공력 스플라인,  p-k [6]"],
    [KH.ai, "돌풍", ["eq_gust", "eq_gust_s"], "η_{i}(t): 모드 좌표 응답,  σ_{1g}: u_{1g}에서 계산한 1 g 기준 응력"],
    [KH.gen, "질량", ["eq_mass"], "근사 없는 정확식, 대리모델을 거치지 않음"],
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
  tx(s, "모든 연산이 미분 가능  →  ∂(m, g_{F}, g_{D}, g_{σ}, g_{b}, g_{G}) / ∂(t, h_{s}, t_{s}, 절점좌표)  →  생성 모델 안내", { x: 0.85, y: 6.42, w: 11.7, h: 0.48, fontSize: 13, bold: true, color: "FFFFFF", valign: "middle" });
  s.addNotes("공력 행렬은 외형이 고정이라 한 번만 계산합니다. 모드만 바뀌므로 일반화 공력 행렬은 행렬곱으로 즉시 갱신됩니다.");
}

// ================================================================== 11. optimisation loop
{
  const s = content("제안 방법", "05  최적화 루프와 검증", "생성 → 예측 → 정확 평가 → 기울기 안내, 최종 후보는 고충실도로 검증");
  const steps = [
    [KH.gen, "생성", "z → 설계 x\n리브 수: 다중 샘플"],
    [KH.tool, "리메싱", "x → 쉘 메쉬\n→ 그래프 G"],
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
    [KH.tool, "고충실도 검증", ["top-k를 FE + FLAAP으로 재해석", "모든 제약 여유를 대리모델 없이 확인", "천음속 영향은 TSD로 재확인"]],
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

// ================================================================== 12. comparison design
pres.addSection({ title: "검증 계획" });
{
  const s = content("검증 계획", "06  비교 설계", "동일한 FE 예산에서 파라메트릭 레이아웃 + 베이지안 최적화와 비교");
  const B = (t) => ({ text: t, options: { bold: true } });
  const rows = [
    [TH("항목"), TH("제안 방법"), TH("기준 방법")],
    [B("설계 표현"), "생성형 레이아웃 (리브 수·각도, 스파 제어점) + 패널 사이징", "파라메트릭 레이아웃 6변수 + 패널 사이징"],
    [B("탐색"), "생성 샘플링 + 제약 기울기 안내", "베이지안 최적화 (외부 루프) + 기울기 사이징 (내부 루프)"],
    [B("평가"), "MGN + 정확 미분 물리, top-k만 FE + FLAAP", "매 평가마다 FE + FLAAP"],
    [B("FE 예산"), cell("학습 데이터 생성 + 검증 포함 총 N_{FE}회"), cell("동일 N_{FE}회")],
  ];
  s.addTable(rows, Object.assign({ x: 0.6, y: 1.6, w: 12.13, colW: [1.7, 5.3, 5.13], rowH: 0.5, objectName: nm("table") }, TB(), { fontSize: 13 }));
  tx(s, "평가 지표", { x: 0.6, y: 4.38, w: 3, h: 0.35, fontSize: 15, bold: true, color: K.navy });
  const m = [
    [KH.gen, "최종 질량", "FE + FLAAP 재검증 후의 질량"],
    [KH.con, "제약 만족", "모든 하중배수·연료 조건의 여유"],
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

// ================================================================== 13. status
pres.addSection({ title: "진행 현황" });
{
  const s = content("진행 현황", "07  진행 현황 및 향후 계획", "기준 해석과 프레임워크 정의는 완료, 데이터 생성이 다음 단계");
  const cols = [
    [KH.gen, "완료", [
      "uCRM-9 coarse FE 모델 파싱, PSHELL 242개 부재 매핑",
      "FLAAP DLM + p-k 기준 해석: V_{F} = 192.6 m/s EAS, 발산 없음",
      "모드형상 10개 추출 및 시각화",
      "프레임워크·MGN 입출력·물리 계층 정의",
    ]],
    [KH.ai, "진행 중", [
      "정적 공탄성 트림 변위 (2.5 / −1 / 1 g) 라벨 생성 (FLAAP)",
      "FLAAP 공력 행렬 (Q_{aa}, 스플라인) 출력 검증",
    ]],
    [KH.tool, "예정", [
      "레이아웃 리메셔 구현",
      "학습 데이터 생성 및 MGN 학습",
      "생성 모델 구조 선정",
      "매칭 포인트 플러터 재계산",
      "최종 후보의 TSD 천음속 재확인",
      "베이지안 최적화 기준 방법 비교",
    ]],
  ];
  cols.forEach(([col, head, body], i) => {
    const x = 0.6 + i * 4.1, y = 1.62, w = 3.93, h = 3.75;
    rrect(s, x, y, w, h, null, "D5DBE1");
    tag(s, head, x + 0.25, y + 0.22, 1.2, col);
    tx(s, paras(bul(body), { fontSize: 13 }), { x: x + 0.25, y: y + 0.8, w: w - 0.5, h: h - 1.0, paraSpaceAfter: 8, lineSpacingMultiple: 1.05 });
  });
  rrect(s, 0.6, 5.62, 12.13, 1.25, HEX.dk2, null);
  tx(s, "요약", { x: 0.9, y: 5.75, w: 2, h: 0.35, fontSize: 14, bold: true, color: HEX.accent6 });
  tx(s, paras([
    "고정 외형 내부에서 리브·스파 레이아웃과 사이징을 함께 설계하는 공탄성 생성설계",
    "MGN은 모드·변위장을 예측하고, 모든 제약은 정확 미분 물리로 계산 → 동일 FE 예산에서 기준 방법과 비교",
  ], { fontSize: 13, color: "FFFFFF" }), { x: 0.9, y: 6.1, w: 11.6, h: 0.7, paraSpaceAfter: 2 });
  s.addNotes("현재 트림 변위 라벨과 공력 행렬 출력이 진행 중이며, 이후 리메셔와 데이터 생성으로 넘어갑니다.");
}

// ================================================================== 14. references
{
  const s = content("진행 현황", "참고문헌", "참고문헌");
  const refs = [
    "Brooks, T. R., Kenway, G. K. W., Martins, J. R. R. A., \"Benchmark aerostructural models for the study of transonic aircraft wings,\" AIAA Journal, 56(7), 2840–2855, 2018.",
    "Kenway, G. K. W., Martins, J. R. R. A., \"Multipoint high-fidelity aerostructural optimization of a transport aircraft configuration,\" Journal of Aircraft, 51(1), 144–160, 2014.",
    "Jonsson, E., Riso, C., Lupp, C. A., Cesnik, C. E. S., Martins, J. R. R. A., Epureanu, B. I., \"Flutter and post-flutter constraints in aircraft design optimization,\" Progress in Aerospace Sciences, 109, 100537, 2019.",
    "Pfaff, T., Fortunato, M., Sanchez-Gonzalez, A., Battaglia, P. W., \"Learning mesh-based simulation with graph networks,\" ICLR, 2021.",
    "Albano, E., Rodden, W. P., \"A doublet-lattice method for calculating lift distributions on oscillating surfaces in subsonic flows,\" AIAA Journal, 7(2), 279–285, 1969.",
    "Hassig, H. J., \"An approximate true damping solution of the flutter equation by determinant iteration,\" Journal of Aircraft, 8(11), 885–889, 1971.",
    "EASA, Certification Specifications for Large Aeroplanes (CS-25): CS 25.303, CS 25.337, CS 25.341, CS 25.571, CS 25.629.",
    "Kreisselmeier, G., Steinhauser, R., \"Systematic control design by optimizing a vector performance index,\" IFAC Proceedings Volumes, 12(7), 113–117, 1979.",
    "Klimmek, T., \"Parametric set-up of a structural model for FERMAT configuration for aeroelastic and loads analysis,\" Journal of Aeroelasticity and Structural Dynamics, 3(2), 31–49, 2014.",
    "Carvalho, F., Voß, A., Mariani, R., \"Set-up of a generic aeroelastic simulation model for demonstration and software testing purposes,\" DLR elib 216705, 2025.",
  ];
  tx(s, refs.map((r, i) => ({ text: `[${i + 1}]  ${r}`, options: { breakLine: i < refs.length - 1, fontSize: 11.5, color: HEX.dk1 } })),
    { x: 0.6, y: 1.55, w: 12.1, h: 5.35, paraSpaceAfter: 8, lineSpacingMultiple: 1.05 });
}

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
