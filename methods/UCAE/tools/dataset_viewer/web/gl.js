// 3D view, plain WebGL2: a mesh with its conditions (quadratic tetrahedra, arrays C, tri, te, part, body),
// or any sample as faces or points (arrays X, faces, edges).
const VS = `#version 300 es
in vec3 p; in vec4 c; uniform mat4 M, V; uniform float size, world; out vec3 q; out vec4 k;
void main(){ vec4 e = V*vec4(p,1.); q = e.xyz; k = c; gl_Position = M*e; gl_PointSize = world > 0. ? clamp(world/max(-e.z,1e-30), 1.5, 64.) : size; }`;
const FS = `#version 300 es
precision highp float; in vec3 q; in vec4 k; uniform int flat_; out vec4 o;
void main(){ if(flat_>=2){ vec2 d = gl_PointCoord-.5; float r = dot(d,d); if(r>.25) discard; o = flat_==3 ? vec4(k.rgb*(1.06-1.2*r),k.a) : k; return; } if(flat_==1){ o = k; return; }
 vec3 n = normalize(cross(dFdx(q),dFdy(q))); float l = .50+.42*abs(n.z)+.10*max(dot(n,normalize(vec3(-.4,.8,.45))),0.); o = vec4(k.rgb*l,k.a); }`;
const sub = (a, b) => [a[0]-b[0], a[1]-b[1], a[2]-b[2]], dot = (a, b) => a[0]*b[0]+a[1]*b[1]+a[2]*b[2], cross = (a, b) => [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]];
const norm = a => Math.hypot(...a), unit = a => { const n = norm(a) || 1; return [a[0]/n, a[1]/n, a[2]/n]; }, add = (a, b, k = 1) => [a[0]+k*b[0], a[1]+k*b[1], a[2]+k*b[2]];
const FACE = [[0, 2, 1, 6, 5, 4], [0, 1, 3, 4, 8, 7], [1, 2, 3, 5, 9, 8], [2, 0, 3, 6, 7, 9]];
const SUB = [[0, 3, 5], [3, 1, 4], [5, 4, 2], [3, 4, 5]], SEG = [0, 3, 3, 1, 1, 4, 4, 2, 2, 5, 5, 0];
export class View {
  constructor(canvas) {
    this.cv = canvas; const g = this.g = canvas.getContext('webgl2', {alpha: false, antialias: true, preserveDrawingBuffer: true}); if (!g) throw new Error('이 브라우저는 WebGL2를 지원하지 않습니다.');
    const sh = (t, s) => { const x = g.createShader(t); g.shaderSource(x, s); g.compileShader(x); if (!g.getShaderParameter(x, g.COMPILE_STATUS)) throw new Error(g.getShaderInfoLog(x)); return x; };
    const P = this.P = g.createProgram(); g.attachShader(P, sh(g.VERTEX_SHADER, VS)); g.attachShader(P, sh(g.FRAGMENT_SHADER, FS)); g.bindAttribLocation(P, 0, 'p'); g.bindAttribLocation(P, 1, 'c'); g.linkProgram(P); this.u = Object.fromEntries(['M', 'V', 'size', 'world', 'flat_'].map(k => [k, g.getUniformLocation(P, k)]));
    this.buf = {}; for (const k of ['face', 'edge', 'point', 'dot', 'mark', 'arrow']) { const v = g.createVertexArray(), p = g.createBuffer(), c = g.createBuffer(); g.bindVertexArray(v); g.bindBuffer(g.ARRAY_BUFFER, p); g.enableVertexAttribArray(0); g.vertexAttribPointer(0, 3, g.FLOAT, false, 0, 0); g.bindBuffer(g.ARRAY_BUFFER, c); g.enableVertexAttribArray(1); g.vertexAttribPointer(1, 4, g.UNSIGNED_BYTE, true, 0, 0); this.buf[k] = {v, p, c, n: 0}; }
    this.R = [1, 0, 0, 0, 1, 0, 0, 0, 1]; this.pan = [0, 0]; this.zoom = 1; this.edges = true; this.bg = [1, 1, 1]; this.look('iso'); this.mouse(); new ResizeObserver(() => this.draw()).observe(canvas);
  }
  upload(k, p, c) { const g = this.g, b = this.buf[k]; g.bindVertexArray(null); g.bindBuffer(g.ARRAY_BUFFER, b.p); g.bufferData(g.ARRAY_BUFFER, p, g.DYNAMIC_DRAW); g.bindBuffer(g.ARRAY_BUFFER, b.c); g.bufferData(g.ARRAY_BUFFER, c, g.DYNAMIC_DRAW); b.n = p.length/3; }
  // ---- camera. R: rows = right, up, towards the viewer, z of the model is up
  look(w) { const t = {iso: [1, -1.5, .9], x: [1, 0, 0], y: [0, -1, 0], z: [0, 0, 1]}[w] || w, b = unit(t), u = w === 'z' ? [0, 1, 0] : [0, 0, 1], r = unit(cross(u, b)); this.R = [...r, ...cross(b, r), ...b]; this.pan = [0, 0]; this.zoom = 1; this.draw(); }
  mouse() {
    const c = this.cv; let m = null; c.oncontextmenu = e => e.preventDefault();
    c.onpointerdown = e => { m = {x: e.clientX, y: e.clientY, b: e.button || (e.shiftKey ? 2 : 0), d: 0}; c.setPointerCapture(e.pointerId); };
    c.onpointermove = e => { if (!m) return; const dx = e.clientX-m.x, dy = e.clientY-m.y; m.x = e.clientX; m.y = e.clientY; m.d += Math.abs(dx)+Math.abs(dy); const h = c.clientHeight; if (m.b) { this.pan[0] += dx/h/this.zoom; this.pan[1] -= dy/h/this.zoom; } else this.turn(dx*.008, dy*.008); this.draw(); };
    c.onpointerup = e => { if (m && m.d < 4 && m.b === 0 && this.onpick) { const r = c.getBoundingClientRect(); this.onpick(this.pick(e.clientX-r.left, e.clientY-r.top), e.clientX-r.left, e.clientY-r.top); } m = null; };
    c.addEventListener('wheel', e => { e.preventDefault(); this.zoom = Math.min(60, Math.max(.2, this.zoom*Math.exp(-e.deltaY*.0012))); this.draw(); }, {passive: false});
  }
  turn(a, b) {
    let [r, u, f] = [this.R.slice(0, 3), this.R.slice(3, 6), this.R.slice(6)]; const rot = (v, k, t) => { const c = Math.cos(t), s = Math.sin(t), x = cross(k, v), d = dot(k, v)*(1-c); return [0, 1, 2].map(i => v[i]*c+x[i]*s+k[i]*d); };
    [r, u, f] = [r, u, f].map(v => rot(rot(v, u, -a), r, -b)); f = unit(f); r = unit(cross(u, f)); this.R = [...r, ...cross(f, r), ...f];
  }
  matrices() {
    const w = this.cv.clientWidth || 1, h = this.cv.clientHeight || 1, D = this.D || 1, c = this.center || [0, 0, 0], R = this.R, fov = .42, d = D*(.62+(this.spread || 0))/Math.tan(fov/2)/this.zoom, s = 2*d*Math.tan(fov/2);
    const wide = Math.max(1, 1.25*h/w), dd = d*wide, V = [R[0], R[3], R[6], 0, R[1], R[4], R[7], 0, R[2], R[5], R[8], 0, -dot(R.slice(0, 3), c)+this.pan[0]*s*wide*this.zoom/this.zoom, -dot(R.slice(3, 6), c)+this.pan[1]*s*wide, -dot(R.slice(6), c)-dd, 1];
    const n = Math.max(dd-2.2*D, dd*.02), f = dd+2.2*D, t = 1/Math.tan(fov/2), M = [t*h/w, 0, 0, 0, 0, t, 0, 0, 0, 0, (f+n)/(n-f), -1, 0, 0, 2*f*n/(n-f), 0]; return {M, V, w, h, t};
  }
  // ---- mesh. color(kind, index of the surface triangle or -1, element, node) -> [r, g, b]
  setMesh(a) {
    this.a = a; this.def = null; this.shown = null; for (const k in this.buf) this.buf[k].n = 0; const X = a.X, N = X.length/3, lo = [1e30, 1e30, 1e30], hi = [-1e30, -1e30, -1e30]; for (let i = 0; i < 3*N; i++) { const k = i%3; if (X[i] < lo[k]) lo[k] = X[i]; if (X[i] > hi[k]) hi[k] = X[i]; } this.lo = lo; this.hi = hi; this.center = add(lo, hi).map(v => v/2); this.D = norm(sub(hi, lo)) || 1;
    if (!a.C) { this.off = [[0, 0, 0]]; this.spread = 0; this.groups = 1; return; }
    const key = this.key = (p, q, r) => { if (p > q) [p, q] = [q, p]; if (q > r) [q, r] = [r, q]; if (p > q) [p, q] = [q, p]; return (p*N+q)*N+r; }; this.surf = new Map(); for (let t = 0; t < a.tri.length; t += 6) this.surf.set(key(a.tri[t], a.tri[t+1], a.tri[t+2]), t/6);
    // group = body where there are several bodies, else part: used to move the pieces apart
    const nb = Math.max(...a.body)+1; this.group = nb > 1 ? a.body : a.part.map(p => p-1); const n = Math.max(...this.group)+1, s = Array.from({length: n}, () => [0, 0, 0, 0]); for (let e = 0; e < this.group.length; e++) { const q = s[this.group[e]], i = 3*a.C[10*e]; q[0] += X[i]; q[1] += X[i+1]; q[2] += X[i+2]; q[3]++; }
    const ax = hi.map((v, k) => v-lo[k]), L = ax.indexOf(Math.max(...ax)), C = s.map(q => q[3] ? [q[0]/q[3], q[1]/q[3], q[2]/q[3]] : this.center); const o = C.map((v, i) => i).sort((i, j) => C[i][L]-C[j][L] || i-j); this.way = C.map((v, i) => { const w = sub(v, this.center).map(x => 1.6*x); if (norm(w) < .15*this.D) w[L] += (o.indexOf(i)-(n-1)/2)*.45*this.D; return w; }); this.groups = n;
  }
  build({color, cut = null, hidden = new Set(), apart = 0}) {
    const a = this.a; if (!a) return; const Z = this.def || new Float32Array(a.X.length),  {X, C, tri, te, part} = a, faces = [], own = [], sid = [], all = !cut && !hidden.size;
    if (all) for (let t = 0; t < te.length; t++) { faces.push(tri.subarray(6*t, 6*t+6)); own.push(te[t]); sid.push(t); }
    else {
      const seen = new Map(), ne = te && C.length/10; for (let e = 0; e < ne; e++) {
        if (hidden.has(part[e])) continue; if (cut) { let s = 0; for (let k = 0; k < 4; k++) s += X[3*C[10*e+k]+cut.axis]; if ((s/4-cut.at)*cut.side > 0) continue; }
        for (let f = 0; f < 4; f++) { const F = FACE[f], k = this.key(C[10*e+F[0]], C[10*e+F[1]], C[10*e+F[2]]); if (seen.has(k)) seen.delete(k); else seen.set(k, 4*e+f); } }
      for (const [k, v] of seen) { const e = v>>2, F = FACE[v&3], t = this.surf.get(k); faces.push(t === undefined ? F.map(j => C[10*e+j]) : tri.subarray(6*t, 6*t+6)); own.push(e); sid.push(t === undefined ? -1 : t); }
    }
    const n = faces.length, p = new Float32Array(n*36), c = new Uint8Array(n*48), q = new Float32Array(n*36), d = new Uint8Array(n*48), ec = this.edgeColor || [60, 60, 60, 110]; let i = 0, j = 0, u = 0, v = 0; const off = this.way.map(w => w.map(x => x*apart)); this.off = off; this.spread = off.length > 1 ? Math.max(...off.map(norm))/this.D : 0;
    for (let t = 0; t < n; t++) { const F = faces[t], e = own[t], o = off[this.group[e]]; const col = F.length && Array.from(F, m => color(sid[t], e, m)); for (const s of SUB) for (const k of s) { const m = 3*F[k]; p[i++] = X[m]+o[0]+Z[m]; p[i++] = X[m+1]+o[1]+Z[m+1]; p[i++] = X[m+2]+o[2]+Z[m+2]; const w = col[k]; c[j++] = w[0]; c[j++] = w[1]; c[j++] = w[2]; c[j++] = 255; }
      for (const k of SEG) { const m = 3*F[k]; q[u++] = X[m]+o[0]+Z[m]; q[u++] = X[m+1]+o[1]+Z[m+1]; q[u++] = X[m+2]+o[2]+Z[m+2]; d[v++] = ec[0]; d[v++] = ec[1]; d[v++] = ec[2]; d[v++] = ec[3]; } }
    this.upload('face', p, c); this.upload('edge', q, d); this.shown = {p, own, sid, faces, per: 36};
  }
  // ---- any sample. mode 'faces' (a.faces) or 'points'; rgb: Uint8Array of 3 per node; keep(node): inside the cut
  buildPlain({rgb, keep = null, mode, edges = false, size = 0}) {
    const a = this.a; if (!a) return; const X = a.X, N = X.length/3, Z = this.def || new Float32Array(3*N), on = keep && new Uint8Array(N); if (on) for (let k = 0; k < N; k++) on[k] = keep(k);
    const fill = (list, n) => { const p = new Float32Array(3*n), c = new Uint8Array(4*n); for (let i = 0; i < n; i++) { const m = list ? list[i] : i; for (let k = 0; k < 3; k++) { p[3*i+k] = X[3*m+k]+Z[3*m+k]; c[4*i+k] = rgb[3*m+k]; } c[4*i+3] = 255; } return [p, c]; };
    let faces = null, nodes = null;
    if (mode === 'faces') { const F = a.faces; if (on) { const f = new Int32Array(F.length); let n = 0; for (let t = 0; t < F.length; t += 3) if (on[F[t]] && on[F[t+1]] && on[F[t+2]]) { f[n++] = F[t]; f[n++] = F[t+1]; f[n++] = F[t+2]; } faces = f.subarray(0, n); } else faces = F; const [p, c] = fill(faces, faces.length); this.upload('face', p, c); this.buf.point.n = 0; this.shown = {p, faces, per: 9}; }
    else { if (on) { const q = new Int32Array(N); let n = 0; for (let k = 0; k < N; k++) if (on[k]) q[n++] = k; nodes = q.subarray(0, n); } const [p, c] = fill(nodes, nodes ? nodes.length : N); this.upload('point', p, c); this.buf.face.n = 0; this.shown = {p, nodes, per: 3}; }
    this.world = size; this.on = on; this.buf.edge.n = 0;
    if (edges && a.edges) { const E = a.edges, l = new Int32Array(E.length); let n = 0; for (let i = 0; i < E.length; i += 2) if (!on || (on[E[i]] && on[E[i+1]])) { l[n++] = E[i]; l[n++] = E[i+1]; } const p = new Float32Array(3*n), c = new Uint8Array(4*n), ec = this.edgeColor || [60, 60, 60, 110]; for (let i = 0; i < n; i++) { const m = 3*l[i]; p[3*i] = X[m]+Z[m]; p[3*i+1] = X[m+1]+Z[m+1]; p[3*i+2] = X[m+2]+Z[m+2]; c.set(ec, 4*i); } this.upload('edge', p, c); }
  }
  offsetAt(node) { const Z = this.def, o = this.groupAt(node); return Z ? [o[0]+Z[3*node], o[1]+Z[3*node+1], o[2]+Z[3*node+2]] : o; }
  groupAt(node) { if (!this.a.C) return this.off[0]; if (!this.nodeGroup || this.nodeGroup.a !== this.a) { const g = new Int32Array(this.a.X.length/3); this.a.C.forEach((m, k) => { g[m] = this.group[k/10|0]; }); this.nodeGroup = {a: this.a, g}; } return this.off[this.nodeGroup.g[node]]; }
  dots(nodes, col, what = 'dot') { const n = nodes.length, p = new Float32Array(n*3), c = new Uint8Array(n*4), X = this.a.X, each = typeof col === 'function'; for (let i = 0; i < n; i++) { const m = nodes[i], o = this.offsetAt(m), k = each ? col(i) : col; for (let j = 0; j < 3; j++) p[3*i+j] = X[3*m+j]+o[j]; c[4*i] = k[0]; c[4*i+1] = k[1]; c[4*i+2] = k[2]; c[4*i+3] = 255; } this.upload(what, p, c); }
  // arrows: [{from, to, col, w}], rings: [{at, axis, r, col}] (turning direction by the right hand rule)
  arrows(list, rings = []) {
    const p = [], c = [], tri = (a, b, d, k) => { p.push(...a, ...b, ...d); for (let i = 0; i < 3; i++) c.push(...k, 255); };
    const cone = (a, b, ra, rb, k, n = 10) => { const z = unit(sub(b, a)), x = unit(cross(z, Math.abs(z[0]) < .8 ? [1, 0, 0] : [0, 1, 0])), y = cross(z, x), at = (o, r, t) => add(add(o, x, r*Math.cos(t)), y, r*Math.sin(t)); for (let i = 0; i < n; i++) { const s = 2*Math.PI*i/n, t = 2*Math.PI*(i+1)/n, A = at(a, ra, s), B = at(a, ra, t), E = at(b, rb, s), F = at(b, rb, t); tri(A, B, E, k); if (rb > 0) tri(B, F, E, k); tri(a, B, A, k); } };
    const arrow = (a, b, k, w) => { const v = sub(b, a), l = norm(v), h = Math.min(.45*l, 7*w), m = add(b, unit(v), -h); if (l < 1e-12) return; cone(a, m, .62*w, .62*w, k); cone(m, b, 2.7*w, 0, k); };
    for (const q of list) arrow(q.from, q.to, q.col, q.w);
    for (const q of rings) { const z = unit(q.axis), x = unit(cross(z, Math.abs(z[0]) < .8 ? [1, 0, 0] : [0, 1, 0])), y = cross(z, x), n = 40, at = i => add(add(q.at, x, q.r*Math.cos(i/n*4.9)), y, q.r*Math.sin(i/n*4.9)); for (let i = 0; i < n-4; i++) cone(at(i), at(i+1), .7*q.w, .7*q.w, q.col, 8); cone(at(n-4), at(n), 2.2*q.w, 0, q.col); if (q.half) cone(add(q.at, z, -q.half), add(q.at, z, q.half), .5*q.w, .5*q.w, q.col, 8); }
    this.upload('arrow', new Float32Array(p), new Uint8Array(c)); this.draw();
  }
  draw() { if (this.due) return; this.due = requestAnimationFrame(() => { this.due = 0; this.paint(); }); }
  paint() {
    const g = this.g, c = this.cv, r = Math.min(devicePixelRatio || 1, 2), W = Math.round(c.clientWidth*r), H = Math.round(c.clientHeight*r); if (!W || !H) return; if (c.width !== W || c.height !== H) { c.width = W; c.height = H; } g.viewport(0, 0, W, H); g.clearColor(...this.bg, 1); g.clear(g.COLOR_BUFFER_BIT|g.DEPTH_BUFFER_BIT); if (!this.a) return;
    const {M, V} = this.matrices(); g.enable(g.DEPTH_TEST); g.depthFunc(g.LEQUAL); g.enable(g.BLEND); g.blendFunc(g.SRC_ALPHA, g.ONE_MINUS_SRC_ALPHA); g.useProgram(this.P); g.uniformMatrix4fv(this.u.M, false, M); g.uniformMatrix4fv(this.u.V, false, V); g.uniform1f(this.u.size, 5*r);
    const go = (k, mode, f) => { const b = this.buf[k]; if (!b.n) return; g.uniform1i(this.u.flat_, f); g.bindVertexArray(b.v); g.drawArrays(mode, 0, b.n); };
    g.enable(g.POLYGON_OFFSET_FILL); g.polygonOffset(1, 1); go('face', g.TRIANGLES, 0); g.disable(g.POLYGON_OFFSET_FILL); if (this.edges) go('edge', g.LINES, 1); if (this.buf.point.n) { g.uniform1f(this.u.world, this.world*H/2/Math.tan(.21)); go('point', g.POINTS, 3); g.uniform1f(this.u.world, 0); } if (this.showDots) go('dot', g.POINTS, 2); if (this.buf.mark.n) { g.disable(g.DEPTH_TEST); g.uniform1f(this.u.size, 12*r); go('mark', g.POINTS, 2); g.enable(g.DEPTH_TEST); } go('arrow', g.TRIANGLES, 0); this.onpaint && this.onpaint(this.R);
  }
  project(x) { const {M, V, w, h} = this.matrices(), e = [0, 1, 2].map(i => V[i]*x[0]+V[4+i]*x[1]+V[8+i]*x[2]+V[12+i]), k = -e[2]; return [(M[0]*e[0]/k+1)/2*w, (1-M[5]*e[1]/k)/2*h, k]; }
  pick(x, y) { // nearest shown triangle or point under the pointer
    if (!this.shown) return null; const {M, V, w, h} = this.matrices(), p = this.shown.p, per = this.shown.per;
    if (per === 3) { let best = -1, score = 1e30; for (let i = 0; i < p.length; i += 3) { const a = p[i], b = p[i+1], c = p[i+2], z = -(V[2]*a+V[6]*b+V[10]*c+V[14]); if (z <= 0) continue; const u = (M[0]*(V[0]*a+V[4]*b+V[8]*c+V[12])/z+1)/2*w-x, v = (1-M[5]*(V[1]*a+V[5]*b+V[9]*c+V[13])/z)/2*h-y, r = u*u+v*v; if (r > 100) continue; const s = r < 16 ? z/this.D : 1e3+r; if (s < score) { score = s; best = i/3; } } return best < 0 ? null : {element: -1, face: -1, node: this.shown.nodes ? this.shown.nodes[best] : best}; }
    const dx = (2*x/w-1)/M[0], dy = (1-2*y/h)/M[5]; let best = null; const T = new Float64Array(9);
    for (let i = 0; i < p.length; i += 9) { for (let k = 0; k < 3; k++) { const a = p[i+3*k], b = p[i+3*k+1], c = p[i+3*k+2], z = -(V[2]*a+V[6]*b+V[10]*c+V[14]); T[3*k] = (V[0]*a+V[4]*b+V[8]*c+V[12])/z-dx; T[3*k+1] = (V[1]*a+V[5]*b+V[9]*c+V[13])/z-dy; T[3*k+2] = z; }
      const s0 = T[3]*T[7]-T[4]*T[6], s1 = T[6]*T[1]-T[7]*T[0], s2 = T[0]*T[4]-T[1]*T[3]; if ((s0 >= 0 && s1 >= 0 && s2 >= 0) || (s0 <= 0 && s1 <= 0 && s2 <= 0)) { const s = s0+s1+s2; if (!s) continue; const z = s/(s0/T[2]+s1/T[5]+s2/T[8]); if (!best || z < best.z) best = {z, i: i/per|0}; } }
    if (!best) return null; const t = best.i, F = per === 9 ? this.shown.faces.subarray(3*t, 3*t+3) : this.shown.faces[t]; let node = -1, d = 1e30; for (const m of F) { const o = this.offsetAt(m), q = this.project([0, 1, 2].map(k => this.a.X[3*m+k]+o[k])), r = Math.hypot(q[0]-x, q[1]-y); if (r < d) { d = r; node = m; } } return per === 9 ? {element: -1, face: t, node} : {element: this.shown.own[t], face: this.shown.sid[t], node};
  }
}
export {add, sub, unit, norm, cross, dot};
