// Simulates each scene and encodes a looping WebP.
// Run: node tools/render.mjs <banner|lorenz|fern|knot|tesseract> [stillFrame]
import { mkdirSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { Worker, isMainThread, parentPort, workerData } from 'node:worker_threads';
import sharp from 'sharp';

const scene = process.argv[2], still = process.argv[3];
const TAU = Math.PI * 2, { sin, cos, sqrt, floor, min, max, abs, exp } = Math;
let seed = 11;
const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;

const AMBER = [1, .56, .16], CREAM = [1, .86, .6], RED = [1, .2, .12], INDIGO = [.26, .3, .95], TEAL = [.2, .75, .8];
const mix = (a, b, t) => a.map((v, i) => v + (b[i] - v) * t);

const [W, H, N] = scene === 'banner' ? [1200, 500, 160] : [440, 440, 120];
const buf = new Float32Array(W * H * 3);

function dot(x, y, c, a) {
  const ix = floor(x), iy = floor(y);
  if (ix < 0 || iy < 0 || ix >= W - 1 || iy >= H - 1) return;
  const fx = x - ix, fy = y - iy, i = (iy * W + ix) * 3, j = i + W * 3;
  const p = (1 - fx) * (1 - fy) * a, q = fx * (1 - fy) * a, r = (1 - fx) * fy * a, s = fx * fy * a;
  for (let k = 0; k < 3; k++) { buf[i + k] += c[k] * p; buf[i + 3 + k] += c[k] * q; buf[j + k] += c[k] * r; buf[j + 3 + k] += c[k] * s; }
}
function orb(x, y, c, a, R) {
  for (let dy = -R; dy <= R; dy++) for (let dx = -R; dx <= R; dx++) dot(x + dx, y + dy, c, a * exp(-(dx * dx + dy * dy) * 3 / (R * R)));
}

// Fourth-order Runge-Kutta trajectory of a 3D flow.
function flow(f, p, dt, steps, skip = 2000) {
  const out = new Float32Array(steps * 3), add = (a, b, h) => [a[0] + b[0] * h, a[1] + b[1] * h, a[2] + b[2] * h];
  for (let i = -skip; i < steps; i++) {
    const a = f(p), b = f(add(p, a, dt / 2)), c = f(add(p, b, dt / 2)), d = f(add(p, c, dt));
    p = p.map((v, k) => v + dt / 6 * (a[k] + 2 * b[k] + 2 * c[k] + d[k]));
    if (i >= 0) out.set(p, i * 3);
  }
  return out;
}
const aizawa = ([x, y, z]) => [(z - .7) * x - 3.5 * y, 3.5 * x + (z - .7) * y, .6 + .95 * z - z ** 3 / 3 - (x * x + y * y) * (1 + .25 * z) + .1 * z * x ** 3];
const lorenz = ([x, y, z]) => [10 * (y - x), x * (28 - z) - y, x * y - 8 / 3 * z];

// Draws a turning trajectory plus comets that follow the flow. Comets fade at
// both ends of their run, which is what lets the loop close without a jump.
function attractor(tr, t, { project, base, comets, span, tint }) {
  const n = tr.length / 3, a = t * TAU, ca = cos(a), sa = sin(a);
  const at = i => { const x = tr[i * 3], y = tr[i * 3 + 1]; return [x * ca - y * sa, x * sa + y * ca, tr[i * 3 + 2]]; };
  for (let i = 0; i < n; i++) { const p = at(i), [x, y] = project(p); dot(x, y, tint(p), base * (1 - p[1] * .02)); }
  for (let c = 0; c < comets; c++) {
    const u = (t + c * .61803) % 1, start = floor((c * .7548 % 1) * (n - span * 1.2)), head = start + floor(u * span), fade = sin(u * Math.PI);
    for (let k = 0; k < 46; k++) { const i = head - k * 2; if (i < 0) break; const [x, y] = project(at(i)); dot(x, y, CREAM, fade * .5 * (1 - k / 46)); }
    const [x, y] = project(at(head)); orb(x, y, CREAM, fade * .5, 3);
  }
}

// A jellyfish-like creature. Everything is a function of t with whole-number
// cycles, so it swims in a closed loop. Units are bell radii; +y is forward.
const heart = scene === 'banner' ? flow(aizawa, [.1, 0, 0], .01, 26000) : null;
function creature(t, cx, cy, R) {
  const w = t * TAU, pulse = sin(w * 3), turn = .55 * sin(w) + .3, tilt = -.42 + .05 * sin(w + 1), pitch = .42;
  const ct = cos(turn), st = sin(turn), cp = cos(pitch), sp = sin(pitch), cr = cos(tilt), sr = sin(tilt), bob = 7 * sin(w * 3 - 1);
  const put = (x, y, z, c, a) => {
    const X = x * ct - z * st, Z = x * st + z * ct, Y = y * cp - Z * sp, D = y * sp + Z * cp, f = R * 7 / (7 - D);
    const px = X * cr - Y * sr, py = X * sr + Y * cr;
    dot(cx + px * f, cy - py * f + bob, c, a * (.8 + D * .25)); return [cx + px * f, cy - py * f + bob];
  };
  // Bell: a dome that squeezes at the rim on every pulse, with a scalloped edge.
  const bell = (u, p) => { const q = u * 1.95, r = sin(q) * (1 - .13 * pulse * u * u) * (1 + .035 * u ** 6 * cos(16 * p));
    return [r * cos(p), cos(q) * (1 + .07 * pulse) * .92 - .05 * u ** 8 * cos(16 * p), r * sin(p)]; };
  for (let i = 0; i < 15000; i++) { const u = Math.acos(1 - 1.36 * (i + .5) / 15000) / 1.95, b = bell(u, i * 2.399963); put(...b, mix(AMBER, INDIGO, u * u * .8), .11 + .12 * u ** 6); }
  for (let m = 0; m < 32; m++) for (let i = 0; i < 260; i++) { const u = i / 259; put(...bell(u, m / 32 * TAU), mix(CREAM, TEAL, u ** 2 * .8), (m % 2 ? .1 : .24) * (.35 + u)); }
  for (const u of [.985, 1]) for (let i = 0; i < 2600; i++) put(...bell(u, i / 2600 * TAU), mix(AMBER, CREAM, .4), .3);
  // Crown: a four-petal rose curve wrapped onto the dome.
  for (let k = 0; k < 5; k++) for (let i = 0; i < 2200; i++) { const p = i / 2200 * TAU, u = abs(cos(2 * p)) * (.62 - k * .07); put(...bell(u, p), mix(CREAM, RED, k / 5), .3 - k * .035); }
  // Heart: an Aizawa attractor, beating with the pulse.
  const hs = .235 * (1 + .1 * pulse);
  for (let i = 0; i < heart.length; i += 3) { const a = w, x = heart[i], z = heart[i + 1]; put((x * cos(a) - z * sin(a)) * hs, .2 + (heart[i + 2] - .6) * hs, (x * sin(a) + z * cos(a)) * hs, mix(RED, AMBER, .5 + heart[i + 2] * .3), .075); }
  // Travelling waves run from the rim to the tips.
  const drift = (s, p) => [.16 * s * s * sin(3.1 * s - w * 3 + p) + .10 * s * sin(7 * s - w * 5 + p * 3), .16 * s * s * cos(2.7 * s - w * 3 + p * 2)];
  for (let m = 0; m < 32; m++) {
    const p = (m + .5) / 32 * TAU, [bx, by, bz] = bell(1, p), L = 2.0 + .75 * sin(m * 2.4);
    for (let i = 0; i < 900; i++) { const s = i / 900, [dx, dz] = drift(s * 1.7, p), k = 1 - .45 * s;
      put(bx * k + dx, by - s * L * (1 - .05 * pulse * s), bz * k + dz, mix(AMBER, INDIGO, s), .3 * (1 - s) ** .8 + .03); }
    const g = (t * 3 + m * .381966) % 1, [dx, dz] = drift(g * 1.7, p), q = put(bx * (1 - .45 * g) + dx, by - g * L * (1 - .05 * pulse * g), bz * (1 - .45 * g) + dz, CREAM, .1);
    orb(q[0], q[1], CREAM, .55 * sin(g * Math.PI), 3);
  }
  // Frilled arms: ribbons whose edge is longer than their middle, so they ruffle.
  for (let m = 0; m < 4; m++) { const p = m / 4 * TAU + .4;
    for (let j = -7; j <= 7; j++) for (let i = 0; i < 620; i++) { const s = i / 620, e = j / 7, wd = .2 * sin(Math.PI * min(1, s * 1.15 + .1)) + .03, rf = .11 * e * e * sin(26 * s - w * 4 + m + e), [dx, dz] = drift(s * 1.35, p);
      const r = .2 + .16 * s, x = r * cos(p) - e * wd * sin(p) + rf * cos(p), z = r * sin(p) + e * wd * cos(p) + rf * sin(p);
      put(x + dx, -.05 - s * 2.05 + rf * .4, z + dz, mix(mix(CREAM, RED, .55), INDIGO, s * .75), (.05 + .12 * abs(e) ** 6) * (1 - s * .7)); } }
}

const GLYPH = {
  I: 'M0 0H18V100H0Z', T: 'M0 0H60V18H39V100H21V18H0Z', L: 'M0 0H18V82H60V100H0Z',
  R: 'M0 0H48L60 12V50L48 62L60 100H41L31 64H18V100H0ZM18 18V46H42V18Z', N: 'M0 0H18L42 56V0H60V100H42L18 44V100H0Z',
  K: 'M0 0H18V38L40 0H62L36 46L64 100H42L24 64L18 74V100H0Z', O: 'M12 0H60V88L48 100H0V12ZM18 18V82H42V18Z',
  H: 'M0 0H18V40H42V0H60V100H42V58H18V100H0Z', A: 'M14 0H60V100H42V68H18V100H0V14ZM18 18V50H42V18Z',
  U: 'M0 0H18V82H42V0H60V88L48 100H0Z', D: 'M0 0H46L60 14V86L46 100H0ZM18 18V82H42V18Z',
  E: 'M0 0H60V18H18V41H50V59H18V82H60V100H0Z', S: 'M12 0H60V18H18V41H60V88L48 100H0V82H42V59H0V12Z',
};
function edges(d) {
  const out = []; let x = 0, y = 0, sx = 0, sy = 0;
  for (const [, c, args] of d.matchAll(/([MLHVZ])([^MLHVZ]*)/g)) {
    const v = args.trim().split(/ +/).map(Number); let nx = x, ny = y;
    if (c === 'M') { [x, y] = v; sx = x; sy = y; continue; }
    if (c === 'L') [nx, ny] = v; if (c === 'H') nx = v[0]; if (c === 'V') ny = v[0]; if (c === 'Z') { nx = sx; ny = sy; }
    out.push([x, y, nx, ny]); x = nx; y = ny;
  }
  return out;
}
function nameMask(text, X, Y, s) {
  const m = new Float32Array(W * H);
  let pen = X;
  [...text].forEach(ch => {
    const E = edges(GLYPH[ch]), x0 = pen;
    pen += (max(...E.map(e => e[0])) + 14) * s;
    for (let py = floor(Y); py <= Y + 100 * s; py++) for (let px = floor(x0); px <= x0 + 66 * s; px++) {
      let hit = 0;
      for (let k = 0; k < 16; k++) {
        const x = (px + (k % 4 + .5) / 4 - x0) / s, y = (py + (floor(k / 4) + .5) / 4 - Y) / s; let inside = false;
        for (const [ax, ay, bx, by] of E) if ((ay > y) !== (by > y) && x < (bx - ax) * (y - ay) / (by - ay) + ax) inside = !inside;
        hit += inside;
      }
      m[py * W + px] = max(m[py * W + px], hit / 16);
    }
  });
  return m;
}

const scenes = {
  banner() {
    const HZ = 352, CX = 898;
    const stars = Array.from({ length: 420 }, () => [rnd() * W, rnd() * HZ, rnd() ** 3, rnd() * TAU, 1 + floor(rnd() * 3), rnd()]);
    const ridge = Array.from({ length: 2 }, (_, l) => { const ph = Array.from({ length: 9 }, () => rnd() * TAU);
      return Float32Array.from({ length: W }, (_, x) => { let h = 0; for (let o = 0; o < 9; o++) h += abs(sin(x * .0032 * 1.8 ** o + ph[o])) * .56 ** o; return max(0, h - .95) * (l ? 34 : 62) * (.35 + min(1, abs(x - CX) / 420)); }); });
    const lines = [['ITSKAI', 48, 1.35], ['LAURENT', 200, .95]].map(([text, y, s]) => [nameMask(text, 62, y, s), y, s * 100]);
    return t => {
      for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
        const i = (y * W + x) * 3, d = Math.hypot(x - CX, (y - 205) * 1.1), g = exp(-d / 210), h = exp(-abs(y - HZ) / 60);
        buf[i] = .012 + .17 * g + .05 * h; buf[i + 1] = .011 + .07 * g + .025 * h; buf[i + 2] = .03 + .045 * g + .07 * h;
      }
      for (const [x, y, b, p, k, c] of stars) dot(x, y, c > .7 ? AMBER : [.8, .85, 1], .15 + b * 1.6 * (.7 + .3 * sin(p + t * TAU * k)));
      ridge.forEach((r, l) => { for (let x = 0; x < W; x++) for (let y = floor(HZ - r[x]); y < HZ; y++) {
        const i = (y * W + x) * 3, e = exp(-(y - HZ + r[x]) / 5) * (.1 + .3 * exp(-abs(x - CX) / 260));
        buf[i] = .02 + e * .9; buf[i + 1] = .016 + e * .5; buf[i + 2] = (l ? .035 : .06) + e * .5; } });
      creature(t, 912, 118, 104);
      for (const [mask, top, tall] of lines) for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { const m = mask[y * W + x]; if (m) {
        const i = (y * W + x) * 3, v = (y - top) / tall, sh = exp(-(((x + 140 - t * 1500 + v * 40) / 46) ** 2)), c = mix([1.9, 1.5, .95], [1.5, .66, .15], v);
        for (let k = 0; k < 3; k++) buf[i + k] = buf[i + k] * (1 - m) + (c[k] + sh * 1.1) * m; } }
      // Sea: each pixel is cast onto the water plane, and the wave slope there bends the mirrored view.
      const w = t * TAU, K = [[1.3, 1.1, 2, .5], [2.9, -2.3, 3, .32], [.7, 5.1, -4, .26], [6.1, 3.7, 5, .16], [-4.3, 8.9, -6, .12]];
      for (let y = HZ; y < H; y++) for (let x = 0; x < W; x++) {
        const d = y - HZ + 1, z = 150 / d * 2.2, X = (x - 600) / 150 * z; let sx = 0, sz = 0;
        for (const [a, b, c, g] of K) { const v = cos(X * a + z * b * 1.6 + w * c) * g; sx += v * a * .3; sz += v; }
        const near = min(1, d / 40), rx = min(W - 1, max(0, floor(x + sx * d * .22 + sx * 2))), ry = min(HZ - 1, max(0, floor(HZ - 1 - d * 1.75 - sz * (5 + d * .3) * near)));
        const i = (y * W + x) * 3, q = (ry * W + rx) * 3, f = .62 - .2 * d / 148, crest = max(0, sz - .35) * near;
        buf[i] = buf[q] * f + .012 + crest * .05; buf[i + 1] = buf[q + 1] * f + .014 + crest * .055; buf[i + 2] = buf[q + 2] * f + .04 + crest * .2;
      }
    };
  },
  lorenz() {
    const tr = flow(lorenz, [1, 1, 1], .004, 60000);
    return t => { space(); attractor(tr, t, { project: p => [220 + p[0] * 8.2, 420 - p[2] * 8.3 + p[1] * 1.1], base: .085, comets: 26, span: 900, tint: p => mix(RED, AMBER, min(1, p[2] / 32)) }); };
  },
  fern() {
    const M = 150000, r = Float32Array.from({ length: M }, rnd);
    return t => { space(); let x = 0, y = 0; const w = sin(t * TAU) * .022 + sin(t * TAU * 2 + 1) * .008;
      for (let i = 0; i < M; i++) { const u = r[i]; let nx, ny, c = AMBER;
        if (u < .01) { nx = 0; ny = .16 * y; } else if (u < .86) { nx = .85 * x + (.04 + w) * y; ny = -(.04 + w) * x + .85 * y + 1.6; }
        else if (u < .93) { nx = .2 * x - .26 * y; ny = .23 * x + .22 * y + 1.6; c = CREAM; } else { nx = -.15 * x + .28 * y; ny = .26 * x + .24 * y + .44; c = RED; }
        x = nx; y = ny; dot(207 + x * 36.5, 418 - y * 37, mix(c, TEAL, max(0, .55 - y / 11)), .17); } };
  },
  knot() {
    const knot = u => { const r = 2 + cos(3 * u); return [r * cos(2 * u), r * sin(2 * u), 1.25 * sin(3 * u)]; };
    // Three copies a third of a lap apart, so a third of a lap later the traffic looks the same and the loop closes.
    const P = Array.from({ length: 870 }, (_, i) => [rnd(), rnd() * TAU, .1 + .2 * sqrt(rnd()), i % 2, 1 + floor(rnd() * 2)]).flatMap(([u, ...r]) => [0, 1, 2].map(k => [u + k / 3, ...r]));
    return t => { space(); const a = t * TAU, ca = cos(a), sa = sin(a), tl = .95, ct = cos(tl), st = sin(tl);
      const put = (u, ang, rad, c, al) => { const p = knot(u), q = knot(u + .01), T = [q[0] - p[0], q[1] - p[1], q[2] - p[2]], L = Math.hypot(...T) || 1, s = T.map(v => v / L);
        let A = [s[1], -s[0], 0]; const l = Math.hypot(...A) || 1; A = A.map(v => v / l); const B = [s[1] * A[2] - s[2] * A[1], s[2] * A[0] - s[0] * A[2], s[0] * A[1] - s[1] * A[0]];
        const v = p.map((e, k) => e + rad * (A[k] * cos(ang) + B[k] * sin(ang))), X = v[0] * ca - v[1] * sa, Y = v[0] * sa + v[1] * ca, y2 = Y * ct - v[2] * st, z2 = Y * st + v[2] * ct, f = 480 / (9 - z2);
        dot(220 + X * f, 220 + y2 * f, c, al * (.65 + z2 * .16)); };
      for (let i = 0; i < 2400; i++) for (let k = 0; k < 10; k++) put(i / 2400 * TAU, k / 10 * TAU + i * .02, .34, INDIGO, .1);
      for (const [u, g, rad, dir, v] of P) for (let k = 0; k < 14; k++) put((u + (dir ? 1 : -1) * (t * v / 3 - k * .0009)) * TAU, g, rad, dir ? CREAM : RED, .95 * (1 - k / 14)); };
  },
  tesseract() {
    const V = Array.from({ length: 16 }, (_, i) => [0, 1, 2, 3].map(b => (i >> b & 1) * 2 - 1)), E = [], F = [];
    for (let i = 0; i < 16; i++) for (let a = 0; a < 4; a++) { if (i >> a & 1) continue; E.push([i, i | 1 << a]);
      for (let b = a + 1; b < 4; b++) if (!(i >> b & 1)) F.push([i, i | 1 << a, i | 1 << b]); }
    const R = Array.from({ length: 2600 }, () => [rnd(), rnd()]);
    return t => { space(); const a = t * Math.PI, b = t * Math.PI / 2, rot = (p, i, j, th) => { const x = p[i], y = p[j]; p[i] = x * cos(th) - y * sin(th); p[j] = x * sin(th) + y * cos(th); };
      const pr = v => { const p = [...v]; rot(p, 0, 3, a); rot(p, 1, 2, b); const w = 2.1 / (3.1 - p[3]); const q = [p[0] * w, p[1] * w, p[2] * w]; rot(q, 0, 2, .55); rot(q, 1, 2, .42); const f = 610 / (6 - q[2]); return [220 + q[0] * f, 220 + q[1] * f, p[3], w]; };
      for (const [o, u, v] of F) for (const [r, s] of R) { const p = pr(V[o].map((e, k) => e + (V[u][k] - e) * r + (V[v][k] - e) * s)); dot(p[0], p[1], mix(INDIGO, AMBER, (p[2] + 1.42) / 2.84), .055); }
      for (const [i, j] of E) for (let k = 0; k <= 420; k++) { const p = pr(V[i].map((e, m) => e + (V[j][m] - e) * k / 420)); dot(p[0], p[1], mix(RED, CREAM, (p[2] + 1.42) / 2.84), .5 * p[3]); dot(p[0] + .7, p[1] + .7, AMBER, .3 * p[3]); }
      for (const v of V) { const p = pr(v); orb(p[0], p[1], CREAM, .9 * p[3], 4); } };
  },
};
const dust = Array.from({ length: 90 }, () => [rnd() * W, rnd() * H, rnd() ** 2 * .7]);
function space() {
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { const i = (y * W + x) * 3, g = exp(-Math.hypot(x - W / 2, y - H / 2) / 130); buf[i] = .014 + .06 * g; buf[i + 1] = .011 + .025 * g; buf[i + 2] = .03 + .05 * g; }
  for (const [x, y, b] of dust) dot(x, y, [.8, .85, 1], b);
}

// Quarter-resolution blur added back on top for glow, then filmic tone map.
function finish(out) {
  const w = W >> 2, h = H >> 2, lo = new Float32Array(w * h * 3), tmp = new Float32Array(w * h * 3);
  for (let y = 0; y < h * 4; y++) for (let x = 0; x < w * 4; x++) for (let k = 0; k < 3; k++) lo[((y >> 2) * w + (x >> 2)) * 3 + k] += min(3, buf[(y * W + x) * 3 + k]) / 16;
  const K = [.2, .17, .12, .07, .035];
  for (const [src, dst, sx, sy] of [[lo, tmp, 1, 0], [tmp, lo, 0, 1]]) for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) for (let k = 0; k < 3; k++) {
    let s = 0; for (let j = -4; j <= 4; j++) s += K[abs(j)] * src[(min(h - 1, max(0, y + j * sy)) * w + min(w - 1, max(0, x + j * sx))) * 3 + k]; dst[(y * w + x) * 3 + k] = s; }
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const gx = min(w - 1.001, max(0, (x - 1.5) / 4)), gy = min(h - 1.001, max(0, (y - 1.5) / 4)), ix = floor(gx), iy = floor(gy), fx = gx - ix, fy = gy - iy, i = (y * W + x) * 3, q = (iy * w + ix) * 3;
    for (let k = 0; k < 3; k++) { const b = (lo[q + k] * (1 - fx) + lo[q + 3 + k] * fx) * (1 - fy) + (lo[q + w * 3 + k] * (1 - fx) + lo[q + w * 3 + 3 + k] * fx) * fy;
      out[i + k] = 255 * (1 - exp(-(buf[i + k] + b * .55) * 1.25)) ** .85; } }
}

const draw = scenes[scene](), path = p => fileURLToPath(new URL('../' + p, import.meta.url)), size = W * H * 3;
const render = f => { buf.fill(0); draw(f / N); const out = Buffer.alloc(size); finish(out); return out; };
const one = f => sharp(render(f), { raw: { width: W, height: H, channels: 3 } });
// Every frame is stored whole. Delta-coded WebP skips faint changes, which
// leaves blocky ghosts in the glow.
const chunk = (id, body) => { const h = Buffer.alloc(8); h.write(id); h.writeUInt32LE(body.length, 4); return Buffer.concat([h, body, Buffer.alloc(body.length & 1)]); };
const u24 = (...v) => Buffer.concat(v.map(n => Buffer.from([n & 255, n >> 8 & 255, n >> 16 & 255])));
function mux(frames, ms) {
  const body = [Buffer.from('WEBP'), chunk('VP8X', Buffer.concat([Buffer.from([2, 0, 0, 0]), u24(W - 1, H - 1)])), chunk('ANIM', Buffer.alloc(6)),
    ...frames.map(b => chunk('ANMF', Buffer.concat([u24(0, 0, W - 1, H - 1, ms), Buffer.from([2]), b.subarray(12)])))];
  const all = Buffer.concat(body), h = Buffer.alloc(8); h.write('RIFF'); h.writeUInt32LE(all.length, 4);
  return Buffer.concat([h, all]);
}

if (!isMainThread) {
  for (let f = workerData.first; f < N; f += workerData.step) parentPort.postMessage([f, await one(f).webp({ quality: 60, effort: 4 }).toBuffer()]);
} else if (still) {
  mkdirSync(path('stills'), { recursive: true });
  await one(+still).png().toFile(path(`stills/${scene}.png`));
} else {
  const frames = [], step = 8;
  await Promise.all(Array.from({ length: step }, (_, first) => new Promise((done, fail) => new Worker(new URL(import.meta.url), { argv: [scene], workerData: { first, step } })
    .on('message', ([f, b]) => { frames[f] = Buffer.from(b); }).on('error', fail).on('exit', done))));
  writeFileSync(path(`assets/${scene}.webp`), mux(frames, 50));
  await one(0).webp({ quality: 85 }).toFile(path(`assets/${scene}-still.webp`));
}
