/* Aybuben: runs the trained letter network in plain JavaScript.
 * strokes: list of strokes, each a list of [x, y] in any units. */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory();
  else root.Aybuben = factory();
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';
  const MARGIN = 4, PEN = 2.6;

  // Same picture as train/augment.py: fit the letter into the grid, keep its proportions.
  function rasterize(strokes, grid) {
    let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
    for (const s of strokes) for (const [x, y] of s) { x0 = Math.min(x0, x); y0 = Math.min(y0, y); x1 = Math.max(x1, x); y1 = Math.max(y1, y); }
    const k = (grid - 2 * MARGIN) / Math.max(x1 - x0, y1 - y0, 1e-6), ox = grid / 2 - (x0 + x1) / 2 * k, oy = grid / 2 - (y0 + y1) / 2 * k;
    const out = new Float32Array(grid * grid), reach = PEN / 2 + 1;
    for (const s of strokes) for (let i = 0; i < Math.max(1, s.length - 1); i++) {
      const a = s[i], b = s[Math.min(i + 1, s.length - 1)];
      const ax = a[0] * k + ox, ay = a[1] * k + oy, bx = b[0] * k + ox, by = b[1] * k + oy, dx = bx - ax, dy = by - ay, L = dx * dx + dy * dy;
      for (let y = Math.max(0, Math.floor(Math.min(ay, by) - reach)); y <= Math.min(grid - 1, Math.max(ay, by) + reach); y++)
        for (let x = Math.max(0, Math.floor(Math.min(ax, bx) - reach)); x <= Math.min(grid - 1, Math.max(ax, bx) + reach); x++) {
          const t = L ? Math.max(0, Math.min(1, ((x + 0.5 - ax) * dx + (y + 0.5 - ay) * dy) / L)) : 0;
          const v = PEN / 2 + 0.5 - Math.hypot(x + 0.5 - ax - t * dx, y + 0.5 - ay - t * dy);
          if (v > 0) out[y * grid + x] = Math.max(out[y * grid + x], Math.min(1, v));
        }
    }
    return out;
  }

  function decode(l) {
    const bin = atob(l.weights), w = new Float32Array(bin.length);
    for (let i = 0; i < w.length; i++) w[i] = ((bin.charCodeAt(i) << 24) >> 24) * l.scale;
    return { shape: l.shape, w, b: l.bias };
  }
  // 3x3 convolution with padding, ReLU and 2x2 max pooling
  function conv(x, n, { shape: [co, ci], w, b }) {
    const out = new Float32Array(co * (n >> 1) * (n >> 1)), m = n >> 1, map = new Float32Array(n * n);
    for (let o = 0; o < co; o++) {
      map.fill(b[o]);
      for (let c = 0; c < ci; c++) for (let ky = -1; ky <= 1; ky++) for (let kx = -1; kx <= 1; kx++) {
        const v = w[((o * ci + c) * 3 + ky + 1) * 3 + kx + 1];
        for (let y = Math.max(0, -ky); y < Math.min(n, n - ky); y++) {
          const from = (c * n + y + ky) * n + kx, to = y * n;
          for (let i = Math.max(0, -kx); i < Math.min(n, n - kx); i++) map[to + i] += v * x[from + i];
        }
      }
      for (let y = 0; y < m; y++) for (let i = 0; i < m; i++) {
        const p = 2 * y * n + 2 * i;
        out[(o * m + y) * m + i] = Math.max(0, map[p], map[p + 1], map[p + n], map[p + n + 1]);
      }
    }
    return out;
  }
  const dense = (x, { shape: [o, n], w, b }) => Float32Array.from({ length: o }, (_, i) => { let s = b[i]; for (let j = 0; j < n; j++) s += w[i * n + j] * x[j]; return s; });

  function createReader(model) {
    const L = model.layers.map(decode), G = model.grid, letters = model.letters;
    const examples = []; // what this person has taught: { y, code }
    function look(strokes) {
      let x = rasterize(strokes, G), n = G;
      for (const l of L.slice(0, 3)) { x = conv(x, n, l); n >>= 1; }
      const code = dense(x, L[3]).map((v) => Math.max(0, v)), z = dense(code, L[4]);
      const top = Math.max(...z), e = Array.from(z, (v) => Math.exp(v - top)), sum = e.reduce((a, b) => a + b, 0), len = Math.hypot(...code) || 1;
      return { p: e.map((v) => v / sum), code: code.map((v) => v / len) };
    }
    /** Best guesses, most likely first: [{ letter, p }]. */
    function read(strokes) {
      const { p, code } = look(strokes), q = p.slice();
      // A drawing close to a taught example votes for that example's letter.
      for (const ex of examples) { let sim = 0; for (let i = 0; i < code.length; i++) sim += code[i] * ex.code[i]; q[ex.y] += 2 * Math.exp((sim - 1) * 14); }
      const sum = q.reduce((a, b) => a + b, 0);
      return q.map((v, i) => ({ letter: letters[i], p: v / sum })).sort((a, b) => b.p - a.p);
    }
    const teach = (letter, strokes) => { const y = letters.indexOf(letter); if (y >= 0) examples.push({ y, code: look(strokes).code }); };
    return { read, teach, forget: () => { examples.length = 0; }, letters };
  }
  return { createReader, rasterize };
});
