const test = require('node:test');
const assert = require('node:assert/strict');
const { createReader, rasterize } = require('../net.js');
const model = require('../model.js');
const cases = require('./strokes.json');
const L = model.letters;
const right = (r, list) => list.filter((c) => r.read(c.strokes)[0].letter === L[c.y]).length;

test('38 capitals, Ա to Ֆ', () => { assert.equal(L.length, 38); assert.equal(L[0], 'Ա'); assert.equal(L[37], 'Ֆ'); });
test('the JavaScript copy reads distorted letters', () => {
  const n = right(createReader(model), cases);
  console.log(`# read ${n} of ${cases.length}`);
  assert.ok(n / cases.length > 0.93, `${n}/${cases.length}`);
});
test('position and size do not matter', () => {
  const r = createReader(model);
  for (const c of cases.slice(0, 20)) {
    const moved = c.strokes.map((s) => s.map(([x, y]) => [x * 317 + 900, y * 317 - 40]));
    assert.equal(r.read(moved)[0].letter, r.read(c.strokes)[0].letter);
  }
});
test('guesses are probabilities', () => {
  const g = createReader(model).read(cases[0].strokes);
  assert.ok(Math.abs(g.reduce((s, x) => s + x.p, 0) - 1) < 1e-6 && g[0].p >= g[1].p);
});
test('one lesson changes the answer for that shape and leaves other letters alone', () => {
  const r = createReader(model), zigzag = [[[0, 0], [1, 0.2], [0, 0.4], [1, 0.6], [0, 0.8], [1, 1]]];
  const before = right(r, cases);
  r.teach('Ք', zigzag);
  const wobbly = [zigzag[0].map(([x, y], i) => [x + 0.03 * (i % 2), y + 0.02 * (i % 3)])];
  assert.equal(r.read(wobbly)[0].letter, 'Ք');
  assert.ok(right(r, cases) >= before - 2);
  r.forget();
  assert.equal(right(r, cases), before);
});
test('a single dot does not break it', () => { assert.ok(rasterize([[[5, 5]]], 40).every(Number.isFinite)); createReader(model).read([[[5, 5]]]); });
