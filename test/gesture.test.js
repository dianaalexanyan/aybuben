const test = require('node:test');
const assert = require('node:assert/strict');
const { createPen, pointing } = require('../gesture.js');
// Joints that MediaPipe Hands reported for images of hands.
const HANDS = Object.fromEntries(Object.entries(require('./hands.json')).map(([k, h]) => [k, h.map(([x, y, z]) => ({ x, y, z }))]));
const run = (pen, h, from, ms) => { let s; for (let t = from; t <= from + ms; t += 33) s = pen.update(h, t); return s; };

for (const [name, h] of Object.entries(HANDS)) {
  const draws = /^(point|back|viewer|pinch)/.test(name);
  test(`${name} ${draws ? 'draws' : 'lifts the pen'}`, () => assert.equal(run(createPen(), h, 0, 300), draws ? 'down' : 'up', pointing(h).toFixed(2)));
}
test('one wrong frame does not lift the pen, a real change does', () => {
  const pen = createPen(), point = HANDS.point_up_medium, open = HANDS.open_medium;
  assert.equal(run(pen, point, 0, 300), 'down');
  assert.equal(pen.update(open, 330), 'down');
  assert.equal(pen.update(point, 363), 'down');
  assert.equal(run(pen, open, 400, 150), 'up');
});
test('a short dropout keeps the stroke, a long one ends it', () => {
  const pen = createPen();
  run(pen, HANDS.point_up_medium, 0, 300);
  assert.equal(pen.update(null, 450), 'down');
  assert.equal(pen.update(null, 900), 'none');
});
