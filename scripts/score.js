#!/usr/bin/env node
// How well does the network read real people? Give it files saved with "Download my letters".
// Usage: node scripts/score.js my-letters.json [more.json ...]
const fs = require('fs');
const { createReader } = require('../net.js');
const reader = createReader(require('../model.js'));
const files = process.argv.slice(2);
if (!files.length) { console.error('Usage: node scripts/score.js my-letters.json [more.json ...]'); process.exit(1); }
const items = files.flatMap((f) => JSON.parse(fs.readFileSync(f, 'utf8')));
let first = 0, three = 0; const wrong = {};
for (const it of items) {
  const g = reader.read(it.strokes).map((x) => x.letter);
  if (g[0] === it.y) first++; else wrong[`${it.y}→${g[0]}`] = (wrong[`${it.y}→${g[0]}`] || 0) + 1;
  if (g.slice(0, 3).includes(it.y)) three++;
}
const pc = (n) => (100 * n / items.length).toFixed(1) + '%';
console.log(`${items.length} letters: first guess ${pc(first)}, first three ${pc(three)}`);
const list = Object.entries(wrong).sort((a, b) => b[1] - a[1]).slice(0, 8);
if (list.length) console.log('Most confused:', list.map(([k, n]) => `${k} (${n})`).join(', '));
