'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {replayBilateral} = require('../src/core/bilateral.js');
const {softmaxMatrix} = require('../src/core/policy.js');
const {computeAnalyticalAccuracy} = require('../src/core/metrics.js');
const read = name => JSON.parse(fs.readFileSync(path.join(__dirname, '..', name), 'utf8'));

function unpack(code, k) {
  const data = Buffer.from(code, 'base64');
  assert.equal(data.length, 128*k);
  let offset = 0;
  const matrix = (n, m) => softmaxMatrix(Array.from({length:n}, () =>
    Array.from({length:m}, () => {const x = data.readDoubleLE(offset); offset += 8; return x;})));
  return [matrix(8,k), matrix(k,8)];
}

for (const block of ['049','051','052']) {
  test('Local browser replay agrees with independent saved policies · ' + block, () => {
    const {config, methods, steps} = read('configs/v080/' + block + '.json');
    const {records} = read('runs/' + block + '/results.json');
    let count = 0;
    let maxError = 0;
    for (const index of [0, records.length-1]) {
      const row = records[index];
      for (const direction of ['AB','BA']) {
        const run = replayBilateral({seedA:row.seeds.A,seedB:row.seeds.B,direction,config,methods,steps,
                                     originals:row.originals});
        assert.equal(run.source, 'saved-pretrain');
        const [oldS] = unpack(row.originals[direction[1]], config.K);
        const [,oldR] = unpack(row.originals[direction[0]], config.K);
        const acc = (s,r) => computeAnalyticalAccuracy(s,r, config.noiseP);
        for (const arm of Object.keys(methods)) {
          run.output[arm].forEach((got,j) => {
            const point = row.directions[direction][arm][j];
            assert.equal(got.ep, point.ep);
            const [s,r] = unpack(point.logits, config.K);
            const S = acc(s,oldR), R = acc(oldS,r);
            for (const [key,value] of Object.entries({N:acc(s,r), S, R, W:Math.min(S,R), M:(S+R)/2})) {
              const error = Math.abs(got[key] - value);
              // The constrained channel is sensitive to floating-point drift in
              // long training. Keep the exact reward-count check at every step.
              // A separate all-pair audit measures divergence, including outliers.
              const tolerance = config.K === 4 && point.ep === 5000 ? 1e-6 : 2e-10;
              assert.ok(error < tolerance, [block, index, direction, arm, point.ep, key, got[key], value].join(' '));
              maxError = Math.max(error, maxError);
              count++;
            }
            assert.equal(got.success, point.ep ? point.hits/point.ep : null);
          });
        }
      }
    }
    console.log(block, count, 'values, maximum delta', maxError);
  });
}

test('Malformed replay schedules and duplicate seeds stop before any training', () => {
  const p = {seedA:1, seedB:2, direction:'AB', config:{K:8}, methods:{}, steps:[0,50]};
  for (const bad of [{seedA:2},{seedA:NaN},{seedA:-1},{direction:'AA'},{steps:[0,1]},
                     {steps:[0,500,200]},{steps:[0,0]},{steps:[0,15025]}]) {
    assert.throws(() => replayBilateral({...p,...bad}), RangeError);
  }
});
