/* Measure cross-runtime replay error for all selected arms and every seed.
   Archived metrics are decoded separately. A local retraining is never used
   to replace an official observation or to decide the experiment. */
'use strict';
const fs = require('node:fs');
const path = require('node:path');
const {replayBilateral, decodeBilateral} = require('../src/core/bilateral.js');
const {computeAnalyticalAccuracy: accuracy} = require('../src/core/metrics.js');
const {softmaxMatrix} = require('../src/core/policy.js');
const root = path.resolve(__dirname,'..');
const load = filename => JSON.parse(fs.readFileSync(path.join(root,filename),'utf8'));

function monitor() {
  return {trials:0, points:0, values:0, maxAbs:0, worst:null, aboveDisplayTolerance:0,
          rewardCountDisagreements:0, divergentTrials:0};
}
function compare(target, row, d, name, run, decode, p) {
  const input = row.directions[d][name];
  const {sender:s0} = decode(row.originals[d[1]]);
  const {receiver:r0} = decode(row.originals[d[0]]);
  let differs = false;
  target.trials++;
  for (let i = 0; i < input.length; i++) {
    const point = input[i], observed = run[i];
    const {sender:s, receiver:r} = decode(point.logits);
    const N = accuracy(s,r,p), S = accuracy(s,r0,p), R = accuracy(s0,r,p);
    if (observed.ep !== point.ep) throw Error('Mismatched clock');
    target.points++;
    for (const [k,v] of Object.entries({N,S,R,W:Math.min(S,R),M:(S+R)/2})) {
      const err = Math.abs(observed[k] - v);
      if (!Number.isFinite(err)) throw Error('Invalid numerical result');
      if (err > target.maxAbs) {
        target.maxAbs = err;
        target.worst = [row.i,d,name,point.ep,k];
      }
      if (err > 0.00005) {target.aboveDisplayTolerance++; differs = true;}
      target.values++;
    }
    if (observed.success !== (point.ep > 0 ? point.hits/point.ep : null)) {
      target.rewardCountDisagreements++;
      differs = true;
    }
  }
  if (differs) target.divergentTrials++;
}

function audit(block) {
  const {config, methods, steps} = load('configs/v080/' + block + '.json');
  const {records} = load('runs/' + block + '/results.json');
  const results = {block, fromSeed:monitor(), fromOriginals:monitor()};
  function decode(code) {
    const x = decodeBilateral(code,config.K);
    return {sender:softmaxMatrix(x.sender), receiver:softmaxMatrix(x.receiver)};
  }
  for (const row of records) {
    if (fs.existsSync(path.join(root,'STOP_REQUESTED'))) throw Error('STOP_REQUESTED');
    for (const direction of ['AB', 'BA']) {
      for (const source of ['fromSeed','fromOriginals']) {
        const args = {seedA:row.seeds.A,seedB:row.seeds.B,direction,config,methods,steps};
        if (source === 'fromOriginals') args.originals = row.originals;
        const replay = replayBilateral(args);
        for (const [name,points] of Object.entries(replay.output)) {
          compare(results[source],row,direction,name,points,decode,config.noiseP);
        }
      }
    }
  }
  return results;
}
for (const label of ['049','051','052']) console.log(JSON.stringify(audit(label)));
