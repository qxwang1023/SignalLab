/* Isolated replay of locally protected learners. No reads from UI state. */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) {
    module.exports = factory(Object.assign({}, require('./trainer.js'), require('./metrics.js'),
      require('./policy.js'), require('./prng.js')));
  } else {
    Object.assign(root.SignalLab, factory(root.SignalLab));
  }
})(typeof globalThis !== 'undefined' ? globalThis : this, function (L) {
  'use strict';
  const mean = row => row.reduce((s, x) => s + x, 0) / row.length;
  function radius(rows) {
    let ss = 0;
    for (const row of rows) {
      const m = mean(row);
      for (const v of row) ss += (v - m) * (v - m);
    }
    return Math.sqrt(ss);
  }
  function project(rows, target) {
    const size = radius(rows);
    if (size <= 1e-12) return;
    const scale = target / size;
    for (const row of rows) {
      const m = mean(row);
      for (let j = 0; j < row.length; j++) row[j] = (row[j] - m) * scale;
    }
  }
  function begin(policy, spec, isSender) {
    if (spec.unilateral && !isSender) return null;
    const rows = policy.logits;
    const scale = spec.unilateral ? Math.pow(.96, 80) : .5;
    for (const row of rows) {
      const favored = L.argmax(row);
      for (let j = 0; j < row.length; j++) {
        row[j] = spec.equalize ? Number(j === favored) : row[j] * scale;
      }
    }
    const target = isSender ? spec.radiusS : spec.radiusR;
    if (target !== 'self') project(rows, target);
    return {
      radius: target === 'self' ? (spec.until ? radius(rows) : 0) : target,
      codes: spec.floor && spec.strength && spec.guardUntil ? rows.map(row => L.argmax(row)) : null
    };
  }
  function adjust(rows, spec, memory, episode) {
    if (memory.codes && episode <= spec.guardUntil) {
      const p = L.softmaxMatrix(rows);
      const retained = mean(p.map((r, i) => r[memory.codes[i]]));
      const step = spec.strength * Math.max(0, spec.floor - retained);
      if (step > 0) rows.forEach((r, i) => {
        for (let j = 0; j < r.length; j++) r[j] += step * (Number(memory.codes[i] === j) - p[i][j]);
      });
    }
    if (spec.balance && episode <= spec.balanceUntil) {
      const p = L.softmaxMatrix(rows);
      const expected = rows.length / rows[0].length;
      const corrections = rows[0].map((_, j) => spec.balance *
        Math.log(Math.max(1e-300, p.reduce((total, r) => total + r[j], 0)) / expected));
      for (const row of rows) {
        for (let j = 0; j < row.length; j++) row[j] -= corrections[j];
      }
    }
    if (episode <= spec.until) project(rows, memory.radius);
  }
  function senderStep(pair, cfg) {
    const baseline = L.computeBaseline(pair.recentBatchRewards);
    const res = L.computeBatchGradientsAndSample(pair.sender, pair.receiver, baseline, baseline,
      pair.trainRng, cfg, pair.episodes);
    pair.sender.logits.forEach((row, i) => {
      for (let j = 0; j < row.length; j++) row[j] += cfg.lr * res.gS[i][j];
    });
    pair.episodes += cfg.batchSize;
    pair.batches++;
    pair.lastBatchMeanReward = res.batchMeanReward;
    pair.recentBatchRewards = L.pushBaseline(pair.recentBatchRewards, res.batchMeanReward, cfg.baselineWindow);
  }
  function run(input, receiver, seed, d, config, spec, steps) {
    const cfg = L.mergeConfig(config);
    const pair = L.createReadaptState(input, receiver, seed, d, cfg);
    pair.trainRng = L.createPRNG(L.deriveSeed(seed, 'bilateral08-' + d + '-swap'));
    const s = begin(pair.sender, spec, true), r = begin(pair.receiver, spec, false);
    let hits = 0;
    return steps.map(ep => {
      while (pair.episodes < ep) {
        cfg.lr = spec.earlyLR && pair.episodes < spec.earlyUntil ? spec.earlyLR : spec.lr;
        if (spec.unilateral) senderStep(pair, cfg);
        else {
          L.trainBatch(pair, cfg);
          adjust(pair.sender.logits, spec, s, pair.episodes);
          adjust(pair.receiver.logits, spec, r, pair.episodes);
        }
        hits += Math.round(pair.lastBatchMeanReward * cfg.batchSize);
      }
      return {ep, hits, sender: L.clonePolicy(pair.sender), receiver: L.clonePolicy(pair.receiver)};
    });
  }

  function decodeBilateral(code, k) {
    if (![2,4,8].includes(k) || typeof code !== 'string') throw new TypeError('Bad snapshot');
    const bytes = Uint8Array.from(atob(code), c => c.charCodeAt(0));
    if (bytes.length !== 128 * k) throw new RangeError('Bad snapshot size');
    const data = new DataView(bytes.buffer);
    let pos = 0;
    const matrix = (m,n) => Array.from({length:m}, () => Array.from({length:n}, () => {
      const v = data.getFloat64(8 * pos++, true);
      if (!Number.isFinite(v) || Math.abs(v) >= 1e5) throw new RangeError('Bad snapshot value');
      return v;
    }));
    return {sender:matrix(8,k), receiver:matrix(k,8)};
  }
  function replayBilateral({seedA, seedB, direction, config, methods, steps, originals}) {
    if (![seedA, seedB].every(n => Number.isInteger(n) && n >= 0 && n <= 0xFFFFFFFF) ||
        seedA === seedB || !['AB','BA'].includes(direction)) {
      throw new RangeError('Two distinct integer seeds and a valid direction are required.');
    }
    const cfg = L.mergeConfig(config);
    if (cfg.batchSize !== 25 || !Array.isArray(steps) || steps[0] !== 0 ||
        steps.some((n,i) => !Number.isInteger(n) || n < 0 || n > 15000 || n % 25 || i && steps[i-1] >= n)) {
      throw new RangeError('Invalid replay schedule.');
    }
    const a = L.createPairState(seedA, 'A', cfg), b = L.createPairState(seedB, 'B', cfg);
    if (originals) {
      for (const [name, team] of [['A',a],['B',b]]) {
        const pair = decodeBilateral(originals[name], cfg.K);
        team.sender.logits = pair.sender;
        team.receiver.logits = pair.receiver;
      }
    } else {
      L.trainPairBatches(a, 600, cfg);
      L.trainPairBatches(b, 600, cfg);
    }
    const [left, right] = direction === 'AB' ? [a,b] : [b,a];
    const seed = 31 * left.seed + right.seed;
    const output = {};
    const accuracy = (s,r) => L.computeAnalyticalAccuracyFromPolicies(s, r, cfg.noiseP);
    for (const [name, spec] of Object.entries(methods)) {
      const points = run(left.sender, right.receiver, seed, direction, cfg, spec, steps);
      output[name] = points.map(p => {
        const S = accuracy(p.sender, left.receiver), R = accuracy(right.sender, p.receiver);
        return {ep:p.ep, N:accuracy(p.sender, p.receiver), S, R, M:(S+R)/2, W:Math.min(S,R),
                success:p.ep ? p.hits/p.ep : null,
                sender:p.sender.logits.map(row => L.argmax(row)),
                receiver:p.receiver.logits.map(row => L.argmax(row))};
      });
    }
    return {seedA, seedB, direction, K:cfg.K, noiseP:cfg.noiseP, steps, output,
            source:originals ? 'saved-pretrain' : 'browser-pretrain'};
  }
  return {replayBilateral, decodeBilateral};
});
