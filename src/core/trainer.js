(function (root, factory) {
  if (typeof module === 'object' && module.exports) {
    const prng = require('./prng.js');
    const policy = require('./policy.js');
    const metrics = require('./metrics.js');
    module.exports = factory(prng, policy, metrics);
  } else {
    root.SignalLab = root.SignalLab || {};
    Object.assign(root.SignalLab, factory(root.SignalLab, root.SignalLab, root.SignalLab));
  }
})(typeof globalThis !== 'undefined' ? globalThis : this, function (PRNG, Policy, Metrics) {
  'use strict';

  const NUM_OBJECTS = 8;
  const JS_ALGO_VERSION = 'js-core-v1';

  const DEFAULT_CONFIG = Object.freeze({
    K: 8,
    lr: 8.0,
    batchSize: 25,
    baselineWindow: 20,
    entropyStart: 0.15,
    entropyEnd: 0.0,
    entropyDecayEpisodes: 8000,
    marginalEntropyStart: 0.25,
    marginalEntropyEnd: 0.0,
    marginalEntropyDecayEpisodes: 8000,
    noiseP: 0.0,
    initScale: 0.05
  });

  function assertNonNegativeFinite(val, name) {
    if (typeof val !== 'number' || !Number.isFinite(val) || val < 0) {
      throw new RangeError('Config ' + name + ' must be a finite number >= 0; got ' + JSON.stringify(val));
    }
  }

  function mergeConfig(overrides) {
    if (overrides !== undefined && overrides !== null && (typeof overrides !== 'object' || Array.isArray(overrides))) {
      throw new TypeError('Config overrides must be a plain object');
    }
    const cfg = Object.assign({}, DEFAULT_CONFIG, overrides || {});
    if (!Number.isInteger(cfg.K) || [2, 4, 8].indexOf(cfg.K) === -1) {
      throw new RangeError('Config K must be 2, 4, or 8; got ' + JSON.stringify(cfg.K));
    }
    if (typeof cfg.lr !== 'number' || !Number.isFinite(cfg.lr) || cfg.lr <= 0) {
      throw new RangeError('Config lr must be finite > 0; got ' + JSON.stringify(cfg.lr));
    }
    if (!Number.isInteger(cfg.batchSize) || cfg.batchSize <= 0) {
      throw new RangeError('Config batchSize must be positive integer; got ' + JSON.stringify(cfg.batchSize));
    }
    if (!Number.isInteger(cfg.baselineWindow) || cfg.baselineWindow <= 0) {
      throw new RangeError('Config baselineWindow must be positive integer; got ' + JSON.stringify(cfg.baselineWindow));
    }
    assertNonNegativeFinite(cfg.entropyStart, 'entropyStart');
    assertNonNegativeFinite(cfg.entropyEnd, 'entropyEnd');
    assertNonNegativeFinite(cfg.entropyDecayEpisodes, 'entropyDecayEpisodes');
    assertNonNegativeFinite(cfg.marginalEntropyStart, 'marginalEntropyStart');
    assertNonNegativeFinite(cfg.marginalEntropyEnd, 'marginalEntropyEnd');
    assertNonNegativeFinite(cfg.marginalEntropyDecayEpisodes, 'marginalEntropyDecayEpisodes');
    assertNonNegativeFinite(cfg.initScale, 'initScale');
    if (typeof cfg.noiseP !== 'number' || !Number.isFinite(cfg.noiseP) || cfg.noiseP < 0 || cfg.noiseP > 1) {
      throw new RangeError('Config noiseP must be in [0, 1]; got ' + JSON.stringify(cfg.noiseP));
    }
    return cfg;
  }

  function linearAnneal(startVal, endVal, episodes, decayEpisodes) {
    if (!startVal && !endVal) return 0;
    if (!decayEpisodes || decayEpisodes <= 0) return endVal;
    const progress = Math.min(1, Math.max(0, episodes / decayEpisodes));
    return startVal + (endVal - startVal) * progress;
  }

  function computeBaseline(recentBatchRewards) {
    if (!recentBatchRewards || recentBatchRewards.length === 0) {
      return 1 / NUM_OBJECTS;
    }
    let sum = 0;
    for (let i = 0; i < recentBatchRewards.length; i++) {
      sum += recentBatchRewards[i];
    }
    return sum / recentBatchRewards.length;
  }

  function pushBaseline(recentBatchRewards, value, maxWindow) {
    const next = recentBatchRewards.slice();
    next.push(value);
    while (next.length > maxWindow) next.shift();
    return next;
  }

  /**
   * Create a single sender-receiver team state from a deterministic seed.
   */
  function createPairState(seed, teamId, configOverrides) {
    const cfg = mergeConfig(configOverrides);
    const id = teamId || 'A';
    const initSenderRng = PRNG.createPRNG(PRNG.deriveSeed(seed, id + '-sender-init'));
    const initReceiverRng = PRNG.createPRNG(PRNG.deriveSeed(seed, id + '-receiver-init'));
    const trainRng = PRNG.createPRNG(PRNG.deriveSeed(seed, id + '-train'));

    return {
      teamId: id,
      seed: seed,
      K: cfg.K,
      sender: Policy.createSenderPolicy(cfg.K, initSenderRng, cfg.initScale, 'S_' + id),
      receiver: Policy.createReceiverPolicy(cfg.K, initReceiverRng, cfg.initScale, 'R_' + id),
      trainRng: trainRng,
      episodes: 0,
      batches: 0,
      recentBatchRewards: [],
      lastBatchMeanReward: 1 / NUM_OBJECTS,
      lastEpisode: null
    };
  }

  /**
   * Deep-clone a pair state (including PRNG state and logits) for freezing or branching.
   */
  function clonePairState(pairState) {
    return {
      teamId: pairState.teamId,
      seed: pairState.seed,
      K: pairState.K,
      sender: Policy.clonePolicy(pairState.sender),
      receiver: Policy.clonePolicy(pairState.receiver),
      trainRng: pairState.trainRng.clone(),
      episodes: pairState.episodes,
      batches: pairState.batches,
      recentBatchRewards: pairState.recentBatchRewards.slice(),
      lastBatchMeanReward: pairState.lastBatchMeanReward,
      lastEpisode: pairState.lastEpisode ? Object.assign({}, pairState.lastEpisode) : null
    };
  }

  /**
   * Create a cloned pair from arbitrary sender and receiver policies for "Re-adapt" training.
   * Original frozen policies are never modified.
   */
  function createReadaptState(senderPolicy, receiverPolicy, readaptSeed, label, configOverrides) {
    const cfg = mergeConfig(Object.assign({}, configOverrides, { K: senderPolicy.K }));
    if (senderPolicy.K !== receiverPolicy.K) {
      throw new RangeError('Sender and receiver channel capacities K must match');
    }
    return {
      teamId: label || senderPolicy.id + '->' + receiverPolicy.id,
      seed: readaptSeed,
      K: cfg.K,
      sender: Policy.clonePolicy(senderPolicy),
      receiver: Policy.clonePolicy(receiverPolicy),
      trainRng: PRNG.createPRNG(PRNG.deriveSeed(readaptSeed, 'readapt-' + (label || 'pair'))),
      episodes: 0,
      batches: 0,
      recentBatchRewards: [],
      lastBatchMeanReward: 1 / NUM_OBJECTS,
      lastEpisode: null
    };
  }

  /**
   * Run one evaluation/live display episode without updating weights.
   * Uses the supplied RNG strictly for environment sampling (never mutates training RNG).
   */
  function runSingleEpisode(senderPolicy, receiverPolicy, rng, noiseP) {
    const K = senderPolicy.K;
    const pNoise = noiseP === undefined ? 0 : noiseP;
    const S = Policy.softmaxMatrix(senderPolicy.logits);
    const R = Policy.softmaxMatrix(receiverPolicy.logits);
    const target = rng.nextInt(NUM_OBJECTS);
    const sent = rng.sampleCategorical(S[target]);
    const received = Policy.applyChannelNoise(sent, K, pNoise, rng);
    const choice = rng.sampleCategorical(R[received]);
    const reward = choice === target ? 1 : 0;
    return {
      target: target,
      sent: sent,
      received: received,
      corrupted: received !== sent,
      choice: choice,
      reward: reward,
      senderProbs: S[target].slice(),
      receiverProbs: R[received].slice()
    };
  }

  /**
   * Compute REINFORCE + entropy regularization gradients for one batch with FROZEN policies,
   * then update both sender and receiver simultaneously.
   *
   * Formulas:
   *   Advantage A_i = r_i - b, where b is sliding mean of prior batch rewards.
   *   d/d theta_S[t_i, k] log S[t_i, m_i] = 1_{k=m_i} - S[t_i, k]
   *   d/d theta_R[m'_i, c] log R[m'_i, y_i] = 1_{c=y_i} - R[m'_i, c]
   *   Conditional entropy gradient per row p: dH(p)/dz_j = -p_j * (ln(p_j) + H(p))
   *   Optional marginal usage entropy H(u) where u_k = (1/8) sum_t S[t, k]:
   *     dH(u)/d theta_S[t, j] = -(1/8) * S[t, j] * (ln(u_j) - sum_k S[t, k] ln(u_k))
   */
  function computeBatchGradientsAndSample(senderPolicy, receiverPolicy, baselineS, baselineR, rng, cfg, currentEpisodes) {
    const K = senderPolicy.K;
    const B = cfg.batchSize;
    const S = Policy.softmaxMatrix(senderPolicy.logits);
    const R = Policy.softmaxMatrix(receiverPolicy.logits);

    const gS = new Array(NUM_OBJECTS);
    for (let t = 0; t < NUM_OBJECTS; t++) gS[t] = new Array(K).fill(0);
    const gR = new Array(K);
    for (let m = 0; m < K; m++) gR[m] = new Array(NUM_OBJECTS).fill(0);

    let hits = 0;
    let lastEp = null;

    for (let i = 0; i < B; i++) {
      const target = rng.nextInt(NUM_OBJECTS);
      const sent = rng.sampleCategorical(S[target]);
      const received = Policy.applyChannelNoise(sent, K, cfg.noiseP, rng);
      const choice = rng.sampleCategorical(R[received]);
      const reward = choice === target ? 1 : 0;
      hits += reward;

      const advS = reward - baselineS;
      const advR = reward - baselineR;

      const sRow = S[target];
      const gsRow = gS[target];
      for (let k = 0; k < K; k++) {
        gsRow[k] += advS * ((k === sent ? 1 : 0) - sRow[k]);
      }

      const rRow = R[received];
      const grRow = gR[received];
      for (let c = 0; c < NUM_OBJECTS; c++) {
        grRow[c] += advR * ((c === choice ? 1 : 0) - rRow[c]);
      }

      if (i === B - 1) {
        lastEp = {
          target: target,
          sent: sent,
          received: received,
          corrupted: received !== sent,
          choice: choice,
          reward: reward,
          senderProbs: sRow.slice(),
          receiverProbs: rRow.slice()
        };
      }
    }

    const invB = 1 / B;
    for (let t = 0; t < NUM_OBJECTS; t++) {
      for (let k = 0; k < K; k++) gS[t][k] *= invB;
    }
    for (let m = 0; m < K; m++) {
      for (let c = 0; c < NUM_OBJECTS; c++) gR[m][c] *= invB;
    }

    // Conditional entropy regularization (annealed)
    const lambdaH = linearAnneal(cfg.entropyStart, cfg.entropyEnd, currentEpisodes, cfg.entropyDecayEpisodes);
    if (lambdaH > 0) {
      const scaleS = lambdaH / NUM_OBJECTS;
      for (let t = 0; t < NUM_OBJECTS; t++) {
        const pRow = S[t];
        const H = Metrics.rowEntropyNats(pRow);
        for (let k = 0; k < K; k++) {
          const p = pRow[k];
          if (p > 0) {
            gS[t][k] += scaleS * (-p * (Math.log(p) + H));
          }
        }
      }
      const scaleR = lambdaH / K;
      for (let m = 0; m < K; m++) {
        const pRow = R[m];
        const H = Metrics.rowEntropyNats(pRow);
        for (let c = 0; c < NUM_OBJECTS; c++) {
          const p = pRow[c];
          if (p > 0) {
            gR[m][c] += scaleR * (-p * (Math.log(p) + H));
          }
        }
      }
    }

    // Optional marginal symbol-usage entropy bonus H(u) on sender (for ablation study)
    const lambdaM = linearAnneal(
      cfg.marginalEntropyStart,
      cfg.marginalEntropyEnd,
      currentEpisodes,
      cfg.marginalEntropyDecayEpisodes
    );
    if (lambdaM > 0) {
      const u = new Array(K).fill(0);
      for (let t = 0; t < NUM_OBJECTS; t++) {
        for (let k = 0; k < K; k++) u[k] += S[t][k] / NUM_OBJECTS;
      }
      const logU = new Array(K);
      for (let k = 0; k < K; k++) logU[k] = u[k] > 1e-15 ? Math.log(u[k]) : Math.log(1e-15);
      const scaleM = lambdaM / NUM_OBJECTS;
      for (let t = 0; t < NUM_OBJECTS; t++) {
        const pRow = S[t];
        let expectedLogU = 0;
        for (let k = 0; k < K; k++) expectedLogU += pRow[k] * logU[k];
        for (let k = 0; k < K; k++) {
          gS[t][k] += scaleM * (-pRow[k] * (logU[k] - expectedLogU));
        }
      }
    }

    return {
      gS: gS,
      gR: gR,
      hits: hits,
      batchMeanReward: hits / B,
      lambdaH: lambdaH,
      lambdaM: lambdaM,
      lastEpisode: lastEp
    };
  }

  function applySimultaneousUpdate(senderPolicy, receiverPolicy, gS, gR, lr) {
    const K = senderPolicy.K;
    for (let t = 0; t < NUM_OBJECTS; t++) {
      for (let k = 0; k < K; k++) {
        senderPolicy.logits[t][k] += lr * gS[t][k];
      }
    }
    for (let m = 0; m < K; m++) {
      for (let c = 0; c < NUM_OBJECTS; c++) {
        receiverPolicy.logits[m][c] += lr * gR[m][c];
      }
    }
  }

  /**
   * Perform one batch update on a pairState in place.
   */
  function trainBatch(pairState, configOverrides) {
    const cfg = mergeConfig(Object.assign({}, configOverrides, { K: pairState.K }));
    const baseline = computeBaseline(pairState.recentBatchRewards);
    const res = computeBatchGradientsAndSample(
      pairState.sender,
      pairState.receiver,
      baseline,
      baseline,
      pairState.trainRng,
      cfg,
      pairState.episodes
    );
    applySimultaneousUpdate(pairState.sender, pairState.receiver, res.gS, res.gR, cfg.lr);
    pairState.episodes += cfg.batchSize;
    pairState.batches += 1;
    pairState.lastBatchMeanReward = res.batchMeanReward;
    pairState.recentBatchRewards = pushBaseline(
      pairState.recentBatchRewards,
      res.batchMeanReward,
      cfg.baselineWindow
    );
    pairState.lastEpisode = res.lastEpisode;
    return {
      episodes: pairState.episodes,
      batches: pairState.batches,
      batchMeanReward: res.batchMeanReward,
      baselineUsed: baseline,
      lambdaH: res.lambdaH,
      lastEpisode: res.lastEpisode
    };
  }

  /**
   * Train a pairState for `numBatches` batches, optionally recording snapshots at requested episode milestones.
   */
  function trainPairBatches(pairState, numBatches, configOverrides, checkpointEpisodes) {
    const cfg = mergeConfig(Object.assign({}, configOverrides, { K: pairState.K }));
    const targets = checkpointEpisodes ? checkpointEpisodes.slice().sort(function (a, b) { return a - b; }) : [];
    const recorded = [];
    let nextIdx = 0;

    function maybeRecord() {
      while (nextIdx < targets.length && pairState.episodes >= targets[nextIdx]) {
        const S = Policy.softmaxMatrix(pairState.sender.logits);
        const R = Policy.softmaxMatrix(pairState.receiver.logits);
        const diag = Metrics.computeProtocolDiagnostics(S, R, cfg.noiseP);
        recorded.push({
          targetEpisode: targets[nextIdx],
          episodes: pairState.episodes,
          analyticalAccuracy: diag.analyticalAccuracy,
          greedyAccuracy: diag.greedyAccuracy,
          activeSymbols: diag.activeSymbols,
          effectiveSymbols: diag.effectiveSymbols,
          mutualInfoBits: diag.mutualInfoBits,
          symbolUsage: diag.symbolUsage,
          senderLogits: Policy.cloneMatrix(pairState.sender.logits),
          receiverLogits: Policy.cloneMatrix(pairState.receiver.logits)
        });
        nextIdx++;
      }
    }

    maybeRecord();
    for (let b = 0; b < numBatches; b++) {
      trainBatch(pairState, cfg);
      maybeRecord();
    }
    return recorded;
  }

  return {
    JS_ALGO_VERSION: JS_ALGO_VERSION,
    DEFAULT_CONFIG: DEFAULT_CONFIG,
    mergeConfig: mergeConfig,
    linearAnneal: linearAnneal,
    computeBaseline: computeBaseline,
    pushBaseline: pushBaseline,
    createPairState: createPairState,
    clonePairState: clonePairState,
    createReadaptState: createReadaptState,
    runSingleEpisode: runSingleEpisode,
    computeBatchGradientsAndSample: computeBatchGradientsAndSample,
    applySimultaneousUpdate: applySimultaneousUpdate,
    trainBatch: trainBatch,
    trainPairBatches: trainPairBatches
  };
});
