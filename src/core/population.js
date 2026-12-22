(function (root, factory) {
  if (typeof module === 'object' && module.exports) {
    const prng = require('./prng.js');
    const policy = require('./policy.js');
    const metrics = require('./metrics.js');
    const trainer = require('./trainer.js');
    module.exports = factory(prng, policy, metrics, trainer);
  } else {
    root.SignalLab = root.SignalLab || {};
    Object.assign(
      root.SignalLab,
      factory(root.SignalLab, root.SignalLab, root.SignalLab, root.SignalLab)
    );
  }
})(typeof globalThis !== 'undefined' ? globalThis : this, function (PRNG, Policy, Metrics, Trainer) {
  'use strict';

  /**
   * Build a connected d-regular bipartite training graph on N senders x N receivers
   * with strictly disjoint held-out pairs.
   * Requires N >= 3 and 2 <= degree <= N - 1.
   * For N=3, degree=2: 6 training edges forming a 6-cycle, 3 held-out edges.
   */
  function buildBipartitePlan(N, degree) {
    const n = N === undefined ? 3 : N;
    const d = degree === undefined ? 2 : degree;
    if (!Number.isInteger(n) || n < 3) {
      throw new RangeError('Population with held-out pairs requires N >= 3; got ' + n);
    }
    if (!Number.isInteger(d) || d < 2 || d >= n) {
      throw new RangeError('Degree d must satisfy 2 <= d <= N - 1; got d=' + d + ', N=' + n);
    }

    const trainEdges = [];
    const heldOutEdges = [];
    const adj = {};
    for (let i = 0; i < n; i++) {
      adj['S' + i] = [];
      adj['R' + i] = [];
    }

    for (let i = 0; i < n; i++) {
      for (let k = 0; k < n; k++) {
        const j = (i + k) % n;
        if (k < d) {
          trainEdges.push([i, j]);
          adj['S' + i].push('R' + j);
          adj['R' + j].push('S' + i);
        } else {
          heldOutEdges.push([i, j]);
        }
      }
    }

    // Verify graph connectivity via BFS
    const visited = { S0: true };
    const queue = ['S0'];
    while (queue.length > 0) {
      const cur = queue.shift();
      const neighbors = adj[cur];
      for (let idx = 0; idx < neighbors.length; idx++) {
        const nb = neighbors[idx];
        if (!visited[nb]) {
          visited[nb] = true;
          queue.push(nb);
        }
      }
    }
    if (Object.keys(visited).length !== 2 * n) {
      throw new Error('Constructed bipartite training graph is disconnected');
    }

    return {
      N: n,
      degree: d,
      trainEdges: trainEdges,
      heldOutEdges: heldOutEdges
    };
  }

  /**
   * Create a population of N senders and N receivers.
   * mode: 'rotating' (connected bipartite graph with held-out pairs) or 'fixed' (isolated pairs (i, i)).
   */
  function createPopulation(seed, popId, mode, N, degree, configOverrides) {
    const cfg = Trainer.mergeConfig(configOverrides);
    const n = N === undefined ? 3 : N;
    const isRotating = mode === 'rotating';
    const plan = isRotating
      ? buildBipartitePlan(n, degree === undefined ? 2 : degree)
      : {
          N: n,
          degree: 1,
          trainEdges: Array.from({ length: n }, function (_, i) {
            return [i, i];
          }),
          heldOutEdges: (function () {
            const arr = [];
            for (let i = 0; i < n; i++) {
              for (let j = 0; j < n; j++) {
                if (i !== j) arr.push([i, j]);
              }
            }
            return arr;
          })()
        };

    const senders = [];
    const receivers = [];
    const senderBaselines = [];
    const receiverBaselines = [];
    const senderEpisodes = new Array(n).fill(0);
    const receiverEpisodes = new Array(n).fill(0);
    const pairEpisodes = Array.from({ length: n }, function () {
      return new Array(n).fill(0);
    });

    for (let i = 0; i < n; i++) {
      const sRng = PRNG.createPRNG(PRNG.deriveSeed(seed, popId + '-S' + i + '-init'));
      const rRng = PRNG.createPRNG(PRNG.deriveSeed(seed, popId + '-R' + i + '-init'));
      senders.push(Policy.createSenderPolicy(cfg.K, sRng, cfg.initScale, popId + '_S' + i));
      receivers.push(Policy.createReceiverPolicy(cfg.K, rRng, cfg.initScale, popId + '_R' + i));
      senderBaselines.push([]);
      receiverBaselines.push([]);
    }

    return {
      popId: popId,
      mode: mode,
      seed: seed,
      K: cfg.K,
      N: n,
      degree: plan.degree,
      trainEdges: plan.trainEdges,
      heldOutEdges: plan.heldOutEdges,
      senders: senders,
      receivers: receivers,
      senderBaselines: senderBaselines,
      receiverBaselines: receiverBaselines,
      senderEpisodes: senderEpisodes,
      receiverEpisodes: receiverEpisodes,
      pairEpisodes: pairEpisodes,
      scheduleRng: PRNG.createPRNG(PRNG.deriveSeed(seed, popId + '-schedule')),
      trainRng: PRNG.createPRNG(PRNG.deriveSeed(seed, popId + '-train')),
      roundsCompleted: 0
    };
  }

  /**
   * Run one balanced round over all training edges in random order.
   * Guarantees every sender and every receiver plays exactly (degree * batchSize) episodes per round,
   * and held-out pairs NEVER appear.
   */
  function trainPopulationRound(pop, configOverrides) {
    const cfg = Trainer.mergeConfig(Object.assign({}, configOverrides, { K: pop.K }));
    const order = pop.scheduleRng.shuffle(pop.trainEdges);

    for (let e = 0; e < order.length; e++) {
      const sIdx = order[e][0];
      const rIdx = order[e][1];
      const sender = pop.senders[sIdx];
      const receiver = pop.receivers[rIdx];
      const bS = Trainer.computeBaseline(pop.senderBaselines[sIdx]);
      const bR = Trainer.computeBaseline(pop.receiverBaselines[rIdx]);
      // Entropy annealing progresses according to each agent's own experience
      const agentEp = pop.senderEpisodes[sIdx];

      const res = Trainer.computeBatchGradientsAndSample(
        sender,
        receiver,
        bS,
        bR,
        pop.trainRng,
        cfg,
        agentEp
      );
      Trainer.applySimultaneousUpdate(sender, receiver, res.gS, res.gR, cfg.lr);

      pop.senderEpisodes[sIdx] += cfg.batchSize;
      pop.receiverEpisodes[rIdx] += cfg.batchSize;
      pop.pairEpisodes[sIdx][rIdx] += cfg.batchSize;
      pop.senderBaselines[sIdx] = Trainer.pushBaseline(
        pop.senderBaselines[sIdx],
        res.batchMeanReward,
        cfg.baselineWindow
      );
      pop.receiverBaselines[rIdx] = Trainer.pushBaseline(
        pop.receiverBaselines[rIdx],
        res.batchMeanReward,
        cfg.baselineWindow
      );
    }

    pop.roundsCompleted += 1;
    verifyPopulationInvariants(pop);
    return pop.senderEpisodes[0];
  }

  /**
   * Strictly assert equal participation per agent and zero leakage on held-out pairs.
   */
  function verifyPopulationInvariants(pop) {
    const expected = pop.senderEpisodes[0];
    for (let i = 0; i < pop.N; i++) {
      if (pop.senderEpisodes[i] !== expected) {
        throw new Error('Unequal sender episode counts: ' + JSON.stringify(pop.senderEpisodes));
      }
      if (pop.receiverEpisodes[i] !== expected) {
        throw new Error('Unequal receiver episode counts: ' + JSON.stringify(pop.receiverEpisodes));
      }
    }
    for (let h = 0; h < pop.heldOutEdges.length; h++) {
      const sIdx = pop.heldOutEdges[h][0];
      const rIdx = pop.heldOutEdges[h][1];
      if (pop.pairEpisodes[sIdx][rIdx] !== 0) {
        throw new Error('Held-out pair (' + sIdx + ',' + rIdx + ') appeared in training!');
      }
    }
  }

  /**
   * Train a population until every participant has experienced exactly `targetEpisodesPerAgent`.
   */
  function trainPopulationToEpisodesPerAgent(pop, targetEpisodesPerAgent, configOverrides) {
    const cfg = Trainer.mergeConfig(Object.assign({}, configOverrides, { K: pop.K }));
    const stepPerRound = pop.degree * cfg.batchSize;
    if (targetEpisodesPerAgent % stepPerRound !== 0) {
      throw new RangeError(
        'targetEpisodesPerAgent (' +
          targetEpisodesPerAgent +
          ') must be divisible by degree*batchSize (' +
          stepPerRound +
          ') for exact equal participation'
      );
    }
    while (pop.senderEpisodes[0] < targetEpisodesPerAgent) {
      trainPopulationRound(pop, cfg);
    }
    verifyPopulationInvariants(pop);
    return pop.senderEpisodes[0];
  }

  /**
   * Evaluate a pair of independently trained populations (pop1, pop2):
   * - seenWithin: pairs that trained together inside pop1 and pop2
   * - heldOutWithin: never-paired combinations inside the same population
   * - crossPopulation: sender from one population with receiver from the other
   * Returns one group-level summary (one independent statistical unit).
   */
  function evaluatePopulationGroup(pop1, pop2, noiseP) {
    const pNoise = noiseP === undefined ? 0 : noiseP;

    function evalEdges(pop, edges) {
      let sumAnalytic = 0;
      let sumGreedy = 0;
      const details = [];
      for (let i = 0; i < edges.length; i++) {
        const sIdx = edges[i][0];
        const rIdx = edges[i][1];
        const S = Policy.softmaxMatrix(pop.senders[sIdx].logits);
        const R = Policy.softmaxMatrix(pop.receivers[rIdx].logits);
        const a = Metrics.computeAnalyticalAccuracy(S, R, pNoise);
        const g = Metrics.computeGreedyAccuracy(S, R, pNoise);
        sumAnalytic += a;
        sumGreedy += g;
        details.push({ s: sIdx, r: rIdx, analytical: a, greedy: g });
      }
      return {
        analyticalMean: sumAnalytic / edges.length,
        greedyMean: sumGreedy / edges.length,
        details: details
      };
    }

    const seen1 = evalEdges(pop1, pop1.trainEdges);
    const seen2 = evalEdges(pop2, pop2.trainEdges);
    const held1 = evalEdges(pop1, pop1.heldOutEdges);
    const held2 = evalEdges(pop2, pop2.heldOutEdges);

    let crossAnalyticSum = 0;
    let crossGreedySum = 0;
    let crossCount = 0;
    for (let i = 0; i < pop1.N; i++) {
      const S1 = Policy.softmaxMatrix(pop1.senders[i].logits);
      const S2 = Policy.softmaxMatrix(pop2.senders[i].logits);
      for (let j = 0; j < pop2.N; j++) {
        const R2 = Policy.softmaxMatrix(pop2.receivers[j].logits);
        const R1 = Policy.softmaxMatrix(pop1.receivers[j].logits);
        crossAnalyticSum += Metrics.computeAnalyticalAccuracy(S1, R2, pNoise);
        crossAnalyticSum += Metrics.computeAnalyticalAccuracy(S2, R1, pNoise);
        crossGreedySum += Metrics.computeGreedyAccuracy(S1, R2, pNoise);
        crossGreedySum += Metrics.computeGreedyAccuracy(S2, R1, pNoise);
        crossCount += 2;
      }
    }

    return {
      mode: pop1.mode,
      N: pop1.N,
      degree: pop1.degree,
      episodesPerAgent: pop1.senderEpisodes[0],
      seenWithin: (seen1.analyticalMean + seen2.analyticalMean) / 2,
      heldOutWithin: (held1.analyticalMean + held2.analyticalMean) / 2,
      crossPopulation: crossAnalyticSum / crossCount,
      greedy: {
        seenWithin: (seen1.greedyMean + seen2.greedyMean) / 2,
        heldOutWithin: (held1.greedyMean + held2.greedyMean) / 2,
        crossPopulation: crossGreedySum / crossCount
      },
      withinGeneralizationGap:
        (seen1.analyticalMean + seen2.analyticalMean) / 2 -
        (held1.analyticalMean + held2.analyticalMean) / 2,
      heldOutOverCrossGain:
        (held1.analyticalMean + held2.analyticalMean) / 2 - crossAnalyticSum / crossCount
    };
  }

  return {
    buildBipartitePlan: buildBipartitePlan,
    createPopulation: createPopulation,
    trainPopulationRound: trainPopulationRound,
    verifyPopulationInvariants: verifyPopulationInvariants,
    trainPopulationToEpisodesPerAgent: trainPopulationToEpisodesPerAgent,
    evaluatePopulationGroup: evaluatePopulationGroup
  };
});
