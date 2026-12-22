(function (root, factory) {
  let policyMod;
  if (typeof module === 'object' && module.exports) {
    policyMod = require('./policy.js');
    module.exports = factory(policyMod);
  } else {
    root.SignalLab = root.SignalLab || {};
    Object.assign(root.SignalLab, factory(root.SignalLab));
  }
})(typeof globalThis !== 'undefined' ? globalThis : this, function (Policy) {
  'use strict';

  const NUM_OBJECTS = 8;
  const LN2 = Math.LN2;

  function argmax(arr) {
    let bestIdx = 0;
    let bestVal = arr[0];
    for (let i = 1; i < arr.length; i++) {
      if (arr[i] > bestVal) {
        bestVal = arr[i];
        bestIdx = i;
      }
    }
    return bestIdx;
  }

  function rowEntropyNats(probs) {
    let h = 0;
    for (let i = 0; i < probs.length; i++) {
      const p = probs[i];
      if (p > 0) h -= p * Math.log(p);
    }
    return h;
  }

  /**
   * Exact analytical expected success probability for uniform targets:
   *   p = 0: trace(S R) / 8
   *   p > 0: trace(S T R) / 8
   * Computed via explicit loops, with strict dimension, row-sum, and theoretical bound guards.
   */
  function computeAnalyticalAccuracy(S, R, noiseP) {
    const pNoise = noiseP === undefined ? 0 : noiseP;
    if (!Array.isArray(S) || S.length !== NUM_OBJECTS || !Array.isArray(S[0])) {
      throw new RangeError('Sender probability matrix S must be 8 x K');
    }
    const K = S[0].length;
    Policy.validateProbabilityMatrix(S, NUM_OBJECTS, K, 'S');
    Policy.validateProbabilityMatrix(R, K, NUM_OBJECTS, 'R');

    let trace = 0;
    if (pNoise === 0) {
      for (let t = 0; t < NUM_OBJECTS; t++) {
        for (let m = 0; m < K; m++) {
          trace += S[t][m] * R[m][t];
        }
      }
    } else {
      const T = Policy.buildNoiseMatrix(K, pNoise);
      for (let t = 0; t < NUM_OBJECTS; t++) {
        for (let m = 0; m < K; m++) {
          const stm = S[t][m];
          if (stm === 0) continue;
          for (let m2 = 0; m2 < K; m2++) {
            trace += stm * T[m][m2] * R[m2][t];
          }
        }
      }
    }

    const acc = trace / NUM_OBJECTS;
    const upperBound = Math.min(K, NUM_OBJECTS) / NUM_OBJECTS;
    if (!Number.isFinite(acc) || acc < -1e-9 || acc > upperBound + 1e-9) {
      throw new Error(
        'Analytical accuracy out of theoretical bounds [0, ' +
          upperBound +
          ']: got ' +
          acc +
          ' (check matrix orientation or information leakage)'
      );
    }
    return Math.max(0, Math.min(upperBound, acc));
  }

  function computeAnalyticalAccuracyFromPolicies(senderPolicy, receiverPolicy, noiseP) {
    const S = Policy.softmaxMatrix(senderPolicy.logits);
    const R = Policy.softmaxMatrix(receiverPolicy.logits);
    return computeAnalyticalAccuracy(S, R, noiseP);
  }

  /**
   * Exact accuracy of the deterministic greedy (argmax) policies derived from S and R.
   */
  function computeGreedyAccuracy(S, R, noiseP) {
    const K = S[0].length;
    const SGreedy = new Array(NUM_OBJECTS);
    for (let t = 0; t < NUM_OBJECTS; t++) {
      const row = new Array(K).fill(0);
      row[argmax(S[t])] = 1;
      SGreedy[t] = row;
    }
    const RGreedy = new Array(K);
    for (let m = 0; m < K; m++) {
      const row = new Array(NUM_OBJECTS).fill(0);
      row[argmax(R[m])] = 1;
      RGreedy[m] = row;
    }
    return computeAnalyticalAccuracy(SGreedy, RGreedy, noiseP);
  }

  /**
   * Independent Monte Carlo verification using a dedicated evaluation RNG.
   */
  function sampleAccuracy(S, R, numEpisodes, evalRng, noiseP) {
    const K = S[0].length;
    const pNoise = noiseP === undefined ? 0 : noiseP;
    Policy.validateProbabilityMatrix(S, NUM_OBJECTS, K, 'S');
    Policy.validateProbabilityMatrix(R, K, NUM_OBJECTS, 'R');
    if (!Number.isInteger(numEpisodes) || numEpisodes <= 0) {
      throw new RangeError('numEpisodes must be a positive integer');
    }
    let hits = 0;
    for (let i = 0; i < numEpisodes; i++) {
      const target = evalRng.nextInt(NUM_OBJECTS);
      const sent = evalRng.sampleCategorical(S[target]);
      const received = Policy.applyChannelNoise(sent, K, pNoise, evalRng);
      const choice = evalRng.sampleCategorical(R[received]);
      if (choice === target) hits++;
    }
    const rate = hits / numEpisodes;
    const se = Math.sqrt((rate * (1 - rate)) / numEpisodes);
    return {
      sampledAccuracy: rate,
      hits: hits,
      total: numEpisodes,
      standardError: se
    };
  }

  /**
   * Comprehensive protocol diagnostics: analytical accuracy, greedy accuracy,
   * symbol usage distribution, active/effective symbol count, mutual info, entropies.
   */
  function computeProtocolDiagnostics(S, R, noiseP) {
    const pNoise = noiseP === undefined ? 0 : noiseP;
    const K = S[0].length;
    const analyticalAccuracy = computeAnalyticalAccuracy(S, R, pNoise);
    const greedyAccuracy = computeGreedyAccuracy(S, R, pNoise);
    const T = pNoise > 0 ? Policy.buildNoiseMatrix(K, pNoise) : null;

    // Effective received symbol distribution per target: ST[t][m']
    const ST = new Array(NUM_OBJECTS);
    for (let t = 0; t < NUM_OBJECTS; t++) {
      if (!T) {
        ST[t] = S[t].slice();
      } else {
        const row = new Array(K).fill(0);
        for (let m = 0; m < K; m++) {
          for (let m2 = 0; m2 < K; m2++) {
            row[m2] += S[t][m] * T[m][m2];
          }
        }
        ST[t] = row;
      }
    }

    // Marginal sent symbol usage u[m] = (1/8) sum_t S[t][m]
    const symbolUsage = new Array(K).fill(0);
    const recvSymbolUsage = new Array(K).fill(0);
    let senderCondEntNats = 0;
    let recvCondEntFromTargetNats = 0;
    for (let t = 0; t < NUM_OBJECTS; t++) {
      senderCondEntNats += rowEntropyNats(S[t]) / NUM_OBJECTS;
      recvCondEntFromTargetNats += rowEntropyNats(ST[t]) / NUM_OBJECTS;
      for (let m = 0; m < K; m++) {
        symbolUsage[m] += S[t][m] / NUM_OBJECTS;
        recvSymbolUsage[m] += ST[t][m] / NUM_OBJECTS;
      }
    }

    const marginalSentEntNats = rowEntropyNats(symbolUsage);
    const marginalRecvEntNats = rowEntropyNats(recvSymbolUsage);
    const mutualInfoBits = Math.max(0, (marginalRecvEntNats - recvCondEntFromTargetNats) / LN2);

    let receiverEntUniformNats = 0;
    let receiverEntWeightedNats = 0;
    for (let m = 0; m < K; m++) {
      const h = rowEntropyNats(R[m]);
      receiverEntUniformNats += h / K;
      receiverEntWeightedNats += recvSymbolUsage[m] * h;
    }

    let activeSymbols = 0;
    for (let m = 0; m < K; m++) {
      if (symbolUsage[m] > 0.02) activeSymbols++;
    }
    const effectiveSymbols = Math.exp(marginalSentEntNats);

    // Per-symbol posterior P(T=t | M=m) and receiver top guess
    const symbolDetails = new Array(K);
    for (let m = 0; m < K; m++) {
      let colSum = 0;
      for (let t = 0; t < NUM_OBJECTS; t++) colSum += S[t][m];
      const posterior = new Array(NUM_OBJECTS);
      for (let t = 0; t < NUM_OBJECTS; t++) {
        posterior[t] = colSum > 1e-12 ? S[t][m] / colSum : 1 / NUM_OBJECTS;
      }
      const topSenderTarget = argmax(posterior);
      const topReceiverChoice = argmax(R[m]);
      symbolDetails[m] = {
        symbolId: m,
        usage: symbolUsage[m],
        topSenderTarget: topSenderTarget,
        topSenderPosterior: posterior[topSenderTarget],
        posterior: posterior,
        topReceiverChoice: topReceiverChoice,
        topReceiverProb: R[m][topReceiverChoice],
        receiverProbs: R[m].slice()
      };
    }

    return {
      K: K,
      noiseP: pNoise,
      analyticalAccuracy: analyticalAccuracy,
      greedyAccuracy: greedyAccuracy,
      theoreticalUpperBound: Math.min(K, NUM_OBJECTS) / NUM_OBJECTS,
      chanceBaseline: 1 / NUM_OBJECTS,
      symbolUsage: symbolUsage,
      activeSymbols: activeSymbols,
      effectiveSymbols: effectiveSymbols,
      mutualInfoBits: mutualInfoBits,
      maxMutualInfoBits: Math.log(Math.min(K, NUM_OBJECTS)) / LN2,
      senderEntropyBits: senderCondEntNats / LN2,
      receiverEntropyBits: receiverEntWeightedNats / LN2,
      receiverEntropyUniformBits: receiverEntUniformNats / LN2,
      symbolDetails: symbolDetails
    };
  }

  /**
   * Evaluate AA, BB, AB, BA pairings using the exact frozen policies of Team A and Team B.
   * First letter = Sender, Second letter = Receiver.
   */
  function computeCrossTeamMatrix(teamA, teamB, noiseP) {
    const pNoise = noiseP === undefined ? 0 : noiseP;
    const SA = Policy.softmaxMatrix(teamA.sender.logits);
    const RA = Policy.softmaxMatrix(teamA.receiver.logits);
    const SB = Policy.softmaxMatrix(teamB.sender.logits);
    const RB = Policy.softmaxMatrix(teamB.receiver.logits);

    const aa = computeAnalyticalAccuracy(SA, RA, pNoise);
    const bb = computeAnalyticalAccuracy(SB, RB, pNoise);
    const ab = computeAnalyticalAccuracy(SA, RB, pNoise);
    const ba = computeAnalyticalAccuracy(SB, RA, pNoise);

    const aaGreedy = computeGreedyAccuracy(SA, RA, pNoise);
    const bbGreedy = computeGreedyAccuracy(SB, RB, pNoise);
    const abGreedy = computeGreedyAccuracy(SA, RB, pNoise);
    const baGreedy = computeGreedyAccuracy(SB, RA, pNoise);

    const ownMean = (aa + bb) / 2;
    const crossMean = (ab + ba) / 2;

    return {
      AA: aa,
      BB: bb,
      AB: ab,
      BA: ba,
      greedy: { AA: aaGreedy, BB: bbGreedy, AB: abGreedy, BA: baGreedy },
      ownMean: ownMean,
      crossMean: crossMean,
      swapDrop: ownMean - crossMean
    };
  }

  /**
   * Find the highest-confidence systematic cross-team mistranslation event:
   * Sender from one team sends symbol m for target t with high prob S[t][m],
   * its own receiver would decode t with high prob R_own[m][t],
   * yet the swapped receiver decodes a DIFFERENT object c != t with high prob R_other[m][c].
   */
  function findMostInterestingMistranslation(teamA, teamB) {
    const SA = Policy.softmaxMatrix(teamA.sender.logits);
    const RA = Policy.softmaxMatrix(teamA.receiver.logits);
    const SB = Policy.softmaxMatrix(teamB.sender.logits);
    const RB = Policy.softmaxMatrix(teamB.receiver.logits);
    const K = SA[0].length;

    let best = null;
    const directions = [
      { pair: 'AB', senderTeam: 'A', receiverTeam: 'B', S: SA, ROwn: RA, ROther: RB, SOwnOther: SB },
      { pair: 'BA', senderTeam: 'B', receiverTeam: 'A', S: SB, ROwn: RB, ROther: RA, SOwnOther: SA }
    ];

    for (let d = 0; d < directions.length; d++) {
      const dir = directions[d];
      for (let t = 0; t < NUM_OBJECTS; t++) {
        for (let m = 0; m < K; m++) {
          const pSend = dir.S[t][m];
          const pOwnCorrect = dir.ROwn[m][t];
          for (let c = 0; c < NUM_OBJECTS; c++) {
            if (c === t) continue;
            const pWrong = dir.ROther[m][c];
            // Score prioritizes confident sending + confident own-team meaning + confident wrong decoding
            const score = pSend * pOwnCorrect * pWrong;
            if (!best || score > best.score) {
              best = {
                pair: dir.pair,
                senderTeam: dir.senderTeam,
                receiverTeam: dir.receiverTeam,
                targetClass: t,
                symbolId: m,
                wrongChoiceClass: c,
                senderProb: pSend,
                ownReceiverCorrectProb: pOwnCorrect,
                otherReceiverWrongProb: pWrong,
                otherReceiverTrueTargetProb: dir.ROther[m][t],
                otherSenderProbForWrongClass: dir.SOwnOther[c][m],
                score: score
              };
            }
          }
        }
      }
    }
    return best;
  }

  return {
    argmax: argmax,
    rowEntropyNats: rowEntropyNats,
    computeAnalyticalAccuracy: computeAnalyticalAccuracy,
    computeAnalyticalAccuracyFromPolicies: computeAnalyticalAccuracyFromPolicies,
    computeGreedyAccuracy: computeGreedyAccuracy,
    sampleAccuracy: sampleAccuracy,
    computeProtocolDiagnostics: computeProtocolDiagnostics,
    computeCrossTeamMatrix: computeCrossTeamMatrix,
    findMostInterestingMistranslation: findMostInterestingMistranslation
  };
});
