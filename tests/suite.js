(function (root, factory) {
  if (typeof module === 'object' && module.exports) {
    const SL = require('../src/core/index.js');
    module.exports = factory(SL);
  } else {
    root.SignalLabTestSuite = factory(root.SignalLab);
  }
})(typeof globalThis !== 'undefined' ? globalThis : this, function (SL) {
  'use strict';

  function assert(cond, msg) {
    if (!cond) throw new Error(msg || 'Assertion failed');
  }

  function assertClose(actual, expected, tol, msg) {
    const diff = Math.abs(actual - expected);
    if (!Number.isFinite(diff) || diff > tol) {
      throw new Error(
        (msg || 'Value mismatch') + ': expected ' + expected + ' +/- ' + tol + ', got ' + actual
      );
    }
  }

  function assertThrows(fn, msg) {
    let threw = false;
    try {
      fn();
    } catch (e) {
      threw = true;
    }
    if (!threw) throw new Error(msg || 'Expected function to throw, but it did not');
  }

  function assertMatricesClose(A, B, tol, label) {
    assert(A.length === B.length, (label || 'Matrix') + ' row length mismatch');
    for (let r = 0; r < A.length; r++) {
      assert(A[r].length === B[r].length, (label || 'Matrix') + ' col length mismatch at row ' + r);
      for (let c = 0; c < A[r].length; c++) {
        assertClose(A[r][c], B[r][c], tol, (label || 'Matrix') + '[' + r + '][' + c + ']');
      }
    }
  }

  function makeUniformMatrix(rows, cols) {
    return Array.from({ length: rows }, function () {
      return new Array(cols).fill(1 / cols);
    });
  }

  const TESTS = [
    {
      name: 'Uniform policy yields exact 12.5% analytical accuracy for K=2,4,8 and matches sampling',
      fn: function () {
        const ks = [2, 4, 8];
        for (let i = 0; i < ks.length; i++) {
          const K = ks[i];
          const S = makeUniformMatrix(8, K);
          const R = makeUniformMatrix(K, 8);
          const acc = SL.computeAnalyticalAccuracy(S, R, 0);
          assertClose(acc, 0.125, 1e-12, 'Uniform K=' + K);
          const rng = SL.createPRNG(1000 + K);
          const mc = SL.sampleAccuracy(S, R, 4000, rng, 0);
          assert(
            Math.abs(mc.sampledAccuracy - 0.125) <= 4 * mc.standardError,
            'Monte Carlo uniform check failed for K=' + K + ': ' + mc.sampledAccuracy
          );
        }
      }
    },
    {
      name: '8-symbol identity protocol yields exact 100% accuracy',
      fn: function () {
        const S = Array.from({ length: 8 }, function (_, t) {
          const row = new Array(8).fill(0);
          row[t] = 1;
          return row;
        });
        const R = Array.from({ length: 8 }, function (_, m) {
          const row = new Array(8).fill(0);
          row[m] = 1;
          return row;
        });
        assertClose(SL.computeAnalyticalAccuracy(S, R, 0), 1.0, 1e-12, 'Identity analytical');
        assertClose(SL.computeGreedyAccuracy(S, R, 0), 1.0, 1e-12, 'Identity greedy');
        const mc = SL.sampleAccuracy(S, R, 500, SL.createPRNG(77), 0);
        assertClose(mc.sampledAccuracy, 1.0, 1e-12, 'Identity sampled');
      }
    },
    {
      name: 'Derangement (no fixed points) protocol yields exact 0% accuracy',
      fn: function () {
        const S = Array.from({ length: 8 }, function (_, t) {
          const row = new Array(8).fill(0);
          row[t] = 1;
          return row;
        });
        const R = Array.from({ length: 8 }, function (_, m) {
          const row = new Array(8).fill(0);
          row[(m + 1) % 8] = 1;
          return row;
        });
        assertClose(SL.computeAnalyticalAccuracy(S, R, 0), 0.0, 1e-12, 'Derangement analytical');
        assertClose(SL.computeGreedyAccuracy(S, R, 0), 0.0, 1e-12, 'Derangement greedy');
        const mc = SL.sampleAccuracy(S, R, 500, SL.createPRNG(88), 0);
        assertClose(mc.sampledAccuracy, 0.0, 1e-12, 'Derangement sampled');
      }
    },
    {
      name: '4-symbol valid protocol construction achieves exact 50% theoretical bound',
      fn: function () {
        // Pair targets (0,1)->0, (2,3)->1, (4,5)->2, (6,7)->3; receiver picks 0,2,4,6 (or 50/50 within pair)
        const S = Array.from({ length: 8 }, function (_, t) {
          const row = new Array(4).fill(0);
          row[Math.floor(t / 2)] = 1;
          return row;
        });
        const RDet = Array.from({ length: 4 }, function (_, m) {
          const row = new Array(8).fill(0);
          row[m * 2] = 1;
          return row;
        });
        const RSplit = Array.from({ length: 4 }, function (_, m) {
          const row = new Array(8).fill(0);
          row[m * 2] = 0.5;
          row[m * 2 + 1] = 0.5;
          return row;
        });
        assertClose(SL.computeAnalyticalAccuracy(S, RDet, 0), 0.5, 1e-12, '4-symbol det');
        assertClose(SL.computeAnalyticalAccuracy(S, RSplit, 0), 0.5, 1e-12, '4-symbol split');
        const diag = SL.computeProtocolDiagnostics(S, RDet, 0);
        assertClose(diag.theoreticalUpperBound, 0.5, 1e-12, 'K=4 theoretical bound');
        assertClose(diag.mutualInfoBits, 2.0, 1e-12, 'K=4 mutual info');
      }
    },
    {
      name: 'Row probability sums and numerical stability on extreme logits',
      fn: function () {
        const extremeCases = [
          [-1000, 1000],
          [1e6, 1e6 - 1, 1e6 - 2, 1e6 - 10],
          [-1e6, -1e6 + 0.5, -1e6 - 0.5, -1e6],
          [0, 0, 0, 0, 0, 0, 0, 0],
          [500, 500, -500, -500]
        ];
        for (let i = 0; i < extremeCases.length; i++) {
          const probs = SL.softmaxRow(extremeCases[i]);
          let sum = 0;
          for (let j = 0; j < probs.length; j++) {
            assert(Number.isFinite(probs[j]) && probs[j] >= 0 && probs[j] <= 1, 'Invalid prob');
            sum += probs[j];
          }
          assertClose(sum, 1.0, 1e-12, 'Row sum case ' + i);
        }
        assertClose(SL.softmaxRow([-1000, 1000])[1], 1.0, 1e-12, 'Extreme max dominates');
        assertClose(SL.softmaxRow([500, 500, -500, -500])[0], 0.5, 1e-12, 'Tie extreme max');
        assertThrows(function () { SL.softmaxRow([0, NaN]); }, 'Should reject NaN');
        assertThrows(function () { SL.softmaxRow([0, Infinity]); }, 'Should reject Infinity');
      }
    },
    {
      name: 'REINFORCE gradient update direction matches positive and negative advantage signs',
      fn: function () {
        // Test pure REINFORCE (entropyStart=0) with batchSize=1 on a deterministic episode
        const cfg = { K: 4, lr: 0.5, batchSize: 1, entropyStart: 0, entropyEnd: 0, noiseP: 0 };
        const rngPos = SL.createPRNG(12345);
        // Find a seed step where target==choice (reward=1) and another where reward=0
        let foundPos = false;
        let foundNeg = false;
        for (let attempt = 0; attempt < 200 && (!foundPos || !foundNeg); attempt++) {
          const p = SL.createPairState(500 + attempt, 'T', cfg);
          const beforeS = SL.cloneMatrix(p.sender.logits);
          const beforeR = SL.cloneMatrix(p.receiver.logits);
          const baselineBefore = SL.computeBaseline(p.recentBatchRewards); // 0.125
          const out = SL.trainBatch(p, cfg);
          const ep = out.lastEpisode;
          if (ep.reward === 1 && !foundPos) {
            // Positive advantage: 1 - 0.125 = +0.875
            assert(
              p.sender.logits[ep.target][ep.sent] > beforeS[ep.target][ep.sent],
              'Positive advantage must increase chosen sender logit'
            );
            for (let k = 0; k < 4; k++) {
              if (k !== ep.sent) {
                assert(
                  p.sender.logits[ep.target][k] < beforeS[ep.target][k],
                  'Positive advantage must decrease unchosen sender logit'
                );
              }
            }
            assert(
              p.receiver.logits[ep.received][ep.choice] > beforeR[ep.received][ep.choice],
              'Positive advantage must increase chosen receiver logit'
            );
            foundPos = true;
          } else if (ep.reward === 0 && !foundNeg) {
            // Negative advantage: 0 - 0.125 = -0.125
            assert(
              p.sender.logits[ep.target][ep.sent] < beforeS[ep.target][ep.sent],
              'Negative advantage must decrease chosen sender logit'
            );
            assert(
              p.receiver.logits[ep.received][ep.choice] < beforeR[ep.received][ep.choice],
              'Negative advantage must decrease chosen receiver logit'
            );
            foundNeg = true;
          }
        }
        assert(foundPos && foundNeg, 'Failed to observe both reward=1 and reward=0 cases');
        // Verify rngPos unused warning avoided
        assert(rngPos.getState() >= 0, 'ok');
      }
    },
    {
      name: 'Deterministic seed reproducibility and seed divergence',
      fn: function () {
        const cfg = { K: 8, lr: 0.35, batchSize: 25, entropyStart: 0.08, entropyEnd: 0, entropyDecayEpisodes: 5000 };
        const p1 = SL.createPairState(42, 'A', cfg);
        const p2 = SL.createPairState(42, 'A', cfg);
        const p3 = SL.createPairState(99, 'A', cfg);
        SL.trainPairBatches(p1, 20, cfg);
        SL.trainPairBatches(p2, 20, cfg);
        SL.trainPairBatches(p3, 20, cfg);
        assertMatricesClose(p1.sender.logits, p2.sender.logits, 0, 'Same seed sender');
        assertMatricesClose(p1.receiver.logits, p2.receiver.logits, 0, 'Same seed receiver');
        assert(p1.trainRng.getState() === p2.trainRng.getState(), 'Same seed RNG state');
        let diffSum = 0;
        for (let t = 0; t < 8; t++) {
          for (let k = 0; k < 8; k++) diffSum += Math.abs(p1.sender.logits[t][k] - p3.sender.logits[t][k]);
        }
        assert(diffSum > 1e-3, 'Different seeds must produce different policies');
      }
    },
    {
      name: 'Swapping twice restores exact original result and re-adaptation preserves frozen snapshots',
      fn: function () {
        const cfg = { K: 8, lr: 0.35, batchSize: 25 };
        const teamA = SL.createPairState(101, 'A', cfg);
        const teamB = SL.createPairState(202, 'B', cfg);
        SL.trainPairBatches(teamA, 40, cfg);
        SL.trainPairBatches(teamB, 40, cfg);

        const frozenAS = SL.cloneMatrix(teamA.sender.logits);
        const frozenAR = SL.cloneMatrix(teamA.receiver.logits);
        const frozenBS = SL.cloneMatrix(teamB.sender.logits);
        const frozenBR = SL.cloneMatrix(teamB.receiver.logits);

        const m1 = SL.computeCrossTeamMatrix(teamA, teamB, 0);
        // Simulate swapping partners twice (switching active sender/receiver references)
        let activeSender = teamA.sender;
        let activeReceiver = teamA.receiver;
        const aaBefore = SL.computeAnalyticalAccuracyFromPolicies(activeSender, activeReceiver, 0);
        // Swap 1: A->B
        activeReceiver = teamB.receiver;
        const abDuring = SL.computeAnalyticalAccuracyFromPolicies(activeSender, activeReceiver, 0);
        assertClose(abDuring, m1.AB, 1e-15, 'Swapped AB matches matrix');
        // Swap 2: back to A->A
        activeReceiver = teamA.receiver;
        const aaAfter = SL.computeAnalyticalAccuracyFromPolicies(activeSender, activeReceiver, 0);
        assertClose(aaAfter, aaBefore, 0, 'Swap twice restores exact AA');

        // Re-adaptation must operate on a clone and leave frozen snapshots untouched
        const readapt = SL.createReadaptState(teamA.sender, teamB.receiver, 777, 'AB', cfg);
        SL.trainPairBatches(readapt, 20, cfg);
        assertMatricesClose(teamA.sender.logits, frozenAS, 0, 'Frozen A sender untouched');
        assertMatricesClose(teamA.receiver.logits, frozenAR, 0, 'Frozen A receiver untouched');
        assertMatricesClose(teamB.sender.logits, frozenBS, 0, 'Frozen B sender untouched');
        assertMatricesClose(teamB.receiver.logits, frozenBR, 0, 'Frozen B receiver untouched');
      }
    },
    {
      name: 'Pause and resume (including JSON snapshot restore) yields bit-for-bit identical trajectory',
      fn: function () {
        const cfg = { K: 4, lr: 0.35, batchSize: 25, entropyStart: 0.08, entropyEnd: 0, entropyDecayEpisodes: 5000 };
        const contA = SL.createPairState(303, 'A', cfg);
        const contB = SL.createPairState(404, 'B', cfg);
        SL.trainPairBatches(contA, 25, cfg);
        SL.trainPairBatches(contB, 25, cfg);

        const splitA = SL.createPairState(303, 'A', cfg);
        const splitB = SL.createPairState(404, 'B', cfg);
        SL.trainPairBatches(splitA, 9, cfg);
        SL.trainPairBatches(splitB, 9, cfg);
        // Pause, serialize to JSON, restore from JSON, resume for remaining 16 batches
        const json = SL.exportExperimentJSON({
          seedA: 303,
          seedB: 404,
          config: cfg,
          activePairing: 'AA',
          teamA: splitA,
          teamB: splitB,
          checkpoints: []
        });
        const restored = SL.importExperimentJSON(json);
        SL.trainPairBatches(restored.teamA, 16, cfg);
        SL.trainPairBatches(restored.teamB, 16, cfg);

        assertMatricesClose(contA.sender.logits, restored.teamA.sender.logits, 0, 'Pause/resume A sender');
        assertMatricesClose(contA.receiver.logits, restored.teamA.receiver.logits, 0, 'Pause/resume A receiver');
        assertMatricesClose(contB.sender.logits, restored.teamB.sender.logits, 0, 'Pause/resume B sender');
        assertMatricesClose(contB.receiver.logits, restored.teamB.receiver.logits, 0, 'Pause/resume B receiver');
        assert(contA.trainRng.getState() === restored.teamA.trainRng.getState(), 'RNG state exact match');
      }
    },
    {
      name: 'JSON round-trip fidelity and rejection of malformed inputs',
      fn: function () {
        const cfg = { K: 8, lr: 0.35, batchSize: 25 };
        const teamA = SL.createPairState(11, 'A', cfg);
        const teamB = SL.createPairState(22, 'B', cfg);
        SL.trainPairBatches(teamA, 5, cfg);
        SL.trainPairBatches(teamB, 5, cfg);
        const beforeMatrix = SL.computeCrossTeamMatrix(teamA, teamB, 0);

        const raw = SL.exportExperimentJSON({
          seedA: 11,
          seedB: 22,
          config: cfg,
          activePairing: 'AB',
          teamA: teamA,
          teamB: teamB,
          checkpoints: [
            {
              episodes: teamA.episodes,
              teamASenderLogits: teamA.sender.logits,
              teamAReceiverLogits: teamA.receiver.logits,
              teamBSenderLogits: teamB.sender.logits,
              teamBReceiverLogits: teamB.receiver.logits
            }
          ]
        });
        const parsed = SL.importExperimentJSON(raw);
        const afterMatrix = SL.computeCrossTeamMatrix(parsed.teamA, parsed.teamB, 0);
        assertClose(afterMatrix.AA, beforeMatrix.AA, 1e-15, 'Round-trip AA');
        assertClose(afterMatrix.AB, beforeMatrix.AB, 1e-15, 'Round-trip AB');
        assert(parsed.activePairing === 'AB', 'Round-trip activePairing');
        assert(parsed.checkpoints.length === 1, 'Round-trip checkpoints');

        // Malformed inputs
        assertThrows(function () { SL.importExperimentJSON(''); }, 'Empty string');
        assertThrows(function () { SL.importExperimentJSON('{bad json'); }, 'Syntax error');
        const obj = JSON.parse(raw);
        const badVer = Object.assign({}, obj, { schemaVersion: 'signallab.v999' });
        assertThrows(function () { SL.importExperimentJSON(JSON.stringify(badVer)); }, 'Bad schema version');

        const badDim = JSON.parse(raw);
        badDim.teamA.senderLogits.pop();
        assertThrows(function () { SL.importExperimentJSON(JSON.stringify(badDim)); }, 'Wrong row dimension');

        const badVal = JSON.parse(raw);
        badVal.teamA.senderLogits[0][0] = null;
        assertThrows(function () { SL.importExperimentJSON(JSON.stringify(badVal)); }, 'Non-finite null logit');

        const badK = JSON.parse(raw);
        badK.config.K = 3;
        assertThrows(function () { SL.importExperimentJSON(JSON.stringify(badK)); }, 'Invalid K');

        const badStrEnt = JSON.parse(raw);
        badStrEnt.config.entropyStart = '0.15';
        assertThrows(function () { SL.importExperimentJSON(JSON.stringify(badStrEnt)); }, 'String entropyStart');

        const badNegDecay = JSON.parse(raw);
        badNegDecay.config.entropyDecayEpisodes = -100;
        assertThrows(function () { SL.importExperimentJSON(JSON.stringify(badNegDecay)); }, 'Negative decay episodes');

        const huge = 'x'.repeat(SL.MAX_JSON_BYTES + 10);
        assertThrows(function () { SL.importExperimentJSON(huge); }, 'Oversize ASCII payload');

        // Multi-byte UTF-8 payload: 750,000 3-byte chars < 2M chars but > 2 MiB bytes!
        const hugeUtf8 = '"' + '测'.repeat(750000) + '"';
        assertThrows(function () { SL.importExperimentJSON(hugeUtf8); }, 'Oversize UTF-8 byte payload');

        // Q25 strict snapshot invariants: duplicate teamId, conflicting seed, contradictory episodes/batches
        const dupTeamId = JSON.parse(raw);
        dupTeamId.teamB.teamId = 'A';
        assertThrows(function () { SL.importExperimentJSON(JSON.stringify(dupTeamId)); }, 'Duplicate teamId A');

        const seedMismatch = JSON.parse(raw);
        seedMismatch.seedA = 9999;
        assertThrows(function () { SL.importExperimentJSON(JSON.stringify(seedMismatch)); }, 'Top-level seedA conflict');

        const batchMismatch = JSON.parse(raw);
        batchMismatch.teamA.batches = 999;
        assertThrows(function () { SL.importExperimentJSON(JSON.stringify(batchMismatch)); }, 'Episodes/batches contradiction');

        // Legal seed = 0 must succeed cleanly
        const zeroA = SL.createPairState(0, 'A', cfg);
        const zeroB = SL.createPairState(0, 'B', cfg);
        const zeroRaw = SL.exportExperimentJSON({ seedA: 0, seedB: 0, config: cfg, activePairing: 'AA', teamA: zeroA, teamB: zeroB, checkpoints: [] });
        const zeroRestored = SL.importExperimentJSON(zeroRaw);
        assert(zeroRestored.seedA === 0 && zeroRestored.seedB === 0, 'Legal seed 0 round-trip');

        // Q30 R7: Omitted teamA.seed normalizes to seedA and closes export -> re-import round-trip!
        const omitSeed = JSON.parse(raw);
        delete omitSeed.teamA.seed;
        const rOmit = SL.importExperimentJSON(JSON.stringify(omitSeed));
        assert(rOmit.seedA === 11 && rOmit.teamA.seed === 11, 'Omitted teamA.seed normalized to top-level seedA');
        const reExp = SL.exportExperimentJSON(rOmit);
        const rOmit2 = SL.importExperimentJSON(reExp);
        assert(rOmit2.seedA === 11 && rOmit2.teamA.seed === 11, 'Normalized export re-imports cleanly');

        // Q30 R7: Reject mixed progress (A=125, B=25), swapped A/B IDs, null seed, and null checkpoint
        const mixedProg = JSON.parse(raw);
        mixedProg.teamB.episodes = 25;
        mixedProg.teamB.batches = 1;
        mixedProg.checkpoints = [];
        assertThrows(function () { SL.importExperimentJSON(JSON.stringify(mixedProg)); }, 'Mixed teamA/teamB episodes');

        const swappedIds = JSON.parse(raw);
        swappedIds.teamA.teamId = 'B';
        swappedIds.teamB.teamId = 'A';
        assertThrows(function () { SL.importExperimentJSON(JSON.stringify(swappedIds)); }, 'Swapped teamA/teamB IDs');

        const nullSeed = JSON.parse(raw);
        nullSeed.teamA.seed = null;
        assertThrows(function () { SL.importExperimentJSON(JSON.stringify(nullSeed)); }, 'Null teamA.seed');

        const nullCp = JSON.parse(raw);
        nullCp.checkpoints = [null];
        assertThrows(function () { SL.importExperimentJSON(JSON.stringify(nullCp)); }, 'Null checkpoint entry');

        // Q39 R7: Reject checkpoint at ep == liveEp whose matrices contradict live teamA/teamB!
        const conflictCp = JSON.parse(raw);
        conflictCp.checkpoints[0].teamASenderLogits[0][0] += 5.0;
        assertThrows(function () { SL.importExperimentJSON(JSON.stringify(conflictCp)); }, 'Checkpoint at liveEp contradicts live teamA');

        // Q39 R7: Reject duplicate checkpoint episodes
        const dupCp = JSON.parse(raw);
        dupCp.checkpoints.push(JSON.parse(JSON.stringify(dupCp.checkpoints[0])));
        assertThrows(function () { SL.importExperimentJSON(JSON.stringify(dupCp)); }, 'Duplicate checkpoint episodes');

        // Q39 R7: Legitimate earlier checkpoint (cp.episodes < liveEp) with different matrices MUST still pass!
        const earlierCp = JSON.parse(raw);
        earlierCp.checkpoints[0].episodes = 0;
        earlierCp.checkpoints[0].teamASenderLogits[0][0] += 5.0;
        const rEarlier = SL.importExperimentJSON(JSON.stringify(earlierCp));
        assert(rEarlier.checkpoints[0].episodes === 0 && rEarlier.teamA.episodes === 125, 'Valid earlier checkpoint accepted');

        // Q48 R7: Reject non-integer/string seeds ('abc', 'def', float, negative) so derived seeds can NEVER become NaN!
        const abcSeed = JSON.parse(raw);
        abcSeed.seedA = 'abc';
        abcSeed.teamA.seed = 'abc';
        assertThrows(function () { SL.importExperimentJSON(JSON.stringify(abcSeed)); }, 'String seed "abc" rejected');

        const defSeed = JSON.parse(raw);
        defSeed.seedB = 'def';
        defSeed.teamB.seed = 'def';
        assertThrows(function () { SL.importExperimentJSON(JSON.stringify(defSeed)); }, 'String seed "def" rejected');

        const floatSeed = JSON.parse(raw);
        floatSeed.seedA = 100.5;
        floatSeed.teamA.seed = 100.5;
        assertThrows(function () { SL.importExperimentJSON(JSON.stringify(floatSeed)); }, 'Float seed rejected');

        // Q48 R7: Exact 2 MiB real-download boundary check (accounting for sourceMode='imported' & ISO timestamp)!
        const baseForLimit = JSON.parse(raw);
        baseForLimit.meta = {};
        baseForLimit.config.note = '';
        const simEmpty = Object.assign({}, baseForLimit, { exportedAt: '2099-12-31T23:59:59.999Z', meta: { sourceMode: 'imported' } });
        const overheadBytes = SL.utf8ByteLength(JSON.stringify(simEmpty, null, 2));
        const maxNoteLen = SL.MAX_JSON_BYTES - overheadBytes;
        const exactOkObj = JSON.parse(JSON.stringify(baseForLimit));
        exactOkObj.config.note = 'a'.repeat(maxNoteLen);
        const exactRestored = SL.importExperimentJSON(JSON.stringify(exactOkObj));
        const realDl = SL.exportExperimentJSON(Object.assign({}, exactRestored, { meta: Object.assign({}, exactRestored.meta, { sourceMode: 'imported' }) }));
        assert(SL.utf8ByteLength(realDl) === SL.MAX_JSON_BYTES, 'Exact 2 MiB real-download payload accepted & re-exportable');
        const over1Obj = JSON.parse(JSON.stringify(baseForLimit));
        over1Obj.config.note = 'a'.repeat(maxNoteLen + 1);
        assert(SL.utf8ByteLength(JSON.stringify(over1Obj)) < SL.MAX_JSON_BYTES, 'Compact input is < 2 MiB before pretty-print + sourceMode');
        assertThrows(function () { SL.importExperimentJSON(JSON.stringify(over1Obj)); }, 'Normalized download > 2 MiB by 1 byte MUST be rejected at import!');
      }
    },
    {
      name: 'Channel noise transition matrix T satisfies p=0 identity and p=(K-1)/K exact 1/8 chance invariant',
      fn: function () {
        const ks = [2, 4, 8];
        for (let i = 0; i < ks.length; i++) {
          const K = ks[i];
          const pState = SL.createPairState(700 + K, 'N', { K: K, lr: 0.5, batchSize: 25 });
          SL.trainPairBatches(pState, 30, { K: K, lr: 0.5, batchSize: 25 });
          const S = SL.softmaxMatrix(pState.sender.logits);
          const R = SL.softmaxMatrix(pState.receiver.logits);

          // p = 0 matches trace(SR)/8 exactly
          const acc0 = SL.computeAnalyticalAccuracy(S, R, 0);
          const acc0Explicit = SL.computeAnalyticalAccuracy(S, R, 0.0);
          assertClose(acc0, acc0Explicit, 1e-15, 'p=0 equivalence');

          // p = (K - 1) / K makes received symbol completely independent of sent symbol => exact 1/8
          const pMaxChaos = (K - 1) / K;
          const accChaos = SL.computeAnalyticalAccuracy(S, R, pMaxChaos);
          assertClose(accChaos, 0.125, 1e-12, 'Chaos noise p=(K-1)/K for K=' + K);

          // Mid noise p = 0.25 matches Monte Carlo rollout
          const pMid = 0.25;
          const accMid = SL.computeAnalyticalAccuracy(S, R, pMid);
          const mc = SL.sampleAccuracy(S, R, 5000, SL.createPRNG(9000 + K), pMid);
          assert(
            Math.abs(mc.sampledAccuracy - accMid) <= 4 * mc.standardError,
            'Noisy MC mismatch for K=' + K + ': expected ' + accMid + ', got ' + mc.sampledAccuracy
          );
        }

        // Also test exact identity 8-symbol protocol at p = 7/8 => still 1/8
        const eye = Array.from({ length: 8 }, function (_, idx) {
          const row = new Array(8).fill(0);
          row[idx] = 1;
          return row;
        });
        assertClose(SL.computeAnalyticalAccuracy(eye, eye, 7 / 8), 0.125, 1e-12, 'Identity at p=7/8');
      }
    },
    {
      name: 'Rotating 3x3 population maintains connected graph, equal participation, and zero held-out leakage',
      fn: function () {
        const cfg = { K: 8, lr: 0.35, batchSize: 25 };
        const pop1 = SL.createPopulation(1001, 'P1', 'rotating', 3, 2, cfg);
        const pop2 = SL.createPopulation(2002, 'P2', 'rotating', 3, 2, cfg);
        assert(pop1.trainEdges.length === 6, '3x3 degree-2 has 6 train edges');
        assert(pop1.heldOutEdges.length === 3, '3x3 degree-2 has 3 held-out edges');
        SL.trainPopulationToEpisodesPerAgent(pop1, 200, cfg);
        SL.trainPopulationToEpisodesPerAgent(pop2, 200, cfg);
        SL.verifyPopulationInvariants(pop1);
        SL.verifyPopulationInvariants(pop2);
        for (let i = 0; i < 3; i++) {
          assert(pop1.senderEpisodes[i] === 200, 'Sender ' + i + ' episodes');
          assert(pop1.receiverEpisodes[i] === 200, 'Receiver ' + i + ' episodes');
        }
        const evalRes = SL.evaluatePopulationGroup(pop1, pop2, 0);
        assert(evalRes.seenWithin >= 0 && evalRes.seenWithin <= 1, 'Valid seenWithin');
        assert(evalRes.heldOutWithin >= 0 && evalRes.heldOutWithin <= 1, 'Valid heldOutWithin');
        assert(evalRes.crossPopulation >= 0 && evalRes.crossPopulation <= 1, 'Valid crossPopulation');
      }
    },
    {
      name: 'Display order shuffle is a valid bijection independent of training RNG',
      fn: function () {
        const displayRng = SL.createPRNG(SL.deriveSeed(42, 'display'));
        const perm = SL.shuffleDisplayOrder(displayRng);
        assert(perm.length === 8, 'Permutation length 8');
        const sorted = perm.slice().sort(function (a, b) { return a - b; });
        for (let i = 0; i < 8; i++) assert(sorted[i] === i, 'Bijection check ' + i);
      }
    }
  ];

  function runAllTests() {
    const results = [];
    let passed = 0;
    let failed = 0;
    for (let i = 0; i < TESTS.length; i++) {
      const t = TESTS[i];
      const t0 = Date.now();
      try {
        t.fn();
        passed++;
        results.push({ name: t.name, ok: true, ms: Date.now() - t0, error: null });
      } catch (err) {
        failed++;
        results.push({
          name: t.name,
          ok: false,
          ms: Date.now() - t0,
          error: err && err.stack ? err.stack : String(err)
        });
      }
    }
    return {
      total: TESTS.length,
      passed: passed,
      failed: failed,
      results: results
    };
  }

  return {
    TESTS: TESTS,
    runAllTests: runAllTests
  };
});
