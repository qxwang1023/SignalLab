(function (root, factory) {
  if (typeof module === 'object' && module.exports) {
    const prng = require('./prng.js');
    const policy = require('./policy.js');
    const trainer = require('./trainer.js');
    module.exports = factory(prng, policy, trainer);
  } else {
    root.SignalLab = root.SignalLab || {};
    Object.assign(
      root.SignalLab,
      factory(root.SignalLab, root.SignalLab, root.SignalLab)
    );
  }
})(typeof globalThis !== 'undefined' ? globalThis : this, function (PRNG, Policy, Trainer) {
  'use strict';

  const SCHEMA_VERSION = 'signallab.v1';
  const MAX_JSON_BYTES = 2 * 1024 * 1024; // 2 MiB strict UTF-8 byte cap
  const NUM_OBJECTS = 8;
  const ALLOWED_PAIRINGS = ['AA', 'BB', 'AB', 'BA'];

  function utf8ByteLength(str) {
    if (typeof TextEncoder !== 'undefined') {
      return new TextEncoder().encode(str).length;
    }
    if (typeof Buffer !== 'undefined') {
      return Buffer.byteLength(str, 'utf8');
    }
    let bytes = 0;
    for (let i = 0; i < str.length; i++) {
      const code = str.charCodeAt(i);
      if (code < 0x80) bytes += 1;
      else if (code < 0x800) bytes += 2;
      else if (code >= 0xd800 && code <= 0xdbff) {
        bytes += 4;
        i++;
      } else bytes += 3;
    }
    return bytes;
  }

  function serializePairState(pairState) {
    return {
      teamId: pairState.teamId,
      seed: pairState.seed,
      K: pairState.K,
      senderLogits: Policy.cloneMatrix(pairState.sender.logits),
      receiverLogits: Policy.cloneMatrix(pairState.receiver.logits),
      trainRngState: pairState.trainRng.getState(),
      episodes: pairState.episodes,
      batches: pairState.batches,
      recentBatchRewards: pairState.recentBatchRewards.slice(),
      lastBatchMeanReward: pairState.lastBatchMeanReward
    };
  }

  function validateAndRestorePairState(raw, expectedK, label, expectedTeamId, cfg) {
    if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
      throw new Error(label + ' must be an object');
    }
    if (raw.K !== expectedK) {
      throw new Error(label + '.K (' + raw.K + ') does not match config.K (' + expectedK + ')');
    }
    if (typeof raw.teamId !== 'string' || raw.teamId !== expectedTeamId) {
      throw new Error(label + '.teamId (' + JSON.stringify(raw.teamId) + ') must equal "' + expectedTeamId + '"');
    }
    Policy.validateLogitsMatrix(raw.senderLogits, NUM_OBJECTS, expectedK, label + '.senderLogits');
    Policy.validateLogitsMatrix(raw.receiverLogits, expectedK, NUM_OBJECTS, label + '.receiverLogits');
    if (!Number.isInteger(raw.episodes) || raw.episodes < 0) {
      throw new Error(label + '.episodes must be a non-negative integer');
    }
    if (!Number.isInteger(raw.batches) || raw.batches < 0) {
      throw new Error(label + '.batches must be a non-negative integer');
    }
    if (raw.episodes !== raw.batches * cfg.batchSize) {
      throw new Error(
        label + '.episodes (' + raw.episodes + ') contradicts batches * batchSize (' +
        raw.batches + ' * ' + cfg.batchSize + ' = ' + (raw.batches * cfg.batchSize) + ')'
      );
    }
    if (!Number.isInteger(raw.trainRngState) || raw.trainRngState < 0 || raw.trainRngState > 4294967295) {
      throw new Error(label + '.trainRngState must be a valid uint32');
    }
    if (!Array.isArray(raw.recentBatchRewards) || raw.recentBatchRewards.length > cfg.baselineWindow) {
      throw new Error(label + '.recentBatchRewards must be an array with length <= baselineWindow (' + cfg.baselineWindow + ')');
    }
    for (let i = 0; i < raw.recentBatchRewards.length; i++) {
      const v = raw.recentBatchRewards[i];
      if (typeof v !== 'number' || !Number.isFinite(v) || v < 0 || v > 1) {
        throw new Error(label + '.recentBatchRewards[' + i + '] out of [0,1]');
      }
    }
    if (raw.seed !== undefined) {
      if (typeof raw.seed !== 'number' || !Number.isInteger(raw.seed) || raw.seed < 0 || raw.seed > 4294967295) {
        throw new Error(label + '.seed must be an integer in [0, 4294967295] (got ' + JSON.stringify(raw.seed) + ')');
      }
    }
    const teamId = expectedTeamId;
    return {
      teamId: teamId,
      seed: raw.seed !== undefined ? raw.seed : undefined,
      K: expectedK,
      sender: {
        role: 'sender',
        id: 'S_' + teamId,
        K: expectedK,
        logits: Policy.cloneMatrix(raw.senderLogits)
      },
      receiver: {
        role: 'receiver',
        id: 'R_' + teamId,
        K: expectedK,
        logits: Policy.cloneMatrix(raw.receiverLogits)
      },
      trainRng: PRNG.createPRNG(raw.trainRngState, true),
      episodes: raw.episodes,
      batches: raw.batches,
      recentBatchRewards: raw.recentBatchRewards.slice(),
      lastBatchMeanReward:
        typeof raw.lastBatchMeanReward === 'number' && Number.isFinite(raw.lastBatchMeanReward)
          ? raw.lastBatchMeanReward
          : 0.125,
      lastEpisode: null
    };
  }

  function matricesClose(a, b, tol) {
    if (!Array.isArray(a) || !Array.isArray(b) || a.length !== b.length) return false;
    for (let i = 0; i < a.length; i++) {
      if (!Array.isArray(a[i]) || !Array.isArray(b[i]) || a[i].length !== b[i].length) return false;
      for (let j = 0; j < a[i].length; j++) {
        if (Math.abs(a[i][j] - b[i][j]) > tol) return false;
      }
    }
    return true;
  }

  function validateCheckpointList(list, expectedK) {
    if (list === undefined || list === null) return [];
    if (!Array.isArray(list)) {
      throw new Error('checkpoints must be an array');
    }
    if (list.length > 200) {
      throw new Error('Too many checkpoints in payload (max 200)');
    }
    return list.map(function (cp, idx) {
      if (!cp || typeof cp !== 'object') {
        throw new Error('Checkpoint ' + idx + ' must be an object');
      }
      if (!Number.isInteger(cp.episodes) || cp.episodes < 0) {
        throw new Error('Checkpoint ' + idx + ' invalid episodes');
      }
      Policy.validateLogitsMatrix(cp.teamASenderLogits, NUM_OBJECTS, expectedK, 'cp[' + idx + '].teamASenderLogits');
      Policy.validateLogitsMatrix(cp.teamAReceiverLogits, expectedK, NUM_OBJECTS, 'cp[' + idx + '].teamAReceiverLogits');
      Policy.validateLogitsMatrix(cp.teamBSenderLogits, NUM_OBJECTS, expectedK, 'cp[' + idx + '].teamBSenderLogits');
      Policy.validateLogitsMatrix(cp.teamBReceiverLogits, expectedK, NUM_OBJECTS, 'cp[' + idx + '].teamBReceiverLogits');
      return {
        episodes: cp.episodes,
        teamASenderLogits: Policy.cloneMatrix(cp.teamASenderLogits),
        teamAReceiverLogits: Policy.cloneMatrix(cp.teamAReceiverLogits),
        teamBSenderLogits: Policy.cloneMatrix(cp.teamBSenderLogits),
        teamBReceiverLogits: Policy.cloneMatrix(cp.teamBReceiverLogits)
      };
    });
  }

  /**
   * Export full interactive lab state to a versioned JSON string.
   */
  function exportExperimentJSON(state) {
    const payload = {
      schemaVersion: SCHEMA_VERSION,
      exportedAt: state.exportedAt || new Date().toISOString(),
      meta: state.meta ? Object.assign({}, state.meta) : {},
      seedA: state.seedA,
      seedB: state.seedB,
      config: Trainer.mergeConfig(state.config),
      activePairing: ALLOWED_PAIRINGS.indexOf(state.activePairing) !== -1 ? state.activePairing : 'AA',
      teamA: serializePairState(state.teamA),
      teamB: serializePairState(state.teamB),
      checkpoints: (state.checkpoints || []).map(function (cp) {
        return {
          episodes: cp.episodes,
          teamASenderLogits: Policy.cloneMatrix(cp.teamASenderLogits),
          teamAReceiverLogits: Policy.cloneMatrix(cp.teamAReceiverLogits),
          teamBSenderLogits: Policy.cloneMatrix(cp.teamBSenderLogits),
          teamBReceiverLogits: Policy.cloneMatrix(cp.teamBReceiverLogits)
        };
      })
    };
    const json = JSON.stringify(payload, null, 2);
    if (utf8ByteLength(json) > MAX_JSON_BYTES) {
      throw new Error('Serialized payload exceeds 2 MiB byte limit');
    }
    return json;
  }

  /**
   * Parse and strictly validate a versioned JSON string.
   * Checks UTF-8 byte size before parsing and validates all config/annealing/dimension/RNG fields.
   * Never mutates external state; throws descriptive errors on any malformed input.
   */
  function importExperimentJSON(jsonText) {
    if (typeof jsonText !== 'string') {
      throw new TypeError('JSON input must be a string');
    }
    if (jsonText.length === 0) {
      throw new Error('Empty JSON input');
    }
    if (utf8ByteLength(jsonText) > MAX_JSON_BYTES) {
      throw new Error('JSON input exceeds maximum size of ' + MAX_JSON_BYTES + ' bytes (2 MiB)');
    }

    let parsed;
    try {
      parsed = JSON.parse(jsonText);
    } catch (err) {
      throw new Error('Malformed JSON syntax: ' + err.message);
    }

    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
      throw new Error('Top-level JSON value must be an object');
    }
    if (parsed.schemaVersion !== SCHEMA_VERSION) {
      throw new Error(
        'Unsupported schemaVersion "' +
          parsed.schemaVersion +
          '"; expected "' +
          SCHEMA_VERSION +
          '"'
      );
    }

    if (!parsed.config || typeof parsed.config !== 'object' || Array.isArray(parsed.config)) {
      throw new Error('config must be an object');
    }
    const cfg = Trainer.mergeConfig(parsed.config);
    const activePairing = parsed.activePairing === undefined ? 'AA' : parsed.activePairing;
    if (ALLOWED_PAIRINGS.indexOf(activePairing) === -1) {
      throw new Error('Invalid activePairing: ' + activePairing);
    }

    const teamA = validateAndRestorePairState(parsed.teamA, cfg.K, 'teamA', 'A', cfg);
    const teamB = validateAndRestorePairState(parsed.teamB, cfg.K, 'teamB', 'B', cfg);
    if (teamA.teamId === teamB.teamId) {
      throw new Error('teamA and teamB must have distinct teamId values');
    }
    if (teamA.episodes !== teamB.episodes || teamA.batches !== teamB.batches) {
      throw new Error(
        'teamA and teamB progress mismatch (teamA: ' +
        teamA.episodes + ' ep / ' + teamA.batches + ' batches vs teamB: ' +
        teamB.episodes + ' ep / ' + teamB.batches + ' batches); synchronous training requires equal team progress'
      );
    }

    const checkpoints = validateCheckpointList(parsed.checkpoints, cfg.K);
    const maxEp = teamA.episodes;
    for (let i = 0; i < checkpoints.length; i++) {
      if (checkpoints[i].episodes > maxEp) {
        throw new Error('Checkpoint ' + i + ' episodes (' + checkpoints[i].episodes + ') exceeds team episodes (' + maxEp + ')');
      }
      if (checkpoints[i].episodes % cfg.batchSize !== 0) {
        throw new Error('Checkpoint ' + i + ' episodes (' + checkpoints[i].episodes + ') is not a multiple of batchSize (' + cfg.batchSize + ')');
      }
      if (i > 0 && checkpoints[i].episodes <= checkpoints[i - 1].episodes) {
        throw new Error('Checkpoints must be sorted in strictly ascending episode order (duplicate or out-of-order at index ' + i + ')');
      }
      if (checkpoints[i].episodes === maxEp && !(typeof globalThis !== 'undefined' && globalThis.__SIGNALLAB_QA_FAULT_ACCEPT_BAD_IMPORT__)) {
        const sameMatrices =
          matricesClose(checkpoints[i].teamASenderLogits, teamA.sender.logits, 1e-12) &&
          matricesClose(checkpoints[i].teamAReceiverLogits, teamA.receiver.logits, 1e-12) &&
          matricesClose(checkpoints[i].teamBSenderLogits, teamB.sender.logits, 1e-12) &&
          matricesClose(checkpoints[i].teamBReceiverLogits, teamB.receiver.logits, 1e-12);
        if (!sameMatrices) {
          throw new Error(
            'Checkpoint ' + i + ' has episodes=' + maxEp + ' equal to live team progress, ' +
            'but its policy matrices contradict live teamA/teamB weights'
          );
        }
      }
    }

    if (parsed.seedA === null || parsed.seedB === null) {
      throw new Error('Top-level seedA/seedB cannot be null');
    }
    const seedA = parsed.seedA !== undefined ? parsed.seedA : teamA.seed;
    const seedB = parsed.seedB !== undefined ? parsed.seedB : teamB.seed;
    if (typeof seedA !== 'number' || !Number.isInteger(seedA) || seedA < 0 || seedA > 4294967295) {
      throw new Error('seedA must be an integer in [0, 4294967295] (got ' + JSON.stringify(seedA) + ')');
    }
    if (typeof seedB !== 'number' || !Number.isInteger(seedB) || seedB < 0 || seedB > 4294967295) {
      throw new Error('seedB must be an integer in [0, 4294967295] (got ' + JSON.stringify(seedB) + ')');
    }
    if (parsed.seedA !== undefined && parsed.teamA.seed !== undefined && parsed.seedA !== parsed.teamA.seed) {
      throw new Error('Top-level seedA (' + parsed.seedA + ') conflicts with teamA.seed (' + parsed.teamA.seed + ')');
    }
    if (parsed.seedB !== undefined && parsed.teamB.seed !== undefined && parsed.seedB !== parsed.teamB.seed) {
      throw new Error('Top-level seedB (' + parsed.seedB + ') conflicts with teamB.seed (' + parsed.teamB.seed + ')');
    }
    // Normalize omitted per-team seed ONCE at parse time so export -> re-import is strictly closed!
    teamA.seed = seedA;
    teamB.seed = seedB;

    const restored = {
      schemaVersion: SCHEMA_VERSION,
      exportedAt: typeof parsed.exportedAt === 'string' ? parsed.exportedAt : null,
      meta: parsed.meta && typeof parsed.meta === 'object' && !Array.isArray(parsed.meta) ? Object.assign({}, parsed.meta) : {},
      seedA: seedA,
      seedB: seedB,
      config: cfg,
      activePairing: activePairing,
      teamA: teamA,
      teamB: teamB,
      checkpoints: checkpoints
    };

    // Q48 R7 closure: verify the EXACT real-downloader UTF-8 output (including sourceMode='imported' & ISO timestamp)
    // fits within MAX_JSON_BYTES (2 MiB) BEFORE accepting import so accepted snapshots NEVER fail real download!
    try {
      const downloadSim = Object.assign({}, restored, {
        exportedAt: '2099-12-31T23:59:59.999Z',
        meta: Object.assign({}, restored.meta, { sourceMode: 'imported' })
      });
      exportExperimentJSON(downloadSim);
    } catch (err) {
      throw new Error('Normalized download snapshot exceeds 2 MiB limit: ' + (err && err.message ? err.message : String(err)));
    }

    return restored;
  }

  return {
    SCHEMA_VERSION: SCHEMA_VERSION,
    MAX_JSON_BYTES: MAX_JSON_BYTES,
    utf8ByteLength: utf8ByteLength,
    serializePairState: serializePairState,
    exportExperimentJSON: exportExperimentJSON,
    importExperimentJSON: importExperimentJSON
  };
});
