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

  function validateAndRestorePairState(raw, expectedK, label) {
    if (!raw || typeof raw !== 'object') {
      throw new Error(label + ' must be an object');
    }
    if (raw.K !== expectedK) {
      throw new Error(label + '.K (' + raw.K + ') does not match config.K (' + expectedK + ')');
    }
    Policy.validateLogitsMatrix(raw.senderLogits, NUM_OBJECTS, expectedK, label + '.senderLogits');
    Policy.validateLogitsMatrix(raw.receiverLogits, expectedK, NUM_OBJECTS, label + '.receiverLogits');
    if (!Number.isInteger(raw.episodes) || raw.episodes < 0) {
      throw new Error(label + '.episodes must be a non-negative integer');
    }
    if (!Number.isInteger(raw.batches) || raw.batches < 0) {
      throw new Error(label + '.batches must be a non-negative integer');
    }
    if (!Number.isInteger(raw.trainRngState) || raw.trainRngState < 0 || raw.trainRngState > 4294967295) {
      throw new Error(label + '.trainRngState must be a valid uint32');
    }
    if (!Array.isArray(raw.recentBatchRewards) || raw.recentBatchRewards.length > 500) {
      throw new Error(label + '.recentBatchRewards must be a bounded array');
    }
    for (let i = 0; i < raw.recentBatchRewards.length; i++) {
      const v = raw.recentBatchRewards[i];
      if (typeof v !== 'number' || !Number.isFinite(v) || v < 0 || v > 1) {
        throw new Error(label + '.recentBatchRewards[' + i + '] out of [0,1]');
      }
    }
    const teamId = typeof raw.teamId === 'string' && raw.teamId.length > 0 ? raw.teamId : label;
    return {
      teamId: teamId,
      seed: raw.seed !== undefined ? raw.seed : 0,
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

    const teamA = validateAndRestorePairState(parsed.teamA, cfg.K, 'teamA');
    const teamB = validateAndRestorePairState(parsed.teamB, cfg.K, 'teamB');
    const checkpoints = validateCheckpointList(parsed.checkpoints, cfg.K);

    const seedA = parsed.seedA !== undefined ? parsed.seedA : teamA.seed;
    const seedB = parsed.seedB !== undefined ? parsed.seedB : teamB.seed;
    if (typeof seedA !== 'number' && typeof seedA !== 'string') {
      throw new Error('seedA must be a number or string');
    }
    if (typeof seedA === 'number' && !Number.isFinite(seedA)) {
      throw new Error('seedA must be finite');
    }
    if (typeof seedB !== 'number' && typeof seedB !== 'string') {
      throw new Error('seedB must be a number or string');
    }
    if (typeof seedB === 'number' && !Number.isFinite(seedB)) {
      throw new Error('seedB must be finite');
    }

    return {
      schemaVersion: SCHEMA_VERSION,
      exportedAt: typeof parsed.exportedAt === 'string' ? parsed.exportedAt : null,
      meta: parsed.meta && typeof parsed.meta === 'object' ? Object.assign({}, parsed.meta) : {},
      seedA: seedA,
      seedB: seedB,
      config: cfg,
      activePairing: activePairing,
      teamA: teamA,
      teamB: teamB,
      checkpoints: checkpoints
    };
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
