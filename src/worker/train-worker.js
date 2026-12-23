'use strict';

/**
 * SignalLab single Web Worker for background batch training (used over http/https).
 * Automatically bypassed in favor of time-sliced main-thread chunks when opened via file://.
 */

importScripts(
  '../core/prng.js',
  '../core/world.js',
  '../core/policy.js',
  '../core/metrics.js',
  '../core/trainer.js',
  '../core/population.js',
  '../core/serialization.js'
);

const SL = self.SignalLab;
let currentJobId = 0;

self.onmessage = function (ev) {
  const msg = ev.data;
  if (!msg || typeof msg !== 'object') return;

  if (msg.type === 'cancel') {
    currentJobId++;
    return;
  }

  if (msg.type === 'step_teams') {
    const jobId = msg.jobId;
    if (jobId < currentJobId) return;
    currentJobId = jobId;

    try {
      const cfg = SL.mergeConfig(msg.config);
      const teamA = restoreLightweight(msg.teamA, cfg.K);
      const teamB = restoreLightweight(msg.teamB, cfg.K);
      const steps = Math.max(1, Math.min(200, msg.batches | 0));
      let lastA = null;
      let lastB = null;
      for (let i = 0; i < steps; i++) {
        lastA = SL.trainBatch(teamA, cfg);
        lastB = SL.trainBatch(teamB, cfg);
      }
      if (jobId !== currentJobId) return;
      self.postMessage({
        type: 'step_teams_done',
        jobId: jobId,
        teamA: SL.serializePairState(teamA),
        teamB: SL.serializePairState(teamB),
        lastEpisodeA: lastA ? lastA.lastEpisode : null,
        lastEpisodeB: lastB ? lastB.lastEpisode : null
      });
    } catch (err) {
      self.postMessage({
        type: 'error',
        jobId: jobId,
        message: err && err.message ? err.message : String(err)
      });
    }
    return;
  }

  if (msg.type === 'step_readapt') {
    const jobId = msg.jobId;
    if (jobId < currentJobId) return;
    currentJobId = jobId;

    try {
      const cfg = SL.mergeConfig(msg.config);
      const pair = restoreLightweight(msg.pair, cfg.K);
      const steps = Math.max(1, Math.min(200, msg.batches | 0));
      let lastRes = null;
      for (let i = 0; i < steps; i++) {
        lastRes = SL.trainBatch(pair, cfg);
      }
      if (jobId !== currentJobId) return;
      self.postMessage({
        type: 'step_readapt_done',
        jobId: jobId,
        pair: SL.serializePairState(pair),
        lastEpisode: lastRes ? lastRes.lastEpisode : null
      });
    } catch (err) {
      self.postMessage({
        type: 'error',
        jobId: jobId,
        message: err && err.message ? err.message : String(err)
      });
    }
  }
};

function restoreLightweight(raw, K) {
  const sId = raw.senderId || (raw.teamId && raw.teamId.length === 2 ? 'S_' + raw.teamId[0] : 'S_' + raw.teamId);
  const rId = raw.receiverId || (raw.teamId && raw.teamId.length === 2 ? 'R_' + raw.teamId[1] : 'R_' + raw.teamId);
  return {
    teamId: raw.teamId,
    seed: raw.seed,
    K: K,
    sender: { role: 'sender', id: sId, K: K, logits: SL.cloneMatrix(raw.senderLogits) },
    receiver: { role: 'receiver', id: rId, K: K, logits: SL.cloneMatrix(raw.receiverLogits) },
    trainRng: SL.createPRNG(raw.trainRngState, true),
    episodes: raw.episodes,
    batches: raw.batches,
    recentBatchRewards: raw.recentBatchRewards.slice(),
    lastBatchMeanReward: raw.lastBatchMeanReward,
    lastEpisode: null
  };
}
