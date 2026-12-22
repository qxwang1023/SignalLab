(function (root) {
  'use strict';

  /**
   * EngineBridge manages a single Web Worker when supported (http/https) and
   * transparently falls back to time-sliced main-thread execution on file://.
   *
   * Strict invariants:
   * - Only ONE active compute task at any time.
   * - Generation counter `jobId` cancels pending work and drops stale messages on pause/reset.
   * - Zero timers or redraws run when paused.
   * - Speed presets only change scheduling cadence, NEVER numerical training math.
   */
  function createEngineBridge() {
    const SL = root.SignalLab;
    let worker = null;
    let mode = 'main-thread';
    let jobId = 0;
    let pendingTimer = null;
    let inflightCallback = null;

    function tryInitWorker() {
      if (typeof Worker === 'undefined') return;
      if (typeof location !== 'undefined' && location.protocol === 'file:') {
        mode = 'main-thread (file:// fallback)';
        return;
      }
      try {
        const w = new Worker('src/worker/train-worker.js');
        w.onmessage = function (ev) {
          const msg = ev.data;
          if (!msg || msg.jobId !== jobId) return; // Drop stale messages!
          const cb = inflightCallback;
          inflightCallback = null;
          if (cb) cb(msg);
        };
        w.onerror = function () {
          // Graceful fallback if Worker fails to load for any host policy reason
          try { w.terminate(); } catch (_) {}
          worker = null;
          mode = 'main-thread (worker fallback)';
        };
        worker = w;
        mode = 'web-worker';
      } catch (_) {
        worker = null;
        mode = 'main-thread (file:// fallback)';
      }
    }

    tryInitWorker();

    function cancelAll() {
      jobId++;
      inflightCallback = null;
      if (pendingTimer !== null) {
        clearTimeout(pendingTimer);
        pendingTimer = null;
      }
      if (worker) {
        try {
          worker.postMessage({ type: 'cancel', jobId: jobId });
        } catch (_) {}
      }
    }

    function restorePair(raw, K) {
      return {
        teamId: raw.teamId,
        seed: raw.seed,
        K: K,
        sender: { role: 'sender', id: 'S_' + raw.teamId, K: K, logits: SL.cloneMatrix(raw.senderLogits) },
        receiver: { role: 'receiver', id: 'R_' + raw.teamId, K: K, logits: SL.cloneMatrix(raw.receiverLogits) },
        trainRng: SL.createPRNG(raw.trainRngState, true),
        episodes: raw.episodes,
        batches: raw.batches,
        recentBatchRewards: raw.recentBatchRewards.slice(),
        lastBatchMeanReward: raw.lastBatchMeanReward,
        lastEpisode: null
      };
    }

    function stepTeams(teamA, teamB, config, batches, onDone) {
      const thisJob = ++jobId;
      const cfg = SL.mergeConfig(config);

      if (worker) {
        inflightCallback = function (msg) {
          if (thisJob !== jobId) return;
          if (msg.type === 'error') {
            onDone(new Error(msg.message), null);
            return;
          }
          onDone(null, {
            teamA: restorePair(msg.teamA, cfg.K),
            teamB: restorePair(msg.teamB, cfg.K),
            lastEpisodeA: msg.lastEpisodeA,
            lastEpisodeB: msg.lastEpisodeB
          });
        };
        worker.postMessage({
          type: 'step_teams',
          jobId: thisJob,
          teamA: SL.serializePairState(teamA),
          teamB: SL.serializePairState(teamB),
          config: cfg,
          batches: batches
        });
        return thisJob;
      }

      // Main-thread time-sliced fallback: execute bounded slices <= 10 ms to keep UI responsive
      const cloneA = SL.clonePairState(teamA);
      const cloneB = SL.clonePairState(teamB);
      let remaining = Math.max(1, batches | 0);
      let lastA = null;
      let lastB = null;

      function runSlice() {
        pendingTimer = null;
        if (thisJob !== jobId) return;
        const sliceStart = performance.now();
        while (remaining > 0) {
          lastA = SL.trainBatch(cloneA, cfg);
          lastB = SL.trainBatch(cloneB, cfg);
          remaining--;
          if (performance.now() - sliceStart >= 10) break;
        }
        if (thisJob !== jobId) return;
        if (remaining > 0) {
          pendingTimer = setTimeout(runSlice, 0);
        } else {
          onDone(null, {
            teamA: cloneA,
            teamB: cloneB,
            lastEpisodeA: lastA ? lastA.lastEpisode : null,
            lastEpisodeB: lastB ? lastB.lastEpisode : null
          });
        }
      }

      pendingTimer = setTimeout(runSlice, 0);
      return thisJob;
    }

    function stepReadapt(pair, config, batches, onDone) {
      const thisJob = ++jobId;
      const cfg = SL.mergeConfig(config);

      if (worker) {
        inflightCallback = function (msg) {
          if (thisJob !== jobId) return;
          if (msg.type === 'error') {
            onDone(new Error(msg.message), null);
            return;
          }
          onDone(null, {
            pair: restorePair(msg.pair, cfg.K),
            lastEpisode: msg.lastEpisode
          });
        };
        worker.postMessage({
          type: 'step_readapt',
          jobId: thisJob,
          pair: SL.serializePairState(pair),
          config: cfg,
          batches: batches
        });
        return thisJob;
      }

      const cloneP = SL.clonePairState(pair);
      let remaining = Math.max(1, batches | 0);
      let lastRes = null;

      function runSlice() {
        pendingTimer = null;
        if (thisJob !== jobId) return;
        const sliceStart = performance.now();
        while (remaining > 0) {
          lastRes = SL.trainBatch(cloneP, cfg);
          remaining--;
          if (performance.now() - sliceStart >= 10) break;
        }
        if (thisJob !== jobId) return;
        if (remaining > 0) {
          pendingTimer = setTimeout(runSlice, 0);
        } else {
          onDone(null, {
            pair: cloneP,
            lastEpisode: lastRes ? lastRes.lastEpisode : null
          });
        }
      }

      pendingTimer = setTimeout(runSlice, 0);
      return thisJob;
    }

    function getMode() {
      return mode;
    }

    function destroy() {
      cancelAll();
      if (worker) {
        try { worker.terminate(); } catch (_) {}
        worker = null;
      }
    }

    return {
      stepTeams: stepTeams,
      stepReadapt: stepReadapt,
      cancelAll: cancelAll,
      getMode: getMode,
      destroy: destroy
    };
  }

  root.SignalLabEngineBridge = {
    createEngineBridge: createEngineBridge
  };
})(typeof globalThis !== 'undefined' ? globalThis : this);
