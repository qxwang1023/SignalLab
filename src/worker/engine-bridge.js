(function (root) {
  'use strict';

  /**
   * EngineBridge manages a single Web Worker when supported (http/https) and
   * transparently falls back to time-sliced main-thread execution on file://
   * or if Worker fails to load on its first request.
   *
   * Strict invariants (Q18-3 hardened):
   * - Only ONE active compute task at any time.
   * - Generation counter `jobId` cancels pending work and drops stale messages on pause/reset.
   * - If the Web Worker errors while a request is in flight, the uncommitted original request
   *   is recovered ONCE onto the main-thread fallback (never hanging in training=true at 0 ep).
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
    let inflightRequest = null; // Stores uncommitted args so Worker onerror can recover cleanly once
    let injectErrorNextCall = false;

    function handleWorkerFailure(reason) {
      if (worker) {
        try { worker.terminate(); } catch (_) {}
        worker = null;
      }
      mode = 'main-thread (worker error fallback)';

      const req = inflightRequest;
      inflightRequest = null;
      inflightCallback = null;

      if (!req || req.jobId !== jobId) return;
      if (req.retried) {
        req.onDone(new Error(reason || 'Worker compute failed after fallback'), null);
        return;
      }
      // Recover uncommitted original state ONCE on main-thread time-sliced engine
      req.retried = true;
      if (req.kind === 'teams') {
        runTeamsMainThread(req.jobId, req.teamA, req.teamB, req.cfg, req.batches, req.onDone);
      } else if (req.kind === 'readapt') {
        runReadaptMainThread(req.jobId, req.pair, req.cfg, req.batches, req.onDone);
      }
    }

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
          inflightRequest = null;
          if (cb) cb(msg);
        };
        w.onerror = function (ev) {
          if (ev && typeof ev.preventDefault === 'function') ev.preventDefault();
          handleWorkerFailure(ev && ev.message ? ev.message : 'Worker load/runtime error');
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
      inflightRequest = null;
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

    function runTeamsMainThread(thisJob, teamA, teamB, cfg, batches, onDone) {
      const cloneA = SL.clonePairState(teamA);
      const cloneB = SL.clonePairState(teamB);
      let remaining = Math.max(1, batches | 0);
      let lastA = null;
      let lastB = null;

      function runSlice() {
        pendingTimer = null;
        if (thisJob !== jobId) return;
        try {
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
        } catch (err) {
          onDone(err, null);
        }
      }

      pendingTimer = setTimeout(runSlice, 0);
    }

    function runReadaptMainThread(thisJob, pair, cfg, batches, onDone) {
      const cloneP = SL.clonePairState(pair);
      let remaining = Math.max(1, batches | 0);
      let lastRes = null;

      function runSlice() {
        pendingTimer = null;
        if (thisJob !== jobId) return;
        try {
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
        } catch (err) {
          onDone(err, null);
        }
      }

      pendingTimer = setTimeout(runSlice, 0);
    }

    function stepTeams(teamA, teamB, config, batches, onDone) {
      const thisJob = ++jobId;
      const cfg = SL.mergeConfig(config);

      if (worker) {
        inflightRequest = {
          jobId: thisJob,
          kind: 'teams',
          teamA: SL.clonePairState(teamA),
          teamB: SL.clonePairState(teamB),
          cfg: cfg,
          batches: batches,
          onDone: onDone,
          retried: false
        };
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
        if (injectErrorNextCall) {
          injectErrorNextCall = false;
          setTimeout(function () {
            if (thisJob === jobId) handleWorkerFailure('Simulated Worker first-load failure');
          }, 15);
          return thisJob;
        }
        try {
          worker.postMessage({
            type: 'step_teams',
            jobId: thisJob,
            teamA: SL.serializePairState(teamA),
            teamB: SL.serializePairState(teamB),
            config: cfg,
            batches: batches
          });
        } catch (err) {
          handleWorkerFailure(err && err.message ? err.message : String(err));
        }
        return thisJob;
      }

      runTeamsMainThread(thisJob, teamA, teamB, cfg, batches, onDone);
      return thisJob;
    }

    function stepReadapt(pair, config, batches, onDone) {
      const thisJob = ++jobId;
      const cfg = SL.mergeConfig(config);

      if (worker) {
        inflightRequest = {
          jobId: thisJob,
          kind: 'readapt',
          pair: SL.clonePairState(pair),
          cfg: cfg,
          batches: batches,
          onDone: onDone,
          retried: false
        };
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
        if (injectErrorNextCall) {
          injectErrorNextCall = false;
          setTimeout(function () {
            if (thisJob === jobId) handleWorkerFailure('Simulated Worker first-load failure');
          }, 15);
          return thisJob;
        }
        try {
          worker.postMessage({
            type: 'step_readapt',
            jobId: thisJob,
            pair: SL.serializePairState(pair),
            config: cfg,
            batches: batches
          });
        } catch (err) {
          handleWorkerFailure(err && err.message ? err.message : String(err));
        }
        return thisJob;
      }

      runReadaptMainThread(thisJob, pair, cfg, batches, onDone);
      return thisJob;
    }

    function simulateWorkerErrorOnce() {
      injectErrorNextCall = true;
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
      simulateWorkerErrorOnce: simulateWorkerErrorOnce,
      getMode: getMode,
      destroy: destroy
    };
  }

  root.SignalLabEngineBridge = {
    createEngineBridge: createEngineBridge
  };
})(typeof globalThis !== 'undefined' ? globalThis : this);
