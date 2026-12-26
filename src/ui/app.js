(function (root) {
  'use strict';

  const SL = root.SignalLab;
  const Bridge = root.SignalLabEngineBridge.createEngineBridge();
  const I18n = root.SignalLabI18n;
  const Render = root.SignalLabRenderers;

  const GUESS_STORAGE_KEY = 'signallab_guess_session_v1';
  const BATCH_STORAGE_KEY = 'signallab_browser_batch_v1';
  const READAPT_NODES = [0, 50, 200, 1000, 2000, 5000];
  const READAPT_TARGET_EPISODES = 5000;

  const SPEED_CADENCE = {
    slow: { batches: 2, delayMs: 240 },
    normal: { batches: 8, delayMs: 110 },
    fast: { batches: 24, delayMs: 25 }
  };

  // ==================== Application State ====================
  const pageOptions = new URLSearchParams(root.location?.search || '');
  const incomingCase = pageOptions.get('guide');
  const showGuide = ['049','059','067','070','071','072'].includes(incomingCase);
  const state = {
    lang: pageOptions.get('lang') === 'en' ? 'en' : 'zh',
    reducedMotion: false,
    sourceMode: 'snapshot', // 'snapshot' | 'scratch' | 'imported'
    config: SL.mergeConfig({}),
    seedA: 1001,
    seedB: 2001,
    teamA: null,
    teamB: null,
    activePairing: 'AA', // 'AA' | 'BB' | 'AB' | 'BA'
    checkpoints: [], // [{ cpId, episodes, teamASenderLogits, teamAReceiverLogits, teamBSenderLogits, teamBReceiverLogits }]
    nextCpId: 1,
    viewCheckpointIdx: -1, // legacy mirror index when pinned
    viewCheckpointPinned: null, // Q30 R6: stable immutable checkpoint snapshot object when viewing history
    selectedSymbol: 0,
    speed: 'normal',

    // Live execution state (mutually exclusive with browserBatch)
    isTraining: false,
    isReadapting: false,
    loopTimer: null,
    readaptPair: null,
    readaptPairingLabel: null,
    readaptHistory: [], // [{ episodes, analytical, greedy }]
    readaptSampledCache: null,

    // Display & independent evaluation RNGs (strictly isolated from training RNGs)
    displayRng: SL.createPRNG(SL.deriveSeed('ui-display', 'init')),
    liveEpisodeRng: SL.createPRNG(SL.deriveSeed('ui-live-episode', 'init')),
    evalSampleRng: SL.createPRNG(SL.deriveSeed('ui-eval-mc', 'init')),
    currentEpisode: null,
    currentDisplayOrder: [0, 1, 2, 3, 4, 5, 6, 7],
    sampledMatrixCache: null,

    // I Guess state (completely isolated from weights/config/eval RNG/readapt state)
    guessActive: false,
    guessPhase: 'learn', // 'learn' | 'quiz' | 'done'
    guessIndex: 0,
    guessTotalLearn: 4,
    guessTotalQuiz: 10,
    guessScore: 0,
    guessRng: null,
    guessRound: null, // { target, sent, received, corrupted, displayOrder, answered, userChoice, agentChoice, senderProbs, receiverProbs }

    // Replay & Batch tabs
    replayStep: 0,
    activeBatchTab: showGuide ? 'v080' : 'swap',
    guideStudy: showGuide ? incomingCase : '049',

    // Recoverable in-browser mini-batch runner (authoritative memory store + localStorage persistence)
    browserBatchRunning: false,
    browserBatchTimer: null,
    browserBatchMemStore: null,
    browserBatchStorageMode: 'localStorage',
    browserBatchRunsExecuted: 0
  };

  function tr(key) {
    return I18n.t(state.lang, key);
  }

  function objName(id) {
    const o = SL.getObject(id);
    return state.lang === 'en' ? o.labelEn : o.labelZh;
  }

  function objShort(id) {
    const o = SL.getObject(id);
    return state.lang === 'en' ? o.shortEn : o.shortZh;
  }

  function symName(id) {
    const s = SL.getSymbol(id, state.config.K);
    return state.lang === 'en' ? s.en : s.zh;
  }

  function fmtPct(v, digits) {
    if (v === null || v === undefined || !Number.isFinite(v)) return '--%';
    return (v * 100).toFixed(digits === undefined ? 1 : digits) + '%';
  }

  function $(id) {
    return document.getElementById(id);
  }

  function parseSeedInput(el, fallback) {
    if (!el) return fallback;
    const raw = String(el.value === undefined ? '' : el.value).trim();
    if (raw === '') return fallback;
    const n = Number(raw);
    return Number.isFinite(n) ? Math.trunc(n) : fallback;
  }

  function matricesEqual(a, b) {
    if (!Array.isArray(a) || !Array.isArray(b) || a.length !== b.length) return false;
    for (let i = 0; i < a.length; i++) {
      if (!Array.isArray(a[i]) || !Array.isArray(b[i]) || a[i].length !== b[i].length) return false;
      for (let j = 0; j < a[i].length; j++) {
        if (Math.abs(a[i][j] - b[i][j]) > 1e-12) return false;
      }
    }
    return true;
  }

  function clearReadaptState() {
    state.readaptPair = null;
    state.readaptPairingLabel = null;
    state.readaptHistory = [];
    state.readaptSampledCache = null;
  }

  function syncResponsiveDetails() {
    const det = $('sender-probs-details');
    if (!det) return;
    if (root.innerWidth <= 640) {
      det.removeAttribute('open');
    } else {
      det.setAttribute('open', '');
    }
  }

  // ==================== Policy View Helpers ====================
  function stampCheckpoints(list) {
    return (list || []).map(function (cp) {
      return Object.assign({}, cp, { cpId: cp.cpId !== undefined ? cp.cpId : (state.nextCpId++) });
    });
  }

  function findPinnedCheckpointIndex() {
    if (!state.viewCheckpointPinned) return -1;
    for (let i = 0; i < state.checkpoints.length; i++) {
      if (state.checkpoints[i].cpId === state.viewCheckpointPinned.cpId) return i;
    }
    return -1;
  }

  function getViewedTeams() {
    if (state.viewCheckpointPinned) {
      // Optional Q31 C2 fault-injection hook (off by default) to prove thinning drift is caught by normal R6 check
      if (root.__SIGNALLAB_QA_FAULT_THINNING_DRIFT__ && state.viewCheckpointIdx >= 0 && state.viewCheckpointIdx < state.checkpoints.length) {
        const drifted = state.checkpoints[state.viewCheckpointIdx];
        return {
          isHistorical: true,
          episodes: drifted.episodes,
          teamA: {
            sender: { role: 'sender', id: 'S_A', K: state.config.K, logits: drifted.teamASenderLogits },
            receiver: { role: 'receiver', id: 'R_A', K: state.config.K, logits: drifted.teamAReceiverLogits }
          },
          teamB: {
            sender: { role: 'sender', id: 'S_B', K: state.config.K, logits: drifted.teamBSenderLogits },
            receiver: { role: 'receiver', id: 'R_B', K: state.config.K, logits: drifted.teamBReceiverLogits }
          }
        };
      }
      const cp = state.viewCheckpointPinned;
      return {
        isHistorical: true,
        episodes: cp.episodes,
        teamA: {
          sender: { role: 'sender', id: 'S_A', K: state.config.K, logits: cp.teamASenderLogits },
          receiver: { role: 'receiver', id: 'R_A', K: state.config.K, logits: cp.teamAReceiverLogits }
        },
        teamB: {
          sender: { role: 'sender', id: 'S_B', K: state.config.K, logits: cp.teamBSenderLogits },
          receiver: { role: 'receiver', id: 'R_B', K: state.config.K, logits: cp.teamBReceiverLogits }
        }
      };
    }
    return {
      isHistorical: false,
      episodes: state.teamA ? state.teamA.episodes : 0,
      teamA: state.teamA,
      teamB: state.teamB
    };
  }

  function getActivePolicies(forLiveBench) {
    const viewed = getViewedTeams();
    if (
      forLiveBench &&
      !viewed.isHistorical &&
      state.readaptPair &&
      state.readaptPairingLabel === state.activePairing &&
      (state.activePairing === 'AB' || state.activePairing === 'BA')
    ) {
      const expSId = 'S_' + state.activePairing[0];
      const expRId = 'R_' + state.activePairing[1];
      if (state.readaptPair.sender.id === expSId && state.readaptPair.receiver.id === expRId) {
        return {
          sender: state.readaptPair.sender,
          receiver: state.readaptPair.receiver,
          senderLabel: state.activePairing[0],
          receiverLabel: state.activePairing[1],
          isReadapt: true,
          isHistorical: false,
          episodes: state.readaptPair.episodes
        };
      }
    }
    const sTeam = state.activePairing[0] === 'A' ? viewed.teamA : viewed.teamB;
    const rTeam = state.activePairing[1] === 'A' ? viewed.teamA : viewed.teamB;
    return {
      sender: sTeam.sender,
      receiver: rTeam.receiver,
      senderLabel: state.activePairing[0],
      receiverLabel: state.activePairing[1],
      isReadapt: false,
      isHistorical: viewed.isHistorical,
      episodes: viewed.episodes
    };
  }

  function makeEvalRng(tag) {
    // Q30 R8: Deterministic state-keyed evaluation stream (strictly decoupled from playback speed,
    // render cadence, and training RNG; identical state + pairing + noise + episode always yields identical sampled score).
    return SL.createPRNG(SL.deriveSeed('ui-eval-det|' + tag, 'mc'));
  }

  function computeReadaptSampledDeterministic(pair, pairingLabel) {
    const S = SL.softmaxMatrix(pair.sender.logits);
    const R = SL.softmaxMatrix(pair.receiver.logits);
    const tag = 'ra|' + state.seedA + '|' + state.seedB + '|K' + state.config.K + '|' + pairingLabel + '|ep' + pair.episodes + '|p' + state.config.noiseP;
    return SL.sampleAccuracy(S, R, 400, makeEvalRng(tag), state.config.noiseP).sampledAccuracy;
  }

  function policyMatricesSig(teamA, teamB) {
    const parts = [
      teamA.sender.logits,
      teamA.receiver.logits,
      teamB.sender.logits,
      teamB.receiver.logits
    ];
    let h = 2166136261 >>> 0;
    for (let p = 0; p < parts.length; p++) {
      const mat = parts[p];
      for (let i = 0; i < mat.length; i++) {
        const row = mat[i];
        for (let j = 0; j < row.length; j++) {
          const s = row[j].toFixed(9);
          for (let c = 0; c < s.length; c++) {
            h = Math.imul(h ^ s.charCodeAt(c), 16777619) >>> 0;
          }
          h = Math.imul(h ^ 44, 16777619) >>> 0;
        }
      }
    }
    return h.toString(16);
  }

  function refreshSampledMatrixCache() {
    const viewed = getViewedTeams();
    const SA = SL.softmaxMatrix(viewed.teamA.sender.logits);
    const RA = SL.softmaxMatrix(viewed.teamA.receiver.logits);
    const SB = SL.softmaxMatrix(viewed.teamB.sender.logits);
    const RB = SL.softmaxMatrix(viewed.teamB.receiver.logits);
    const N = 400;
    const p = state.config.noiseP;
    // Q39 R8 closure: key strictly by actual policy state + episodes + noise (independent of live vs historical display mode!)
    const scope = root.__SIGNALLAB_QA_FAULT_EVAL_MODE_SPLIT__
      ? (viewed.isHistorical ? ('cp' + viewed.episodes) : ('live' + viewed.episodes))
      : ('ep' + viewed.episodes + '|sig' + policyMatricesSig(viewed.teamA, viewed.teamB));
    const rng = makeEvalRng('mat|' + state.seedA + '|' + state.seedB + '|K' + state.config.K + '|' + scope + '|p' + p);
    state.sampledMatrixCache = {
      AA: SL.sampleAccuracy(SA, RA, N, rng, p).sampledAccuracy,
      BB: SL.sampleAccuracy(SB, RB, N, rng, p).sampledAccuracy,
      AB: SL.sampleAccuracy(SA, RB, N, rng, p).sampledAccuracy,
      BA: SL.sampleAccuracy(SB, RA, N, rng, p).sampledAccuracy,
      n: N
    };
  }

  function sampleLiveBenchEpisode() {
    const act = getActivePolicies(true);
    state.currentEpisode = SL.runSingleEpisode(act.sender, act.receiver, state.liveEpisodeRng, state.config.noiseP);
    state.currentDisplayOrder = SL.shuffleDisplayOrder(state.displayRng);
  }

  function recordCheckpointIfNeeded(force) {
    const ep = state.teamA.episodes;
    const last = state.checkpoints.length > 0 ? state.checkpoints[state.checkpoints.length - 1] : null;
    if (!force && last && ep - last.episodes < 250 && state.checkpoints.length > 2) return;
    if (last && last.episodes === ep) return;
    if (state.checkpoints.length >= 80) {
      // Thin older intermediate points while preserving first, recent, AND any currently pinned checkpoint!
      const pinnedId = (state.viewCheckpointPinned && !root.__SIGNALLAB_QA_FAULT_THINNING_DRIFT__)
        ? state.viewCheckpointPinned.cpId
        : null;
      const keep = [state.checkpoints[0]];
      for (let i = 1; i < state.checkpoints.length - 1; i++) {
        const cp = state.checkpoints[i];
        if ((i % 2 === 1) || (pinnedId !== null && cp.cpId === pinnedId)) {
          keep.push(cp);
        }
      }
      keep.push(state.checkpoints[state.checkpoints.length - 1]);
      state.checkpoints = keep;
      if (pinnedId !== null) {
        state.viewCheckpointIdx = findPinnedCheckpointIndex();
      }
    }
    state.checkpoints.push({
      cpId: state.nextCpId++,
      episodes: ep,
      teamASenderLogits: SL.cloneMatrix(state.teamA.sender.logits),
      teamAReceiverLogits: SL.cloneMatrix(state.teamA.receiver.logits),
      teamBSenderLogits: SL.cloneMatrix(state.teamB.sender.logits),
      teamBReceiverLogits: SL.cloneMatrix(state.teamB.receiver.logits)
    });
  }

  // ==================== Lifecycle & Job Control ====================
  function stopAllCompute() {
    Bridge.cancelAll();
    state.isTraining = false;
    state.isReadapting = false;
    if (state.loopTimer !== null) {
      clearTimeout(state.loopTimer);
      state.loopTimer = null;
    }
  }

  function stopBrowserBatch() {
    state.browserBatchRunning = false;
    if (state.browserBatchTimer !== null) {
      clearTimeout(state.browserBatchTimer);
      state.browserBatchTimer = null;
    }
  }

  function loadCanonicalSnapshot() {
    stopAllCompute();
    exitGuessMode(true);
    clearReadaptState();
    state.viewCheckpointIdx = -1;
    state.viewCheckpointPinned = null;

    if (root.SIGNALLAB_DEMO_SNAPSHOT) {
      try {
        const imported = SL.importExperimentJSON(JSON.stringify(root.SIGNALLAB_DEMO_SNAPSHOT));
        state.config = imported.config;
        state.seedA = imported.seedA;
        state.seedB = imported.seedB;
        state.teamA = imported.teamA;
        state.teamB = imported.teamB;
        state.activePairing = imported.activePairing || 'AA';
        state.checkpoints = stampCheckpoints(imported.checkpoints || []);
        state.sourceMode = 'snapshot';
        state.selectedSymbol = 0;
        syncControlsFromState();
        syncResponsiveDetails();
        refreshSampledMatrixCache();
        sampleLiveBenchEpisode();
        renderAll();
        return;
      } catch (err) {
        console.error('Failed to load embedded canonical snapshot:', err);
      }
    }
    resetFromScratch(8, 1001, 2001, 0.0, false);
  }

  function resetFromScratch(K, seedA, seedB, noiseP, autoStart) {
    stopAllCompute();
    exitGuessMode(true);
    clearReadaptState();
    state.viewCheckpointIdx = -1;
    state.viewCheckpointPinned = null;
    state.config = SL.mergeConfig({ K: K, noiseP: noiseP });
    state.seedA = seedA;
    state.seedB = seedB;
    state.teamA = SL.createPairState(seedA, 'A', state.config);
    state.teamB = SL.createPairState(seedB, 'B', state.config);
    state.activePairing = 'AA';
    state.checkpoints = [];
    state.selectedSymbol = 0;
    state.sourceMode = 'scratch';
    recordCheckpointIfNeeded(true);
    syncControlsFromState();
    syncResponsiveDetails();
    refreshSampledMatrixCache();
    sampleLiveBenchEpisode();
    renderAll();
    if (autoStart) startTraining();
  }

  function startTraining() {
    if (state.isTraining) return;
    stopBrowserBatch();
    exitGuessMode(true);
    const hadReadapt = Boolean(state.readaptPair);
    state.isReadapting = false;
    clearReadaptState();
    const wasHistorical = state.viewCheckpointPinned !== null;
    state.viewCheckpointIdx = -1;
    state.viewCheckpointPinned = null;
    if (wasHistorical || hadReadapt) {
      refreshSampledMatrixCache();
      if (!root.__SIGNALLAB_QA_FAULT_STALE_LIVE_EP__) {
        sampleLiveBenchEpisode();
      }
    }
    state.isTraining = true;
    renderAll();
    scheduleTrainTick();
  }

  function scheduleTrainTick() {
    if (!state.isTraining) return;
    const cadence = SPEED_CADENCE[state.speed] || SPEED_CADENCE.normal;
    Bridge.stepTeams(state.teamA, state.teamB, state.config, cadence.batches, function (err, res) {
      if (!state.isTraining) return;
      if (err) {
        stopAllCompute();
        showToast(tr('importFailPrefix') + err.message, false);
        renderAll();
        return;
      }
      state.teamA = res.teamA;
      state.teamB = res.teamB;
      recordCheckpointIfNeeded(false);
      // Q30 R6: When user is pinned to a historical checkpoint during background training,
      // DO NOT re-sample sampledMatrixCache or currentEpisode — keep viewed history 100% frozen!
      if (!state.viewCheckpointPinned) {
        refreshSampledMatrixCache();
        sampleLiveBenchEpisode();
      }
      renderAll();
      if (state.isTraining) {
        state.loopTimer = setTimeout(scheduleTrainTick, cadence.delayMs);
      }
    });
  }

  function startReadaptation() {
    if (state.activePairing !== 'AB' && state.activePairing !== 'BA') return;
    // Q24 + Q30 R8: Validate batchSize BEFORE stopping any active normal training!
    const bSize = state.config.batchSize;
    const allMilestonesDivisible = READAPT_NODES.every(function (n) {
      return n % bSize === 0;
    });
    if (!allMilestonesDivisible) {
      showToast(tr('readaptBatchIncompatible') + ' (batchSize=' + bSize + ')', false);
      return;
    }

    stopAllCompute();
    stopBrowserBatch();
    exitGuessMode(true);
    const wasHistorical = state.viewCheckpointPinned !== null;
    state.viewCheckpointIdx = -1;
    state.viewCheckpointPinned = null;
    if (wasHistorical) {
      refreshSampledMatrixCache();
      sampleLiveBenchEpisode();
    }

    if (
      state.readaptPair &&
      state.readaptPairingLabel === state.activePairing &&
      state.readaptPair.episodes >= READAPT_TARGET_EPISODES
    ) {
      state.isReadapting = false;
      showToast(tr('readaptDone'), true);
      renderAll();
      return;
    }

    if (!state.readaptPair || state.readaptPairingLabel !== state.activePairing) {
      const sPol = state.activePairing[0] === 'A' ? state.teamA.sender : state.teamB.sender;
      const rPol = state.activePairing[1] === 'A' ? state.teamA.receiver : state.teamB.receiver;
      const sSeed = state.activePairing[0] === 'A' ? Number(state.seedA) : Number(state.seedB);
      const rSeed = state.activePairing[1] === 'A' ? Number(state.seedA) : Number(state.seedB);
      const seed = sSeed * 31 + rSeed;
      state.readaptPair = SL.createReadaptState(sPol, rPol, seed, state.activePairing, state.config);
      state.readaptPairingLabel = state.activePairing;
      const S = SL.softmaxMatrix(state.readaptPair.sender.logits);
      const R = SL.softmaxMatrix(state.readaptPair.receiver.logits);
      state.readaptSampledCache = computeReadaptSampledDeterministic(state.readaptPair, state.readaptPairingLabel);
      state.readaptHistory = [{
        episodes: 0,
        analytical: SL.computeAnalyticalAccuracy(S, R, state.config.noiseP),
        greedy: SL.computeGreedyAccuracy(S, R, state.config.noiseP)
      }];
    }
    state.isReadapting = true;
    renderAll();
    scheduleReadaptTick();
  }

  function scheduleReadaptTick() {
    if (!state.isReadapting || !state.readaptPair) return;
    const ep = state.readaptPair.episodes;
    let nextMilestone = null;
    for (let i = 0; i < READAPT_NODES.length; i++) {
      if (READAPT_NODES[i] > ep) {
        nextMilestone = READAPT_NODES[i];
        break;
      }
    }
    if (nextMilestone === null) {
      state.isReadapting = false;
      renderAll();
      return;
    }
    const cadence = SPEED_CADENCE[state.speed] || SPEED_CADENCE.normal;
    const batchesToMilestone = Math.max(1, Math.ceil((nextMilestone - ep) / state.config.batchSize));
    const stepB = Math.min(cadence.batches, batchesToMilestone);

    Bridge.stepReadapt(state.readaptPair, state.config, stepB, function (err, res) {
      if (!state.isReadapting) return;
      if (err) {
        stopAllCompute();
        renderAll();
        return;
      }
      state.readaptPair = res.pair;
      const S = SL.softmaxMatrix(state.readaptPair.sender.logits);
      const R = SL.softmaxMatrix(state.readaptPair.receiver.logits);
      state.readaptSampledCache = computeReadaptSampledDeterministic(state.readaptPair, state.readaptPairingLabel);
      state.readaptHistory.push({
        episodes: state.readaptPair.episodes,
        analytical: SL.computeAnalyticalAccuracy(S, R, state.config.noiseP),
        greedy: SL.computeGreedyAccuracy(S, R, state.config.noiseP)
      });
      if (root.__SIGNALLAB_QA_FAULT_STOP_FIRST_STEP__) {
        state.isReadapting = false;
        if (!state.viewCheckpointPinned || root.__SIGNALLAB_QA_FAULT_READAPT_PINNED_JUMP__) {
          sampleLiveBenchEpisode();
        }
        renderAll();
        return;
      }
      // Q39 R6 closure: never jump the pinned single-episode display during background AB/BA readaptation!
      if (!state.viewCheckpointPinned || root.__SIGNALLAB_QA_FAULT_READAPT_PINNED_JUMP__) {
        sampleLiveBenchEpisode();
      }
      renderAll();
      if (state.isReadapting && state.readaptPair.episodes < READAPT_TARGET_EPISODES) {
        state.loopTimer = setTimeout(scheduleReadaptTick, cadence.delayMs);
      } else {
        state.isReadapting = false;
        renderAll();
      }
    });
  }

  function setPairing(nextPairing) {
    if (['AA', 'BB', 'AB', 'BA'].indexOf(nextPairing) === -1) return;
    if (state.isReadapting) stopAllCompute();
    if (nextPairing !== state.activePairing) {
      clearReadaptState();
    }
    state.activePairing = nextPairing;
    if (state.guessActive) {
      exitGuessMode(true);
    }
    sampleLiveBenchEpisode();
    renderAll();
  }

  function toggleSwapPartner() {
    const map = { AA: 'AB', AB: 'AA', BB: 'BA', BA: 'BB' };
    setPairing(map[state.activePairing] || 'AB');
  }

  // ==================== "I Guess" Mode (Zero Weight / Eval Mutation, Zero Spoilers) ====================
  function loadGuessHistory() {
    try {
      const raw = root.localStorage.getItem(GUESS_STORAGE_KEY);
      const arr = raw ? JSON.parse(raw) : [];
      return Array.isArray(arr) ? arr : [];
    } catch (_) {
      return [];
    }
  }

  function saveGuessHistory(list) {
    try {
      root.localStorage.setItem(GUESS_STORAGE_KEY, JSON.stringify(list.slice(-15)));
    } catch (_) {}
  }

  function enterGuessMode(optionalSeed) {
    stopAllCompute();
    state.guessActive = true;
    state.guessPhase = 'learn';
    state.guessIndex = 0;
    state.guessScore = 0;
    const seedVal = optionalSeed !== undefined ? (Number(optionalSeed) >>> 0) : ((Date.now() ^ 0x5a5a5a5a) >>> 0);
    state.guessRng = SL.createPRNG(seedVal);
    prepareGuessRound();
    renderAll();
  }

  function exitGuessMode(silent) {
    state.guessActive = false;
    state.guessRound = null;
    if (!silent) {
      renderAll();
    }
  }

  function prepareGuessRound() {
    const act = getActivePolicies(true);
    const S = SL.softmaxMatrix(act.sender.logits);
    const R = SL.softmaxMatrix(act.receiver.logits);
    const target = state.guessRng.nextInt(8);
    const sent = state.guessRng.sampleCategorical(S[target]);
    const received = SL.applyChannelNoise(sent, state.config.K, state.config.noiseP, state.guessRng);
    const agentChoice = state.guessRng.sampleCategorical(R[received]);
    const order = SL.shuffleDisplayOrder(state.guessRng);
    state.guessRound = {
      target: target,
      sent: sent,
      received: received,
      corrupted: received !== sent,
      displayOrder: order,
      answered: state.guessPhase === 'learn', // Learn examples reveal immediately with feedback
      userChoice: null,
      agentChoice: agentChoice,
      senderProbs: S[target].slice(),
      receiverProbs: R[received].slice()
    };
  }

  function submitGuessChoice(classId) {
    if (!state.guessActive || state.guessPhase !== 'quiz' || !state.guessRound || state.guessRound.answered) return;
    state.guessRound.answered = true;
    state.guessRound.userChoice = classId;
    if (classId === state.guessRound.target) {
      state.guessScore += 1;
    }
    if (root.__SIGNALLAB_QA_FAULT_WRONG_SCORE__ && state.guessIndex === 0) {
      state.guessScore += 1;
    }
    if (state.guessIndex + 1 >= state.guessTotalQuiz) {
      state.guessPhase = 'done';
      const hist = loadGuessHistory();
      hist.push({
        ts: new Date().toLocaleTimeString(),
        pairing: state.activePairing,
        K: state.config.K,
        score: state.guessScore,
        total: state.guessTotalQuiz
      });
      saveGuessHistory(hist);
    }
    renderAll();
  }

  function advanceGuess() {
    if (!state.guessActive) return;
    if (state.guessPhase === 'learn') {
      if (state.guessIndex + 1 < state.guessTotalLearn) {
        state.guessIndex += 1;
        prepareGuessRound();
      } else {
        state.guessPhase = 'quiz';
        state.guessIndex = 0;
        state.guessScore = 0;
        prepareGuessRound();
      }
      renderAll();
      return;
    }
    if (state.guessPhase === 'quiz') {
      if (!state.guessRound || !state.guessRound.answered) return;
      state.guessIndex += 1;
      prepareGuessRound();
      renderAll();
      return;
    }
    if (state.guessPhase === 'done') {
      state.guessPhase = 'quiz';
      state.guessIndex = 0;
      state.guessScore = 0;
      prepareGuessRound();
      renderAll();
    }
  }

  // ==================== Rendering: Screen 1 ====================
  function renderTopAndLabels() {
    document.documentElement.lang = state.lang === 'en' ? 'en' : 'zh-CN';
    $('brand-title').textContent = tr('appTitle');
    $('brand-tag').textContent = tr('appTag');
    $('partners-link').textContent = state.lang === 'en' ? 'Partners ↗' : '换人实验 ↗';
    $('partners-link').href = 'partners.html?lang=' + (state.lang === 'en' ? 'en' : 'zh');
    $('btn-lang').textContent = tr('langSwitch');
    $('btn-help').textContent = tr('helpBtn');

    $('btn-start').textContent = state.teamA.episodes > 0 && !state.isTraining ? tr('continueTrain') : tr('startTrain');
    $('btn-pause').textContent = tr('pauseTrain');
    $('btn-swap').textContent = (state.activePairing === 'AB' || state.activePairing === 'BA') ? tr('restorePartner') : tr('swapPartner');
    $('btn-guess').textContent = state.guessActive ? tr('exitGuess') : tr('iGuess');
    $('btn-guess').classList.toggle('active', state.guessActive);
    $('btn-scratch').textContent = tr('trainFromScratch');
    $('btn-step').textContent = tr('newSampleStep');

    $('lbl-analytic').textContent = tr('metricAnalytic');
    $('lbl-greedy').textContent = tr('metricGreedy');
    $('lbl-sampled').textContent = tr('metricSampled');
    $('lbl-bound').textContent = tr('metricBound');
    $('lbl-episodes').textContent = tr('metricEpisodes');

    $('sec-codebook-title').textContent = tr('secCodebook');
    $('click-symbol-hint').textContent = tr('clickSymbolHint');
    $('lbl-cp-slider').textContent = tr('checkpointSlider');
    $('team-a-cb-title').textContent = tr('teamACodebook');
    $('team-b-cb-title').textContent = tr('teamBCodebook');
    $('sec-matrix-title').textContent = tr('secMatrix');
    $('frozen-note').textContent = tr('frozenPreservedNote');
    $('sec-replay-title').textContent = tr('secReplay');
    $('btn-replay-prev').textContent = tr('replayPrev');
    $('btn-replay-next').textContent = tr('replayNext');
    $('btn-replay-copy').textContent = tr('replayCopy');
    $('sec-controls-title').textContent = tr('secControls');
    $('lbl-ctrl-k').textContent = tr('ctrlK');
    $('lbl-ctrl-seed-a').textContent = tr('ctrlSeedA');
    $('lbl-ctrl-seed-b').textContent = tr('ctrlSeedB');
    $('lbl-ctrl-speed').textContent = tr('ctrlSpeed');
    $('lbl-ctrl-rm').textContent = tr('ctrlReducedMotion');
    $('btn-apply-reset').textContent = tr('resetScratch');
    $('btn-load-canonical').textContent = tr('loadCanonical');
    $('btn-export-json').textContent = tr('exportJson');
    $('lbl-import-json').textContent = tr('importJson');
    $('sec-batch-title').textContent = tr('secBatch');
    $('batch-disclaimer').textContent = tr('batchDisclaimer');
    $('tab-swap').textContent = tr('tabSwap');
    $('tab-readapt').textContent = tr('tabReadapt');
    if ($('tab-forgetting')) $('tab-forgetting').textContent = tr('tabForgetting');
    if ($('tab-factorial')) $('tab-factorial').textContent = tr('tabFactorial');
    if ($('tab-mechanisms')) $('tab-mechanisms').textContent = tr('tabMechanisms');
    if ($('tab-retention')) $('tab-retention').textContent = tr('tabRetention');
    if ($('tab-v070')) $('tab-v070').textContent = tr('tabV070');
    if ($('tab-v080')) $('tab-v080').textContent = tr('tabV080');
    $('tab-pop').textContent = tr('tabPop');
    $('tab-noise').textContent = tr('tabNoise');
    $('tab-browser-batch').textContent = tr('tabBrowserBatch');
    $('worker-mode-status').textContent = tr('workerModeLabel') + ': ' + Bridge.getMode();
    $('candidates-note').textContent = tr('candidatesHeading');
    $('channel-title').textContent = tr('channelRole');
    const spSummary = $('sender-probs-summary');
    if (spSummary) spSummary.textContent = tr('senderProbsSummary');
  }

  function renderScreen1() {
    const act = getActivePolicies(true);
    const S = SL.softmaxMatrix(act.sender.logits);
    const R = SL.softmaxMatrix(act.receiver.logits);
    const p = state.config.noiseP;
    const analytic = SL.computeAnalyticalAccuracy(S, R, p);
    const greedy = SL.computeGreedyAccuracy(S, R, p);
    const bound = Math.min(state.config.K, 8) / 8;
    // Pure render: NEVER mutate evalSampleRng inside renderScreen1!
    const sampledVal = act.isReadapt
      ? state.readaptSampledCache
      : (state.sampledMatrixCache ? state.sampledMatrixCache[state.activePairing] : null);

    // Status badge & buttons
    const badge = $('mode-badge');
    if (act.isHistorical) {
      badge.className = 'badge badge-ochre';
      badge.textContent = tr('checkpointBadge') + ' (' + act.episodes + ')';
    } else if (act.isReadapt) {
      badge.className = 'badge badge-sage';
      badge.textContent = tr('readaptBadge');
    } else if (state.sourceMode === 'snapshot' && state.teamA.episodes === 15000) {
      badge.className = 'badge badge-teal';
      badge.textContent = tr('snapshotBadge');
    } else if (state.sourceMode === 'imported') {
      badge.className = 'badge badge-teal';
      badge.textContent = tr('importedBadge');
    } else {
      badge.className = 'badge badge-ochre';
      badge.textContent = tr('scratchBadge');
    }

    const pills = $('pairing-pills').querySelectorAll('.pairing-pill');
    pills.forEach(function (btn) {
      const code = btn.getAttribute('data-pairing');
      btn.className = 'pairing-pill';
      if (code === state.activePairing) {
        btn.classList.add(code === 'AA' || code === 'BB' ? 'active-own' : 'active-cross');
      }
    });
    $('pairing-desc').textContent = tr('pairing' + state.activePairing);

    $('btn-start').disabled = state.isTraining || state.isReadapting || state.guessActive;
    $('btn-pause').disabled = !(state.isTraining || state.isReadapting);
    const isSwapped = state.activePairing === 'AB' || state.activePairing === 'BA';
    const raBtn = $('btn-readapt');
    raBtn.hidden = !isSwapped || state.guessActive || act.isHistorical;
    raBtn.textContent = state.isReadapting ? tr('stopReadapt') : tr('readaptBtn');

    // Metric strip
    $('val-analytic').textContent = fmtPct(analytic);
    $('val-greedy').textContent = fmtPct(greedy);
    $('val-sampled').textContent = fmtPct(sampledVal);
    $('val-bound').textContent = fmtPct(bound, 0);
    $('val-chance').textContent = (state.lang === 'en' ? 'Chance ' : '随机 ') + '12.5%';
    $('val-episodes').textContent = String(act.episodes);
    const pendingK = Number($('ctrl-k').value);
    if (Number.isInteger(pendingK) && pendingK !== state.config.K) {
      $('val-k-pill').textContent = state.lang === 'en'
        ? ('K=' + state.config.K + ' (pending K=' + pendingK + ')')
        : ('K=' + state.config.K + '（待切换 K=' + pendingK + '）');
    } else {
      $('val-k-pill').textContent = 'K=' + state.config.K;
    }
    $('channel-noise-badge').textContent = (state.lang === 'en' ? 'Noise p=' : '噪声 p=') + p.toFixed(2);

    // Determine episode to render (Guess vs Live Bench)
    const isGuess = state.guessActive && state.guessRound;
    const ep = isGuess ? state.guessRound : state.currentEpisode;
    const hideTarget = isGuess && state.guessPhase === 'quiz' && !ep.answered;
    const displayOrder = isGuess ? ep.displayOrder : state.currentDisplayOrder;

    // Lock Screen 2 spoiler panels for the ENTIRE blind quiz phase (Q18-1)
    const lockSpoilers = state.guessActive && state.guessPhase === 'quiz';
    ['sec-codebook', 'sec-matrix', 'sec-replay', 'sec-controls'].forEach(function (secId) {
      const secEl = $(secId);
      if (secEl) secEl.hidden = lockSpoilers;
    });
    const lockNotice = $('blind-quiz-lock-notice');
    if (lockNotice) {
      lockNotice.hidden = !lockSpoilers;
      lockNotice.textContent = tr('blindLockNotice');
    }

    // Sender Column
    $('sender-title').textContent = tr('senderRole') + ' · ' + (state.lang === 'en' ? 'Team ' : '') + act.senderLabel + (state.lang === 'zh' ? '队' : '');
    $('sender-badge').textContent = hideTarget ? tr('hiddenTargetTitle') : (state.lang === 'en' ? 'Knows Target Only' : '仅知目标');
    const targetStage = $('sender-target-stage');
    const senderBars = $('sender-prob-bars');
    const senderDetails = $('sender-probs-details');

    if (hideTarget) {
      // STRICT ZERO-SPOILER DOM AND ACCESSIBILITY
      targetStage.className = 'target-stage target-hidden-box';
      targetStage.innerHTML =
        '<div style="font-size:2rem;font-weight:800;" aria-hidden="true">?</div>' +
        '<div class="target-name">' + tr('hiddenTargetTitle') + '</div>' +
        '<div class="muted" style="max-width:220px;">' + tr('hiddenTargetDesc') + '</div>';
      senderBars.innerHTML = '';
      if (senderDetails) senderDetails.hidden = true;
    } else {
      const targetObj = SL.getObject(ep.target);
      targetStage.className = 'target-stage';
      targetStage.innerHTML =
        Render.renderObjectSVG(targetObj, 78, 'sender-t') +
        '<div class="target-name">' + objName(ep.target) + '</div>' +
        '<div class="muted">' + tr('targetHeading') + '</div>';

      let barsHtml = '';
      for (let k = 0; k < state.config.K; k++) {
        const pk = ep.senderProbs[k];
        const isSent = k === ep.sent;
        barsHtml +=
          '<div class="mini-bar-row">' +
          '<span style="font-weight:' + (isSent ? '800' : '500') + ';">M' + (k + 1) + '</span>' +
          '<div class="mini-bar-track"><div class="mini-bar-fill' + (isSent ? ' active-sent' : '') + '" style="width:' + (pk * 100).toFixed(1) + '%"></div></div>' +
          '<span class="tabular" style="text-align:right;">' + (pk * 100).toFixed(0) + '%</span>' +
          '</div>';
      }
      senderBars.innerHTML = barsHtml;
      if (senderDetails) senderDetails.hidden = false;
    }

    // Channel Center Column
    const symShown = ep.received;
    let outcomeHtml = '';
    if (hideTarget) {
      outcomeHtml = '<span class="outcome-pill outcome-pending">' + tr('pendingTag') + '</span>';
    } else {
      const chosen = isGuess ? (state.guessPhase === 'learn' ? ep.agentChoice : ep.userChoice) : ep.choice;
      const isHit = chosen === ep.target;
      outcomeHtml = '<span class="outcome-pill ' + (isHit ? 'outcome-hit' : 'outcome-miss') + '">' + (isHit ? tr('hitTag') : tr('missTag')) + '</span>';
    }

    let noiseBanner = '';
    // CRITICAL (Q18-1): NEVER reveal ep.sent or noise flip before the player answers in blind quiz!
    if (!hideTarget && ep.corrupted) {
      noiseBanner =
        '<div class="noise-alert">' +
        tr('sentSymbolLabel') + ' ' + symName(ep.sent) + ' → ' + tr('noiseCorrupted') + ' ' + symName(ep.received) +
        '</div>';
    }
    const pulseCls = !state.reducedMotion && (state.isTraining || state.isReadapting) ? ' pulse' : '';
    $('channel-stage').innerHTML =
      '<div class="channel-arrow">' + tr('sentSymbolLabel') + ' → ' + tr('recvSymbolLabel') + '</div>' +
      '<div class="symbol-badge-large' + pulseCls + '" aria-label="' + symName(symShown) + '">' +
        Render.renderSymbolSVG(symShown, 60) +
      '</div>' +
      '<div style="font-weight:800;font-size:1rem;">' + symName(symShown) + ' <span class="muted">(M' + (symShown + 1) + ')</span></div>' +
      noiseBanner +
      outcomeHtml;

    // Receiver Column (8 candidates in independently shuffled display order)
    $('receiver-title').textContent = isGuess
      ? (tr('receiverRole') + ' · ' + (state.lang === 'en' ? 'You' : '你'))
      : (tr('receiverRole') + ' · ' + (state.lang === 'en' ? 'Team ' : '') + act.receiverLabel + (state.lang === 'zh' ? '队' : ''));

    const chosenClass = isGuess ? (state.guessPhase === 'learn' ? ep.agentChoice : ep.userChoice) : ep.choice;
    let gridHtml = '';
    for (let slot = 0; slot < 8; slot++) {
      const cid = displayOrder[slot];
      const obj = SL.getObject(cid);
      const isChosen = !hideTarget && cid === chosenClass;
      const isTrue = !hideTarget && cid === ep.target;
      let cls = 'cand-btn';
      if (hideTarget) {
        cls += ' interactive';
      } else {
        if (isChosen && isTrue) cls += ' is-chosen-hit';
        else if (isChosen && !isTrue) cls += ' is-chosen-miss';
        else if (isTrue) cls += ' is-true-target';
      }

      const probBar = hideTarget
        ? ''
        : '<div class="cand-prob"><div class="cand-prob-fill" style="width:' + (ep.receiverProbs[cid] * 100).toFixed(1) + '%"></div></div>' +
          '<span class="cand-prob-txt">' + (ep.receiverProbs[cid] * 100).toFixed(0) + '%</span>';

      // CRITICAL: During hideTarget, aria-label contains ONLY slot number and object name — NEVER hit/target info!
      const ariaLbl = (slot + 1) + '. ' + objName(cid);
      gridHtml +=
        '<button type="button" class="' + cls + '" data-slot="' + slot + '" data-class="' + cid + '"' +
        (hideTarget ? '' : ' disabled') + ' aria-label="' + ariaLbl + '">' +
        '<span class="cand-slot-num">' + (slot + 1) + '</span>' +
        Render.renderObjectSVG(obj, 42, 'cand-' + slot) +
        '<span class="cand-label">' + objShort(cid) + '</span>' +
        probBar +
        '</button>';
    }
    const candGrid = $('candidates-grid');
    candGrid.innerHTML = gridHtml;
    if (hideTarget) {
      candGrid.querySelectorAll('button.cand-btn').forEach(function (btn) {
        btn.addEventListener('click', function () {
          submitGuessChoice(Number(btn.getAttribute('data-class')));
        });
      });
    }

    // Guess panel visibility & contents
    const gPanel = $('guess-panel');
    gPanel.hidden = !state.guessActive;
    if (state.guessActive) {
      $('guess-heading').textContent = tr('guessTitle');
      const phaseBadge = $('guess-phase-badge');
      const gAction = $('btn-guess-action');
      const gProg = $('guess-progress-txt');
      if (state.guessPhase === 'learn') {
        phaseBadge.textContent = tr('guessLearnPhase');
        gProg.textContent = (state.guessIndex + 1) + ' / ' + state.guessTotalLearn;
        gAction.textContent = state.guessIndex + 1 < state.guessTotalLearn ? tr('guessNext') : tr('guessStartQuiz');
        gAction.disabled = false;
      } else if (state.guessPhase === 'quiz') {
        phaseBadge.textContent = tr('guessQuizPhase');
        gProg.textContent = (state.lang === 'en' ? 'Round ' : '第 ') + (state.guessIndex + 1) + ' / ' + state.guessTotalQuiz +
          ' · ' + tr('guessScore') + ': ' + state.guessScore;
        gAction.textContent = tr('guessNext');
        gAction.disabled = !ep.answered;
      } else {
        phaseBadge.textContent = tr('guessDonePhase');
        gProg.textContent = tr('guessScore') + ': ' + state.guessScore + ' / ' + state.guessTotalQuiz +
          ' (' + Math.round((state.guessScore / state.guessTotalQuiz) * 100) + '%)';
        gAction.textContent = tr('guessRestart');
        gAction.disabled = false;
      }
      $('btn-guess-clear').textContent = tr('guessClearSession');
      $('btn-guess-exit').textContent = tr('exitGuess');

      const hist = loadGuessHistory();
      if (hist.length === 0) {
        $('guess-history-row').textContent = tr('guessHistoryTitle') + ': ' + tr('guessNoHistory');
      } else {
        const items = hist.slice(-5).reverse().map(function (h) {
          return '[' + h.ts + ' · ' + h.pairing + ' K=' + h.K + '] ' + h.score + '/' + h.total;
        }).join('  |  ');
        $('guess-history-row').textContent = tr('guessHistoryTitle') + ': ' + items;
      }
    }

    // One-sentence outcome explanation
    renderExplanation(ep, act, isGuess, hideTarget);
  }

  function renderExplanation(ep, act, isGuess, hideTarget) {
    const box = $('explain-box');
    const txt = $('explain-text');
    const raMini = $('readapt-mini-status');
    raMini.textContent = act.isReadapt
      ? (state.lang === 'en' ? 'Clone ep ' : '副本回合 ') + state.readaptPair.episodes
      : '';

    if (hideTarget) {
      box.className = 'explain-box is-guess';
      txt.textContent = state.lang === 'en'
        ? ('Round ' + (state.guessIndex + 1) + ' of ' + state.guessTotalQuiz + ': Received ' + symName(ep.received) + '. Pick one of the 8 objects on the right (or press keys 1–8).')
        : ('第 ' + (state.guessIndex + 1) + '/' + state.guessTotalQuiz + ' 题：收到「' + symName(ep.received) + '」。请从右侧 8 个物体中点击选择（或按键盘数字键 1–8）。');
      return;
    }

    const chosen = isGuess ? (state.guessPhase === 'learn' ? ep.agentChoice : ep.userChoice) : ep.choice;
    const isHit = chosen === ep.target;
    box.className = 'explain-box' + (isGuess ? ' is-guess' : (isHit ? '' : ' is-miss'));

    const pSend = (ep.senderProbs[ep.sent] * 100).toFixed(0);
    const pRecChoice = (ep.receiverProbs[chosen] * 100).toFixed(0);
    const isCross = act.senderLabel !== act.receiverLabel;

    if (isGuess && state.guessPhase === 'learn') {
      txt.textContent = state.lang === 'en'
        ? ('Example ' + (state.guessIndex + 1) + '/' + state.guessTotalLearn + ': For "' + objName(ep.target) + '", Team ' + act.senderLabel + ' sent ' + symName(ep.sent) + ' (' + pSend + '%), and Team ' + act.receiverLabel + ' picked "' + objName(ep.agentChoice) + '" (' + (ep.receiverProbs[ep.agentChoice] * 100).toFixed(0) + '%).')
        : ('热身示例 ' + (state.guessIndex + 1) + '/' + state.guessTotalLearn + '：目标为「' + objName(ep.target) + '」时，' + act.senderLabel + '队发出「' + symName(ep.sent) + '」（概率 ' + pSend + '%），' + act.receiverLabel + '队接收者选了「' + objName(ep.agentChoice) + '」（' + (ep.receiverProbs[ep.agentChoice] * 100).toFixed(0) + '%）。');
      return;
    }

    if (isGuess) {
      txt.textContent = state.lang === 'en'
        ? ((isHit ? 'Correct! ' : 'Missed. ') + 'You picked "' + objName(chosen) + '"; the true target was "' + objName(ep.target) + '" (sender sent ' + symName(ep.sent) + ' with ' + pSend + '% prob; agent receiver assigns ' + (ep.receiverProbs[ep.target] * 100).toFixed(0) + '% to the true target).')
        : ((isHit ? '猜对了！' : '猜错了。') + '你选了「' + objName(chosen) + '」，真实目标是「' + objName(ep.target) + '」（发送者以 ' + pSend + '% 概率发出' + symName(ep.sent) + '，模型接收者给真实目标的概率为 ' + (ep.receiverProbs[ep.target] * 100).toFixed(0) + '%）。');
      return;
    }

    if (state.lang === 'en') {
      txt.textContent = 'Team ' + act.senderLabel + ' sent ' + symName(ep.sent) + ' (' + pSend + '%) for "' + objName(ep.target) + '"; ' +
        (ep.corrupted ? 'channel noise flipped it to ' + symName(ep.received) + '; ' : '') +
        'Team ' + act.receiverLabel + ' picked "' + objName(chosen) + '" (' + pRecChoice + '%) — ' +
        (isHit
          ? (isCross ? 'coincidental cross-team match!' : 'shared protocol hit.')
          : (isCross && !act.isReadapt ? 'cross-team convention mismatch.' : 'decoding error.'));
    } else {
      txt.textContent = act.senderLabel + '队发送者为「' + objName(ep.target) + '」发出' + symName(ep.sent) + '（' + pSend + '%），' +
        (ep.corrupted ? '经信道噪声翻转为' + symName(ep.received) + '，' : '') +
        act.receiverLabel + '队接收者选择了「' + objName(chosen) + '」（' + pRecChoice + '%）——' +
        (isHit
          ? (isCross ? '跨队恰好碰上同一暗号！' : '搭档暗号成功命中。')
          : (isCross && !act.isReadapt ? '两队各自约定的暗号含义冲突，导致错译。' : '本次解码未命中。'));
    }
  }

  // ==================== Rendering: Screen 2 Codebook, Matrix & Curve ====================
  function renderCodebookSection() {
    const K = state.config.K;
    if (state.selectedSymbol >= K) state.selectedSymbol = 0;

    // Checkpoint slider (pinned by stable cpId + snapshot, showing live background progress when training)
    const slider = $('checkpoint-slider');
    const maxIdx = state.checkpoints.length; // maxIdx represents live latest
    slider.max = String(maxIdx);
    const pinnedIdx = findPinnedCheckpointIndex();
    slider.value = String(state.viewCheckpointPinned ? (pinnedIdx >= 0 ? pinnedIdx : 0) : maxIdx);
    const viewed = getViewedTeams();
    if (viewed.isHistorical) {
      const liveEp = state.teamA ? state.teamA.episodes : 0;
      const bgNote = state.isTraining
        ? (state.lang === 'en' ? ' (Live ' + liveEp + ')' : '（后台实时 ' + liveEp + '）')
        : '';
      $('cp-slider-val').textContent =
        (state.lang === 'en' ? 'Checkpoint ep ' : '历史检查点 ') + viewed.episodes + bgNote;
    } else {
      $('cp-slider-val').textContent = tr('liveLatest') + ' (' + viewed.episodes + ')';
    }

    const SA = SL.softmaxMatrix(viewed.teamA.sender.logits);
    const RA = SL.softmaxMatrix(viewed.teamA.receiver.logits);
    const SB = SL.softmaxMatrix(viewed.teamB.sender.logits);
    const RB = SL.softmaxMatrix(viewed.teamB.receiver.logits);
    const diagA = SL.computeProtocolDiagnostics(SA, RA, state.config.noiseP);
    const diagB = SL.computeProtocolDiagnostics(SB, RB, state.config.noiseP);

    // Clickable symbol strip
    let stripHtml = '';
    for (let m = 0; m < K; m++) {
      const sel = m === state.selectedSymbol ? ' selected' : '';
      stripHtml +=
        '<button type="button" class="sym-chip' + sel + '" data-sym="' + m + '">' +
        Render.renderSymbolSVG(m, 20) +
        '<span>M' + (m + 1) + '</span>' +
        '</button>';
    }
    const selBox = $('symbol-selector');
    selBox.innerHTML = stripHtml;
    selBox.querySelectorAll('button.sym-chip').forEach(function (btn) {
      btn.addEventListener('click', function () {
        state.selectedSymbol = Number(btn.getAttribute('data-sym'));
        renderCodebookSection();
      });
    });

    // Cross-Team Symbol Inspector
    const dA = diagA.symbolDetails[state.selectedSymbol];
    const dB = diagB.symbolDetails[state.selectedSymbol];
    function renderTeamInspector(label, d, prefix) {
      return (
        '<div class="inspector-team">' +
        '<div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:0.4rem;">' +
          '<strong>' + label + ' · ' + symName(state.selectedSymbol) + ' (M' + (state.selectedSymbol + 1) + ')</strong>' +
          '<span class="badge badge-neutral tabular">' + (state.lang === 'en' ? 'Usage ' : '使用率 ') + fmtPct(d.usage) + '</span>' +
        '</div>' +
        '<div style="display:flex;align-items:center;gap:0.6rem;margin-bottom:0.35rem;">' +
          Render.renderObjectSVG(SL.getObject(d.topSenderTarget), 30, prefix + '-s') +
          '<div style="font-size:0.83rem;">' + tr('mostEncodedTarget') + ': <strong>' + objName(d.topSenderTarget) + '</strong> <span class="muted tabular">(' + fmtPct(d.topSenderPosterior) + ')</span></div>' +
        '</div>' +
        '<div style="display:flex;align-items:center;gap:0.6rem;">' +
          Render.renderObjectSVG(SL.getObject(d.topReceiverChoice), 30, prefix + '-r') +
          '<div style="font-size:0.83rem;">' + tr('mostDecodedTarget') + ': <strong>' + objName(d.topReceiverChoice) + '</strong> <span class="muted tabular">(' + fmtPct(d.topReceiverProb) + ')</span></div>' +
        '</div>' +
        '</div>'
      );
    }
    $('symbol-inspector').innerHTML =
      renderTeamInspector(state.lang === 'en' ? 'Team A' : 'A 队', dA, 'insA') +
      renderTeamInspector(state.lang === 'en' ? 'Team B' : 'B 队', dB, 'insB');

    // Summary stats for A & B
    $('team-a-diag-summary').textContent =
      tr('activeSymbols') + ' ' + diagA.activeSymbols + '/' + K + ' · ' +
      tr('effectiveSymbols') + ' ' + diagA.effectiveSymbols.toFixed(2) + ' · ' +
      tr('mutualInfo') + ' ' + diagA.mutualInfoBits.toFixed(2) + ' ' + tr('bits');
    $('team-b-diag-summary').textContent =
      tr('activeSymbols') + ' ' + diagB.activeSymbols + '/' + K + ' · ' +
      tr('effectiveSymbols') + ' ' + diagB.effectiveSymbols.toFixed(2) + ' · ' +
      tr('mutualInfo') + ' ' + diagB.mutualInfoBits.toFixed(2) + ' ' + tr('bits');

    // Heatmaps (Sender S[t][m])
    function renderHeatmap(Smat, accentRgb) {
      let html = '<table class="codebook-table"><thead><tr><th>' + (state.lang === 'en' ? 'Target' : '目标') + '</th>';
      for (let m = 0; m < K; m++) {
        html += '<th class="' + (m === state.selectedSymbol ? 'hl-col' : '') + '">M' + (m + 1) + '</th>';
      }
      html += '</tr></thead><tbody>';
      for (let t = 0; t < 8; t++) {
        html += '<tr><td class="obj-cell">' + objShort(t) + '</td>';
        for (let m = 0; m < K; m++) {
          const v = Smat[t][m];
          const bg = 'rgba(' + accentRgb + ',' + (0.06 + 0.84 * v).toFixed(2) + ')';
          const fg = v > 0.52 ? '#FFFFFF' : '#18212B';
          const hl = m === state.selectedSymbol ? ' hl-col' : '';
          html += '<td class="' + hl + '" style="background:' + bg + ';color:' + fg + ';">' + Math.round(v * 100) + '</td>';
        }
        html += '</tr>';
      }
      html += '</tbody></table>';
      return html;
    }

    function renderUsageBars(usage, fillCol) {
      let html = '<div class="muted" style="font-size:0.78rem;font-weight:700;">' + tr('usageTitle') + '</div>';
      for (let m = 0; m < K; m++) {
        const u = usage[m];
        html +=
          '<div class="mini-bar-row">' +
          '<span>M' + (m + 1) + '</span>' +
          '<div class="mini-bar-track"><div class="mini-bar-fill" style="width:' + Math.min(100, u * 100 * (K / 2)).toFixed(1) + '%;background:' + fillCol + ';"></div></div>' +
          '<span class="tabular" style="text-align:right;">' + (u * 100).toFixed(1) + '%</span>' +
          '</div>';
      }
      return html;
    }

    $('codebook-a').innerHTML = renderHeatmap(SA, '27,107,133');
    $('codebook-b').innerHTML = renderHeatmap(SB, '214,90,49');
    $('usage-a').innerHTML = renderUsageBars(diagA.symbolUsage, '#1B6B85');
    $('usage-b').innerHTML = renderUsageBars(diagB.symbolUsage, '#D65A31');
  }

  function renderMatrixAndCurve() {
    const viewed = getViewedTeams();
    const cross = SL.computeCrossTeamMatrix(viewed.teamA, viewed.teamB, state.config.noiseP);
    const mc = state.sampledMatrixCache || {};

    const cells = [
      { key: 'AA', cls: 'own', title: tr('pairingAA'), a: cross.AA, g: cross.greedy.AA, s: mc.AA },
      { key: 'BB', cls: 'own', title: tr('pairingBB'), a: cross.BB, g: cross.greedy.BB, s: mc.BB },
      { key: 'AB', cls: 'cross', title: tr('pairingAB'), a: cross.AB, g: cross.greedy.AB, s: mc.AB },
      { key: 'BA', cls: 'cross', title: tr('pairingBA'), a: cross.BA, g: cross.greedy.BA, s: mc.BA }
    ];

    let html = '';
    cells.forEach(function (c) {
      const act = c.key === state.activePairing ? ' active' : '';
      html +=
        '<button type="button" class="matrix-cell ' + c.cls + act + '" data-pairing="' + c.key + '">' +
        '<div style="font-size:0.8rem;font-weight:700;">' + c.title + '</div>' +
        '<span class="matrix-val tabular">' + fmtPct(c.a) + '</span>' +
        '<div class="muted tabular" style="font-size:0.75rem;">' +
          (state.lang === 'en' ? 'Greedy ' : '贪心 ') + fmtPct(c.g) +
          ' · ' + (state.lang === 'en' ? 'Sampled ' : '抽样 ') + fmtPct(c.s) +
        '</div>' +
        '</button>';
    });
    const mGrid = $('matrix-grid');
    mGrid.innerHTML = html;
    mGrid.querySelectorAll('button.matrix-cell').forEach(function (btn) {
      btn.addEventListener('click', function () {
        setPairing(btn.getAttribute('data-pairing'));
      });
    });

    // Optional live re-adaptation milestones table (STRICT exact episode match — never backfill)
    const raBox = $('readapt-box');
    if (state.readaptHistory.length > 0) {
      raBox.hidden = false;
      const nodeSummaries = READAPT_NODES.map(function (ep) {
        const hit = state.readaptHistory.find(function (pt) { return pt.episodes === ep; });
        return '<td>' + (hit ? fmtPct(hit.analytical) : '—') + '</td>';
      }).join('');
      raBox.innerHTML =
        '<div style="font-size:0.84rem;font-weight:700;margin-bottom:0.35rem;">' + tr('readaptProgressTitle') + ' (' + state.readaptPairingLabel + ')</div>' +
        '<div class="data-table-wrap"><table class="data-table"><thead><tr><th>Ep</th>' +
        READAPT_NODES.map(function (n) { return '<th>' + n + '</th>'; }).join('') +
        '</tr></thead><tbody><tr><td>' + state.readaptPairingLabel + '</td>' + nodeSummaries + '</tr></tbody></table></div>';
    } else {
      raBox.hidden = true;
    }

    // Build curve history points from checkpoints + current live state
    const histPts = state.checkpoints.map(function (cp) {
      const m = SL.computeCrossTeamMatrix(
        { sender: { logits: cp.teamASenderLogits }, receiver: { logits: cp.teamAReceiverLogits } },
        { sender: { logits: cp.teamBSenderLogits }, receiver: { logits: cp.teamBReceiverLogits } },
        state.config.noiseP
      );
      return { episodes: cp.episodes, ownMean: m.ownMean, crossMean: m.crossMean };
    });
    const liveCross = SL.computeCrossTeamMatrix(state.teamA, state.teamB, state.config.noiseP);
    if (histPts.length === 0 || histPts[histPts.length - 1].episodes !== state.teamA.episodes) {
      histPts.push({ episodes: state.teamA.episodes, ownMean: liveCross.ownMean, crossMean: liveCross.crossMean });
    }
    const selIdx = state.viewCheckpointPinned ? Math.max(0, findPinnedCheckpointIndex()) : histPts.length - 1;
    $('learning-curve-wrap').innerHTML = Render.renderLearningCurveSVG(
      histPts,
      state.config.K,
      state.lang,
      selIdx,
      state.readaptHistory
    );
  }

  // ==================== Rendering: Shareable Real Mistranslation Local Replay ====================
  function getActiveReplayData() {
    if (root.SIGNALLAB_MISTRANSLATION_REPLAY && root.SIGNALLAB_MISTRANSLATION_REPLAY.event) {
      return root.SIGNALLAB_MISTRANSLATION_REPLAY;
    }
    const ev = SL.findMostInterestingMistranslation(state.teamA, state.teamB);
    return {
      sourceRule: 'Live highest-confidence cross-team collision',
      seedA: state.seedA,
      seedB: state.seedB,
      K: state.config.K,
      event: ev
    };
  }

  function renderReplay() {
    const rep = getActiveReplayData();
    if (!rep || !rep.event) return;
    const ev = rep.event;
    const step = state.replayStep % 3;
    $('replay-step-badge').textContent = (step + 1) + ' / 3';

    const targetObj = SL.getObject(ev.targetClass);
    const wrongObj = SL.getObject(ev.wrongChoiceClass);
    const sym = ev.symbolId;
    const sTeam = ev.senderTeam;
    const rTeam = ev.receiverTeam;

    let stageHtml = '';
    let descHtml = '';

    if (step === 0) {
      stageHtml =
        '<div style="text-align:center;">' + Render.renderObjectSVG(targetObj, 58, 'rp0-t') + '<div style="font-size:0.8rem;font-weight:700;">' + objShort(ev.targetClass) + '</div></div>' +
        '<div style="text-align:center;"><div class="symbol-badge-large" style="width:66px;height:66px;">' + Render.renderSymbolSVG(sym, 42) + '</div><div class="muted">M' + (sym + 1) + ' (' + fmtPct(ev.senderProb) + ')</div></div>' +
        '<div style="text-align:center;">' + Render.renderObjectSVG(targetObj, 58, 'rp0-r') + '<div class="badge badge-sage">' + tr('hitTag') + ' ' + fmtPct(ev.ownReceiverCorrectProb) + '</div></div>';
      descHtml = state.lang === 'en'
        ? ('<strong>Step 1 — Inside Team ' + sTeam + ' (Own Partner):</strong> When the target is "' + objName(ev.targetClass) + '", Team ' + sTeam + '\'s sender sends M' + (sym + 1) + ' (' + fmtPct(ev.senderProb) + '), and Team ' + sTeam + '\'s own receiver decodes it accurately (' + fmtPct(ev.ownReceiverCorrectProb) + ').')
        : ('<strong>第 1 步 · ' + sTeam + '队内部（原搭档）：</strong>目标为「' + objName(ev.targetClass) + '」时，' + sTeam + '队发送者以 ' + fmtPct(ev.senderProb) + ' 概率发出 M' + (sym + 1) + '，' + sTeam + '队原接收者以 ' + fmtPct(ev.ownReceiverCorrectProb) + ' 概率准确命中。');
    } else if (step === 1) {
      stageHtml =
        '<div style="text-align:center;">' + Render.renderObjectSVG(wrongObj, 58, 'rp1-t') + '<div style="font-size:0.8rem;font-weight:700;">' + objShort(ev.wrongChoiceClass) + '</div></div>' +
        '<div style="text-align:center;"><div class="symbol-badge-large" style="width:66px;height:66px;">' + Render.renderSymbolSVG(sym, 42) + '</div><div class="muted">M' + (sym + 1) + ' (' + fmtPct(ev.otherSenderProbForWrongClass) + ')</div></div>' +
        '<div style="text-align:center;">' + Render.renderObjectSVG(wrongObj, 58, 'rp1-r') + '<div class="badge badge-teal">' + (state.lang === 'en' ? 'Team ' + rTeam + ' Meaning' : rTeam + '队暗号') + ' ' + fmtPct(ev.otherReceiverWrongProb) + '</div></div>';
      descHtml = state.lang === 'en'
        ? ('<strong>Step 2 — Meanwhile Inside Team ' + rTeam + ':</strong> Independently trained Team ' + rTeam + ' assigned that exact same symbol M' + (sym + 1) + ' to a completely different object: "' + objName(ev.wrongChoiceClass) + '" (' + fmtPct(ev.otherReceiverWrongProb) + ' receiver confidence).')
        : ('<strong>第 2 步 · 同期独立训练的 ' + rTeam + '队：</strong>' + rTeam + '队把完全相同的符号 M' + (sym + 1) + ' 约定成了另一个物体「' + objName(ev.wrongChoiceClass) + '」（接收者置信度 ' + fmtPct(ev.otherReceiverWrongProb) + '）。');
    } else {
      stageHtml =
        '<div style="text-align:center;">' + Render.renderObjectSVG(targetObj, 58, 'rp2-t') + '<div style="font-size:0.8rem;font-weight:700;">' + objShort(ev.targetClass) + '</div></div>' +
        '<div style="text-align:center;"><div class="symbol-badge-large" style="width:66px;height:66px;border-color:#D65A31;color:#D65A31;">' + Render.renderSymbolSVG(sym, 42) + '</div><div class="muted">M' + (sym + 1) + '</div></div>' +
        '<div style="text-align:center;">' + Render.renderObjectSVG(wrongObj, 58, 'rp2-r') + '<div class="badge badge-terra">' + tr('missTag') + ' ' + fmtPct(ev.otherReceiverWrongProb) + '</div></div>';
      descHtml = state.lang === 'en'
        ? ('<strong>Step 3 — Cross-Team Collision (' + ev.pair + '):</strong> After swapping partners, Team ' + sTeam + ' sends M' + (sym + 1) + ' for "' + objName(ev.targetClass) + '", and Team ' + rTeam + ' confidently picks "' + objName(ev.wrongChoiceClass) + '" (' + fmtPct(ev.otherReceiverWrongProb) + ', assigning only ' + fmtPct(ev.otherReceiverTrueTargetProb) + ' to the true target).')
        : ('<strong>第 3 步 · 跨队交换后的高置信错译（' + ev.pair + '）：</strong>' + sTeam + '队仍用 M' + (sym + 1) + ' 表示「' + objName(ev.targetClass) + '」，而 ' + rTeam + '队以 ' + fmtPct(ev.otherReceiverWrongProb) + ' 的高置信度误选「' + objName(ev.wrongChoiceClass) + '」（给真实目标的概率仅 ' + fmtPct(ev.otherReceiverTrueTargetProb) + '）。');
    }

    $('replay-content').innerHTML =
      '<div class="replay-stage">' + stageHtml + '</div>' +
      '<div>' +
        '<p style="margin:0 0 0.5rem;font-size:0.9rem;">' + descHtml + '</p>' +
        '<div class="muted" style="font-size:0.78rem;">' + (rep.sourceRule || '') + ' · Seed ' + rep.seedA + '/' + rep.seedB + '</div>' +
      '</div>';
  }

  // ==================== Rendering: Aggregated Batch Results & Browser Mini-Batch ====================
  function renderBatchPanel() {
    const body = $('batch-panel-body');
    const exp = root.SIGNALLAB_EXPERIMENTS || {};
    const tab = state.activeBatchTab;

    document.querySelectorAll('#batch-tabs .tab-btn').forEach(function (b) {
      const isAct = b.getAttribute('data-tab') === tab;
      b.classList.toggle('active', isAct);
      b.setAttribute('aria-selected', isAct ? 'true' : 'false');
    });

    if (tab === 'swap') {
      const m = exp.main;
      if (!m || !m.byK) {
        body.innerHTML = '<p class="muted">Batch summary not loaded yet. Run report.py to populate data/experiment_data.js.</p>';
        return;
      }
      let rows = '';
      ['2', '4', '8'].forEach(function (k) {
        const d = m.byK[k];
        if (!d) return;
        rows +=
          '<tr>' +
          '<td>K = ' + k + ' (n=' + d.ownMean.n + ')</td>' +
          '<td>' + fmtPct(d.theoreticalBound, 0) + '</td>' +
          '<td>' + fmtPct(d.ownMean.mean) + ' ± ' + fmtPct(d.ownMean.halfCi95) + '</td>' +
          '<td>' + fmtPct(d.crossMean.mean) + ' ± ' + fmtPct(d.crossMean.halfCi95) + '</td>' +
          '<td>' + fmtPct(d.swapDrop.mean) + '</td>' +
          '<td>' + fmtPct(d.worstTeamAnalytical) + '</td>' +
          '<td>' + fmtPct(d.bestCrossCoincidental) + '</td>' +
          '</tr>';
      });
      body.innerHTML =
        '<div class="chart-img-frame"><img src="reports/charts/swap_gap_by_k.svg" alt="Own Partner and Cross-Team Accuracy by Channel Capacity" /></div>' +
        '<div class="data-table-wrap"><table class="data-table"><thead><tr>' +
        '<th>' + (state.lang === 'en' ? 'Capacity & Unit' : '容量与独立种子数') + '</th>' +
        '<th>' + (state.lang === 'en' ? 'Bound' : '理论上限') + '</th>' +
        '<th>' + (state.lang === 'en' ? 'Own Partner 95% CI' : '原搭档均值 95% CI') + '</th>' +
        '<th>' + (state.lang === 'en' ? 'Cross-Team 95% CI' : '跨队均值 95% CI') + '</th>' +
        '<th>' + (state.lang === 'en' ? 'Swap Drop' : '交换降幅') + '</th>' +
        '<th>' + (state.lang === 'en' ? 'Worst Team' : '最差单队') + '</th>' +
        '<th>' + (state.lang === 'en' ? 'Max Lucky Cross' : '最高偶然互通') + '</th>' +
        '</tr></thead><tbody>' + rows + '</tbody></table></div>';
      return;
    }

    if (tab === 'readapt') {
      const ra = exp.main && exp.main.byK && exp.main.byK['8'] ? exp.main.byK['8'].readapt : null;
      if (!ra) {
        body.innerHTML = '<p class="muted">Re-adaptation summary not available yet.</p>';
        return;
      }
      let rows = '';
      ra.checkpoints.forEach(function (ep, i) {
        const sw = ra.swappedMean[i];
        const sc = ra.scratch[i];
        rows +=
          '<tr>' +
          '<td>' + ep + '</td>' +
          '<td>' + fmtPct(sw.mean) + ' ± ' + fmtPct(sw.halfCi95) + '</td>' +
          '<td>' + fmtPct(sc.mean) + ' ± ' + fmtPct(sc.halfCi95) + '</td>' +
          '<td>' + ((sw.mean - sc.mean) * 100 >= 0 ? '+' : '') + ((sw.mean - sc.mean) * 100).toFixed(1) + ' pp</td>' +
          '</tr>';
      });
      body.innerHTML =
        '<div class="chart-img-frame"><img src="reports/charts/readapt_speed.svg" alt="Swapped Partner Re-Adaptation and From-Scratch Learning at K = 8" /></div>' +
        '<div class="data-table-wrap"><table class="data-table"><thead><tr>' +
        '<th>' + (state.lang === 'en' ? 'Checkpoint Episodes' : '统一检查点回合') + '</th>' +
        '<th>' + (state.lang === 'en' ? 'Swapped Pair Re-Adapt 95% CI' : '跨队副本重新磨合 95% CI') + '</th>' +
        '<th>' + (state.lang === 'en' ? 'From-Scratch Control 95% CI' : '从零训练对照 95% CI') + '</th>' +
        '<th>' + (state.lang === 'en' ? 'Difference' : '差值') + '</th>' +
        '</tr></thead><tbody>' + rows + '</tbody></table></div>';
      return;
    }

    if (tab === 'forgetting') {
      const fg = exp.forgetting;
      if (!fg || !fg.byCheckpoint) {
        body.innerHTML = '<p class="muted">Paired forgetting validation results not loaded yet. Run report.py --forgetting runs/009.</p>';
        return;
      }
      let rows = '';
      fg.checkpoints.forEach(function (ep, i) {
        const st = fg.byCheckpoint.standard[i];
        const dc = fg.byCheckpoint.decay[i];
        const sc = fg.byCheckpoint.scratch[i];
        const df = fg.byCheckpoint.diff[i];
        rows +=
          '<tr>' +
          '<td>' + ep + '</td>' +
          '<td>' + fmtPct(dc.mean) + ' ± ' + fmtPct(dc.halfCi95) + '</td>' +
          '<td>' + fmtPct(st.mean) + ' ± ' + fmtPct(st.halfCi95) + '</td>' +
          '<td>' + ((df.mean * 100 >= 0 ? '+' : '') + (df.mean * 100).toFixed(1) + ' ± ' + (df.halfCi95 * 100).toFixed(1) + ' pp') + '</td>' +
          '<td>' + fmtPct(sc.mean) + ' ± ' + fmtPct(sc.halfCi95) + '</td>' +
          '</tr>';
      });
      body.innerHTML =
        '<div class="chart-img-frame"><img src="reports/charts/forgetting_paired.svg" alt="Paired Cross-Team Re-Adaptation With Early Logit Decay at K = 8" /></div>' +
        '<p class="muted" style="margin:0.55rem 0;">' +
        (state.lang === 'en'
          ? ('Fresh non-overlapping n=' + fg.nPairs + ' pairs (K=8, AB & BA averaged per pair, shared initial RNG per direction). Decay factor ' + fg.decayFactor + ' for first ' + fg.decayUntilEpisodes + ' ep. At 5,000 ep: ' + fg.positiveCount5000 + '/' + fg.nPairs + ' pairs positive.')
          : ('全新无重叠 n=' + fg.nPairs + ' 对独立种子（K=8，每对取 AB 与 BA 均值，同方向标准与衰减共享同一初始随机流）。前 ' + fg.decayUntilEpisodes + ' 回合每批 logits 乘 ' + fg.decayFactor + '。5,000 回合处正向差值 ' + fg.positiveCount5000 + '/' + fg.nPairs + ' 对。')) +
        '</p>' +
        '<div class="data-table-wrap"><table class="data-table"><thead><tr>' +
        '<th>' + (state.lang === 'en' ? 'Episodes' : '检查点回合') + '</th>' +
        '<th>' + (state.lang === 'en' ? 'Early Decay 0.96 95% CI' : '早期衰减 0.96 95% CI') + '</th>' +
        '<th>' + (state.lang === 'en' ? 'Standard Re-Adapt 95% CI' : '标准磨合 95% CI') + '</th>' +
        '<th>' + (state.lang === 'en' ? 'Paired Diff (Decay − Std)' : '配对差值 95% CI') + '</th>' +
        '<th>' + (state.lang === 'en' ? 'From-Scratch Ref 95% CI' : '从零参考 95% CI') + '</th>' +
        '</tr></thead><tbody>' + rows + '</tbody></table></div>';
      return;
    }

    if (tab === 'factorial') {
      const ff = exp.forgettingFactorial;
      if (!ff || !ff.byCheckpoint) {
        body.innerHTML = '<p class="muted">2×2 factorial forgetting study not loaded yet. Run report.py --forgetting-factorial runs/010.</p>';
        return;
      }
      const fmtPp = function (stat) {
        return (stat.mean * 100 >= 0 ? '+' : '') + (stat.mean * 100).toFixed(2) + ' ± ' + (stat.halfCi95 * 100).toFixed(2) + ' pp';
      };
      let rows = '';
      ff.checkpoints.forEach(function (ep, i) {
        const swD = ff.byCheckpoint.swapped_decay[i];
        const swS = ff.byCheckpoint.swapped_standard[i];
        const scD = ff.byCheckpoint.scratch_decay[i];
        const scS = ff.byCheckpoint.scratch_standard[i];
        const swE = ff.byCheckpoint.swappedEffect[i];
        const scE = ff.byCheckpoint.scratchEffect[i];
        const inter = ff.byCheckpoint.interaction[i];
        rows +=
          '<tr>' +
          '<td>' + ep + '</td>' +
          '<td>' + fmtPct(swD.mean) + ' ± ' + fmtPct(swD.halfCi95) + '</td>' +
          '<td>' + fmtPct(swS.mean) + ' ± ' + fmtPct(swS.halfCi95) + '</td>' +
          '<td>' + fmtPct(scD.mean) + ' ± ' + fmtPct(scD.halfCi95) + '</td>' +
          '<td>' + fmtPct(scS.mean) + ' ± ' + fmtPct(scS.halfCi95) + '</td>' +
          '<td>' + fmtPp(swE) + '</td>' +
          '<td>' + fmtPp(scE) + '</td>' +
          '<td><strong>' + fmtPp(inter) + '</strong></td>' +
          '</tr>';
      });
      let mechHtml = '';
      if (ff.mechanismByCondition && ff.mechanismByCondition.swapped_standard) {
        const showEps = [50, 200, 2000, 5000];
        const condMeta = [
          ['swapped_standard', state.lang === 'en' ? 'Swapped Std' : '旧策略·标准'],
          ['swapped_decay', state.lang === 'en' ? 'Swapped Decay' : '旧策略·衰减'],
          ['scratch_standard', state.lang === 'en' ? 'Scratch Std' : '从零·标准'],
          ['scratch_decay', state.lang === 'en' ? 'Scratch Decay' : '从零·衰减']
        ];
        let mRows = '';
        showEps.forEach(function (ep) {
          const ci = ff.checkpoints.indexOf(ep);
          if (ci < 0) return;
          condMeta.forEach(function (cm) {
            const m = ff.mechanismByCondition[cm[0]];
            mRows +=
              '<tr>' +
              '<td>' + ep + '</td>' +
              '<td>' + cm[1] + '</td>' +
              '<td>' + m.logitL2Norm[ci].mean.toFixed(2) + '</td>' +
              '<td>' + m.senderEntropyNats[ci].mean.toFixed(3) + '</td>' +
              '<td>' + m.rewardGradNorm[ci].mean.toFixed(3) + '</td>' +
              '<td>' + m.entropyGradNorm[ci].mean.toFixed(3) + '</td>' +
              '<td>' + m.decayDeltaNorm[ci].mean.toFixed(3) + '</td>' +
              '<td>' + m.policyStepNorm[ci].mean.toFixed(3) + '</td>' +
              '</tr>';
          });
        });
        mechHtml =
          '<h4 style="margin:0.85rem 0 0.35rem;font-size:0.9rem;">' +
          (state.lang === 'en'
            ? 'Direct Measured State (Instantaneous at Ep) & Previous-Interval Batch Means (n=' + ff.nPairs + ' Pairs; ||lr·g||₂ Excludes Pre-Batch Decay)'
            : '直接测量的节点瞬时状态与前一区间批均值（n=' + ff.nPairs + ' 对；||lr·g||₂ 为梯度步长且不含批前衰减）') +
          '</h4>' +
          '<p class="muted" style="margin:0 0 0.45rem;font-size:0.82rem;">' +
          (state.lang === 'en'
            ? 'Note: ||logits||₂ and H(S) are instantaneous values at the checkpoint; ||g_rew||₂, ||g_ent||₂, ||Δ_dec||₂, and ||lr·g||₂ (reward+entropy step excluding decay) are means across all batches in the preceding interval. Early ||g_rew||₂ is largely sampling noise (see 7-Arm Mechanisms tab for exact expected signal vs conditional noise RMS).'
            : '口径说明：||logits||₂ 与 H(S) 为检查点瞬时值；||g_rew||₂、||g_ent||₂、||Δ_dec||₂ 与 ||lr·g||₂（仅含奖励与熵梯度步长，不含批前衰减）均为前一区间各批的均值。早期 ||g_rew||₂ 主要受单批抽样噪声支配（精确期望信号与噪声 RMS 拆分见「7 组机制对照」标签页）。') +
          '</p>' +
          '<div class="data-table-wrap"><table class="data-table"><thead><tr>' +
          '<th>Ep</th>' +
          '<th>' + (state.lang === 'en' ? 'Condition' : '实验组') + '</th>' +
          '<th>' + (state.lang === 'en' ? '||logits||₂ (inst.)' : '||logits||₂ (瞬时)') + '</th>' +
          '<th>' + (state.lang === 'en' ? 'H(S) nats (inst.)' : 'H(S) nats (瞬时)') + '</th>' +
          '<th>' + (state.lang === 'en' ? '||g_rew||₂ (int. mean)' : '||g_rew||₂ (区间均值)') + '</th>' +
          '<th>' + (state.lang === 'en' ? '||g_ent||₂ (int. mean)' : '||g_ent||₂ (区间均值)') + '</th>' +
          '<th>' + (state.lang === 'en' ? '||Δ_dec||₂ (int. mean)' : '||Δ_dec||₂ (区间均值)') + '</th>' +
          '<th>' + (state.lang === 'en' ? '||lr·g||₂ excl. dec.' : '||lr·g||₂ (不含衰减)') + '</th>' +
          '</tr></thead><tbody>' + mRows + '</tbody></table></div>';
      }
      let tail010Html = '';
      if (exp.gradientDiagnostics && exp.gradientDiagnostics.run010 && exp.gradientDiagnostics.run010.nonStandardTails7of8) {
        const tails = exp.gradientDiagnostics.run010.nonStandardTails7of8;
        const tRows = tails.map(function (tc) {
          return '<tr>' +
            '<td>pair ' + tc.pairIndex + ' (' + tc.seedA + '/' + tc.seedB + ')</td>' +
            '<td>' + tc.direction + '</td>' +
            '<td>' + tc.condition + '</td>' +
            '<td>' + fmtPct(tc.analyticalAccuracy) + '</td>' +
            '<td>' + fmtPct(tc.greedyAccuracy, 1) + '</td>' +
            '<td>' + tc.activeSymbols + '/8 (&gt;2% usage)</td>' +
            '<td>' + (tc.minSymbolUsage * 100).toFixed(2) + '%</td>' +
            '</tr>';
        }).join('');
        tail010Html =
          '<h4 style="margin:0.85rem 0 0.35rem;font-size:0.9rem;">' +
          (state.lang === 'en' ? 'Read-Only Replay Audit of All 3 Non-Standard 7/8 Tail Cases in runs/010 (15,000 Ep)' : 'runs/010 全部 3 例非标准 7/8 尾例的独立只读重放核查（15,000 回合）') +
          '</h4>' +
          '<div class="data-table-wrap"><table class="data-table"><thead><tr>' +
          '<th>Pair</th><th>Dir</th><th>Condition</th><th>Analytical</th><th>Greedy</th><th>Active Symbols</th><th>Min Usage</th>' +
          '</tr></thead><tbody>' + tRows + '</tbody></table></div>';
      }
      body.innerHTML =
        '<div class="chart-img-frame"><img src="reports/charts/forgetting_factorial.svg" alt="Paired 2x2 Factorial Study of Early Logit Decay at K = 8" /></div>' +
        '<p class="muted" style="margin:0.55rem 0;">' +
        (state.lang === 'en'
          ? ('Fresh non-overlapping n=' + ff.nPairs + ' independent seed pairs (K=8, AB & BA averaged per pair; all 4 conditions per direction share identical training RNG). Primary 5,000-ep interaction: ' + fmtPp(ff.primaryInteraction5000) + ' (' + ff.positiveInteractionCount5000 + '/' + ff.nPairs + ' pairs positive); secondary 15,000-ep interaction: ' + fmtPp(ff.secondaryInteraction15000) + ' (' + ff.positiveInteractionCount15000 + '/' + ff.nPairs + ' pairs positive).')
          : ('全新无重叠 n=' + ff.nPairs + ' 对独立种子（K=8，先逐方向计算再对内平均；同方向四组共用同一训练随机流）。主指标 5,000 回合交互差：' + fmtPp(ff.primaryInteraction5000) + '（' + ff.positiveInteractionCount5000 + '/' + ff.nPairs + ' 对正向）；次指标 15,000 回合交互差：' + fmtPp(ff.secondaryInteraction15000) + '（' + ff.positiveInteractionCount15000 + '/' + ff.nPairs + ' 对正向）。')) +
        '</p>' +
        '<div class="data-table-wrap"><table class="data-table"><thead><tr>' +
        '<th>' + (state.lang === 'en' ? 'Ep' : '回合') + '</th>' +
        '<th>' + (state.lang === 'en' ? 'Swapped Decay' : '旧策略·衰减') + '</th>' +
        '<th>' + (state.lang === 'en' ? 'Swapped Std' : '旧策略·标准') + '</th>' +
        '<th>' + (state.lang === 'en' ? 'Scratch Decay' : '从零·衰减') + '</th>' +
        '<th>' + (state.lang === 'en' ? 'Scratch Std' : '从零·标准') + '</th>' +
        '<th>' + (state.lang === 'en' ? 'Swapped Effect' : '旧策略衰减效应') + '</th>' +
        '<th>' + (state.lang === 'en' ? 'Scratch Effect' : '从零衰减效应') + '</th>' +
        '<th>' + (state.lang === 'en' ? '2×2 Interaction' : '2×2 交互差') + '</th>' +
        '</tr></thead><tbody>' + rows + '</tbody></table></div>' +
        mechHtml +
        tail010Html;
      return;
    }

    if (tab === 'mechanisms') {
      const fmMain = exp.forgettingMechanisms;
      if (!fmMain || !fmMain.byArm) {
        body.innerHTML = '<p class="muted">7-arm mechanisms study not loaded yet. Run report.py --forgetting-mechanisms runs/011.</p>';
        return;
      }
      const isEn = state.lang === 'en';
      const dsOptions = [
        { key: 'main011', label: isEn ? 'Discovery 7-Arm (runs/011, K=8 p=0)' : '发现集 7 组主实验 (runs/011, K=8 p=0)', data: fmMain }
      ];
      if (exp.forgettingExtensions) {
        if (exp.forgettingExtensions.replication) {
          dsOptions.push({ key: 'replication', label: isEn ? 'Replication (runs/013, K=8 p=0)' : '独立重复集 (runs/013, K=8 p=0)', data: exp.forgettingExtensions.replication });
        }
        if (exp.forgettingExtensions.g2Anneal) {
          dsOptions.push({ key: 'g2Anneal', label: isEn ? 'Delayed Clock (runs/012, G2/G)' : '延迟退火对照 (runs/012, G2/G)', data: exp.forgettingExtensions.g2Anneal });
        }
        if (exp.forgettingExtensions.k4Boundary) {
          dsOptions.push({ key: 'k4Boundary', label: isEn ? 'Low Capacity (runs/014, K=4 p=0)' : '低容量边界 (runs/014, K=4 p=0)', data: exp.forgettingExtensions.k4Boundary });
        }
        if (exp.forgettingExtensions.noiseP02) {
          dsOptions.push({ key: 'noiseP02', label: isEn ? 'Noisy Channel (runs/015, K=8 p=0.2)' : '带噪信道 (runs/015, K=8 p=0.2)', data: exp.forgettingExtensions.noiseP02 });
        }
      }
      if (!state.mechSelectedDataset || !dsOptions.some(function (o) { return o.key === state.mechSelectedDataset; })) {
        state.mechSelectedDataset = 'main011';
      }
      const activeDsObj = dsOptions.find(function (o) { return o.key === state.mechSelectedDataset; }) || dsOptions[0];
      const fm = activeDsObj.data;

      if (state.mechSelectedEp === undefined || fm.checkpoints.indexOf(state.mechSelectedEp) < 0) {
        state.mechSelectedEp = fm.checkpoints.indexOf(5000) >= 0 ? 5000 : fm.checkpoints[fm.checkpoints.length - 1];
      }
      const selIdx = fm.checkpoints.indexOf(state.mechSelectedEp);
      const fmtPp = function (stat) {
        return (stat.mean * 100 >= 0 ? '+' : '') + (stat.mean * 100).toFixed(2) + ' ± ' + (stat.halfCi95 * 100).toFixed(2) + ' pp';
      };
      const fmtCiRange = function (stat) {
        return '[' + (stat.ci95Low * 100 >= 0 ? '+' : '') + (stat.ci95Low * 100).toFixed(2) + ', ' + (stat.ci95High * 100 >= 0 ? '+' : '') + (stat.ci95High * 100).toFixed(2) + '] pp';
      };

      const eb5 = fm.primaryDiffEB5000;
      const withinPractical = !!(eb5 && eb5.ci95Low >= -0.02 && eb5.ci95High <= 0.02);
      const verdictTxt = fm.primaryPracticalVerdict === 'CLEAR_IMPROVEMENT'
        ? (isEn ? 'CLEAR PRACTICAL IMPROVEMENT (95% CI > +2.0 pp)' : '明确实际改善（95% 区间整体超过 +2.0 pp）')
        : (fm.primaryPracticalVerdict === 'CLEAR_REGRESSION'
          ? (isEn ? 'CLEAR REGRESSION (95% CI < -2.0 pp)' : '明确退步（95% 区间整体低于 −2.0 pp）')
          : (withinPractical
            ? (isEn ? 'WITHIN ±2.0 pp PRACTICAL BOUND (entire 95% CI inside [−2.0, +2.0] pp)' : '未超 ±2.0 pp 实际界限（95% 区间整体落于 [−2.0, +2.0] pp 内）')
            : (isEn ? 'UNCERTAIN (95% CI crosses ±2.0 pp boundary)' : '不确定（95% 区间跨过 ±2.0 pp 界限）')));

      const armLabels = {
        A: isEn ? 'A · Swapped Standard' : 'A · 旧策略标准更新',
        B: isEn ? 'B · Swapped Continuous Decay (0.96×80)' : 'B · 旧策略持续衰减 (0.96×80)',
        C: isEn ? 'C · From-Scratch Standard' : 'C · 从零标准更新',
        D: isEn ? 'D · From-Scratch Continuous Decay' : 'D · 从零持续衰减',
        E: isEn ? 'E · Swapped One-Shot Shrink (0.96^80)' : 'E · 旧策略一次收缩 (0.96^80)',
        F: isEn ? 'F · From-Scratch One-Shot Shrink' : 'F · 从零一次收缩 (0.96^80)',
        G: isEn ? 'G · From-Scratch Delayed 2000 Ep' : 'G · 从零显式延迟 2000 回合',
        G2: isEn ? 'G2 · Delayed 2000 Ep (Display Anneal)' : 'G2 · 延迟 2000 回合（按展示回合退火）'
      };

      const dsButtons = dsOptions.map(function (o) {
        const act = o.key === state.mechSelectedDataset ? ' btn-primary' : '';
        return '<button type="button" class="btn btn-sm mech-ds-btn' + act + '" data-ds="' + o.key + '">' + o.label + '</button>';
      }).join(' ');

      const epButtons = fm.checkpoints.map(function (ep) {
        const act = ep === state.mechSelectedEp ? ' btn-primary' : '';
        return '<button type="button" class="btn btn-sm mech-ep-btn' + act + '" data-ep="' + ep + '">' + ep + '</button>';
      }).join(' ');

      const armRows = fm.arms.map(function (a) {
        const st = fm.byArm[a][selIdx];
        const ret = fm.returnToOriginal && fm.returnToOriginal[a] ? fm.returnToOriginal[a] : null;
        const nc = fm.nonConvergence15k && fm.nonConvergence15k[a] ? fm.nonConvergence15k[a] : null;
        const lossVal = ret ? ret.lossFromStart[selIdx].mean : null;
        const lossTxt = lossVal === null ? '—' : ((lossVal >= 0 ? '-' : '+') + fmtPct(Math.abs(lossVal)));
        return '<tr>' +
          '<td><strong>' + (armLabels[a] || a) + '</strong></td>' +
          '<td class="tabular">' + fmtPct(st.mean) + ' ± ' + fmtPct(st.halfCi95) + '</td>' +
          '<td class="tabular">[' + fmtPct(st.ci95Low) + ', ' + fmtPct(st.ci95High) + ']</td>' +
          '<td class="tabular">' + (ret ? fmtPct(ret.meanRetention[selIdx].mean) + ' (±' + fmtPct(ret.meanRetention[selIdx].halfCi95) + ')' : (isEn ? 'N/A (scratch)' : '不适用（从零）')) + '</td>' +
          '<td class="tabular">' + lossTxt + '</td>' +
          '<td class="tabular">' + (nc ? (nc.belowThresholdCount + '/' + nc.totalDirections) : '—') + '</td>' +
          '</tr>';
      }).join('');

      const keyContrasts = [
        ['E_minus_B', isEn ? 'E − B (One-Shot vs Continuous, Swapped) [PRIMARY @5k]' : 'E − B（旧策略一次收缩 − 持续衰减）[5k 主指标]'],
        ['B_minus_A', isEn ? 'B − A (Continuous Decay Benefit on Swapped)' : 'B − A（旧策略持续衰减收益）'],
        ['D_minus_C', isEn ? 'D − C (Continuous Decay Tax on Scratch)' : 'D − C（从零持续衰减代价）'],
        ['interaction_BD_AC', isEn ? '(B−A) − (D−C) (Continuous Decay Interaction)' : '(B−A) − (D−C)（持续衰减 2×2 交互）'],
        ['E_minus_A', isEn ? 'E − A (One-Shot Shrink Benefit on Swapped)' : 'E − A（旧策略一次收缩收益）'],
        ['F_minus_C', isEn ? 'F − C (One-Shot Shrink on Scratch Control)' : 'F − C（从零一次收缩对照）'],
        ['B_minus_C', isEn ? 'B − C (Swapped Continuous vs Scratch Std)' : 'B − C（旧策略持续衰减 − 从零标准）'],
        ['E_minus_C', isEn ? 'E − C (Swapped One-Shot vs Scratch Std)' : 'E − C（旧策略一次收缩 − 从零标准）'],
        ['D_minus_G', isEn ? 'D − G (Scratch Decay vs Explicit 2k Delay)' : 'D − G（从零衰减 − 显式延迟 2k）'],
        ['B_minus_D', isEn ? 'B − D (Old-Policy Reuse Under Equal Decay)' : 'B − D（同等衰减下旧策略优势）'],
        ['G2_minus_G', isEn ? 'G2 − G (Display-Clock vs Effective-Clock Anneal)' : 'G2 − G（展示回合退火 − 有效学习退火）']
      ];
      const contrastRows = keyContrasts.map(function (item) {
        const ser = fm.contrasts[item[0]];
        if (!ser) return '';
        const st = ser[selIdx];
        return '<tr>' +
          '<td>' + item[1] + '</td>' +
          '<td class="tabular"><strong>' + fmtPp(st) + '</strong></td>' +
          '<td class="tabular">' + fmtCiRange(st) + '</td>' +
          '<td class="tabular">+' + st.posCount + ' / -' + st.negCount + ' / =' + st.eqCount + '</td>' +
          '</tr>';
      }).join('');

      // Return-to-original-partner breakdown (100% dynamically derived from data — zero hardcoded 99.27% / 16.4%!)
      let retHtml = '';
      if (fm.returnToOriginal && fm.returnToOriginal.A && fm.returnToOriginal.B && fm.returnToOriginal.E) {
        const retRows = ['A', 'B', 'E'].map(function (a) {
          const r = fm.returnToOriginal[a];
          const lv = r.lossFromStart[selIdx].mean;
          return '<tr>' +
            '<td><strong>' + (armLabels[a] || a) + '</strong></td>' +
            '<td class="tabular">' + fmtPct(r.senderBack[selIdx].mean) + '</td>' +
            '<td class="tabular">' + fmtPct(r.receiverBack[selIdx].mean) + '</td>' +
            '<td class="tabular"><strong>' + fmtPct(r.meanRetention[selIdx].mean) + ' ± ' + fmtPct(r.meanRetention[selIdx].halfCi95) + '</strong></td>' +
            '<td class="tabular">' + (lv >= 0 ? '-' : '+') + fmtPct(Math.abs(lv)) + '</td>' +
            '</tr>';
        }).join('');
        const ebRet = fm.returnToOriginalContrasts && fm.returnToOriginalContrasts.E_minus_B ? fm.returnToOriginalContrasts.E_minus_B[selIdx] : null;
        const psE = fm.postShrinkBeforeLearning && fm.postShrinkBeforeLearning.E ? fm.postShrinkBeforeLearning.E : null;
        const startE0 = fm.returnToOriginal.E.meanRetention && fm.returnToOriginal.E.meanRetention[0]
          ? fmtPct(fm.returnToOriginal.E.meanRetention[0].mean, 2)
          : '—';
        const postShrinkE = psE && psE.returnToOriginalMean
          ? fmtPct(psE.returnToOriginalMean.mean, 2)
          : (isEn ? 'N/A' : '未测');
        retHtml =
          '<h4 style="margin:0.9rem 0 0.35rem;font-size:0.92rem;">' +
          (isEn ? 'Return-to-Original-Partner Retention (Read-Only Cross-Check Against Frozen Originals at Ep ' + state.mechSelectedEp + ')' : '换回原搭档只读保留率测试（相对冻结原策略，回合 ' + state.mechSelectedEp + '）') +
          '</h4>' +
          '<p class="muted" style="margin:0 0 0.4rem;font-size:0.82rem;">' +
          (isEn
            ? ('Right after one-shot shrink (×' + (fm.oneShotMultiplier !== null && fm.oneShotMultiplier !== undefined ? fm.oneShotMultiplier.toFixed(6) : '—') + ') before step 1, Arm E soft original-partner accuracy drops from ' + startE0 + ' to ' + postShrinkE + ' (confidence attenuation; positive scaling preserves all argmax rankings until gradient updates begin). At ep ' + state.mechSelectedEp + ', E − B original-partner retention is ' + (ebRet ? fmtPp(ebRet) + ' (' + ebRet.posCount + '+/' + ebRet.negCount + '-)' : '—') + '.')
            : ('一次收缩（×' + (fm.oneShotMultiplier !== null && fm.oneShotMultiplier !== undefined ? fm.oneShotMultiplier.toFixed(6) : '—') + '）后、首次学习前，E 组按概率执行的原搭档正确率即从 ' + startE0 + ' 降至 ' + postShrinkE + '（正数缩放先降低置信度、不改首选排名，后续梯度更新才改码）。在回合 ' + state.mechSelectedEp + '，E − B 原搭档保留率差为 ' + (ebRet ? fmtPp(ebRet) + '（+' + ebRet.posCount + '/−' + ebRet.negCount + '）' : '—') + '。')) +
          '</p>' +
          '<div class="data-table-wrap"><table class="data-table"><thead><tr>' +
          '<th>Arm</th>' +
          '<th>' + (isEn ? 'Updated Sender → Frozen Orig Receiver' : '更新后发送者 → 原冻结接收者') + '</th>' +
          '<th>' + (isEn ? 'Frozen Orig Sender → Updated Receiver' : '原冻结发送者 → 更新后接收者') + '</th>' +
          '<th>' + (isEn ? 'Mean Retention (95% CI)' : '原搭档均值保留率 (95% CI)') + '</th>' +
          '<th>' + (isEn ? 'Loss From Start' : '相对起点损失') + '</th>' +
          '</tr></thead><tbody>' + retRows + '</tbody></table></div>';
      }

      // Q35 Exact expected reward gradient signal vs conditional noise RMS & split-branch deltaJ
      // Q39 N5 closure: NEVER silently fall back to ep=1000 when ep=15000 has no pre-update probe!
      let gradHtml = '';
      const activeGrad = state.mechSelectedDataset === 'main011'
        ? (exp.gradientDiagnostics && exp.gradientDiagnostics.run011)
        : (state.mechSelectedDataset === 'noiseP02' ? (exp.gradientDiagnostics && exp.gradientDiagnostics.run015) : null);
      if (activeGrad && activeGrad.byArmAndEpisode) {
        const firstArmKey = Object.keys(activeGrad.byArmAndEpisode)[0];
        const hasProbeForEp = Boolean(firstArmKey && activeGrad.byArmAndEpisode[firstArmKey][String(state.mechSelectedEp)]);
        if (!hasProbeForEp && !root.__SIGNALLAB_QA_FAULT_15K_FALLBACK__) {
          gradHtml =
            '<h4 style="margin:0.9rem 0 0.35rem;font-size:0.92rem;">' +
            (isEn ? 'Q35 Pre-Update Gradient Diagnostics (Ep ' + state.mechSelectedEp + ')' : 'Q35 更新前梯度与噪声诊断（回合 ' + state.mechSelectedEp + '）') +
            '</h4>' +
            '<p class="muted" id="mech-grad-not-probed" style="margin:0 0 0.5rem;font-size:0.84rem;">' +
            (isEn
              ? ('Not probed at final checkpoint ' + state.mechSelectedEp + ' (no next-step training update occurs after the terminal episode; select 0–10,000 to inspect pre-update gradient signal, noise RMS, and split-branch ΔJ).')
              : ('终点回合 ' + state.mechSelectedEp + ' 未测更新前梯度探针（训练在此终止，不存在下一步更新；请切换至 0–10,000 回合查看精确期望梯度信号、条件批噪声 RMS 与分支 ΔJ）。')) +
            '</p>';
        } else {
          const probeEp = hasProbeForEp ? String(state.mechSelectedEp) : '1000';
          const gradArms = Object.keys(activeGrad.byArmAndEpisode);
          const gRows = gradArms.map(function (a) {
            const st = activeGrad.byArmAndEpisode[a] && activeGrad.byArmAndEpisode[a][probeEp];
            if (!st) return '';
            const extraNote = (probeEp === '0' && (a === 'E' || a === 'F'))
              ? (isEn ? ' · grad at 0+ post-shrink' : ' · 梯度取自 0+ 收缩后采样点')
              : '';
            return '<tr>' +
              '<td><strong>' + a + '</strong> <span class="muted" style="font-size:0.75rem;">(' + st.timing + extraNote + ')</span></td>' +
              '<td class="tabular">' + st.exactRewardGradNorm.toFixed(5) + '</td>' +
              '<td class="tabular">' + st.sampledRewardGradNorm.toFixed(5) + '</td>' +
              '<td class="tabular">' + st.condNoiseRms.toFixed(5) + '</td>' +
              '<td class="tabular">' + (st.snr !== null ? st.snr.toFixed(3) : 'N/A') + '</td>' +
              '<td class="tabular">' + (st.cosineSignalSampled !== null ? (st.cosineSignalSampled >= 0 ? '+' : '') + st.cosineSignalSampled.toFixed(3) : 'N/A') + '</td>' +
              '<td class="tabular">' + (st.deltaJ_shrinkOnly * 100 >= 0 ? '+' : '') + (st.deltaJ_shrinkOnly * 100).toFixed(3) + ' pp</td>' +
              '<td class="tabular">' + (st.deltaJ_rewardOnly * 100 >= 0 ? '+' : '') + (st.deltaJ_rewardOnly * 100).toFixed(3) + ' pp</td>' +
              '<td class="tabular">' + (st.deltaJ_entropyOnly * 100 >= 0 ? '+' : '') + (st.deltaJ_entropyOnly * 100).toFixed(3) + ' pp</td>' +
              '<td class="tabular"><strong>' + (st.deltaJ_fullStep * 100 >= 0 ? '+' : '') + (st.deltaJ_fullStep * 100).toFixed(3) + ' pp</strong></td>' +
              '</tr>';
          }).join('');
          gradHtml =
            '<h4 style="margin:0.9rem 0 0.35rem;font-size:0.92rem;">' +
            (isEn ? 'Q35 Read-Only Exact Reward Gradient Signal vs Conditional Batch Noise RMS & Single-Step ΔJ (Pre-Update Probe Ep ' + probeEp + ')' : 'Q35 独立只读诊断：精确期望梯度信号、条件批噪声 RMS 与单步分支 ΔJ（更新前探针回合 ' + probeEp + '）') +
            '</h4>' +
            (state.mechSelectedDataset === 'main011' ? '<div class="chart-img-frame"><img src="reports/charts/gradient_signal_noise.svg" alt="Exact Expected Reward Gradient Signal and Batch Sampling Noise RMS" /></div>' : '') +
            '<div class="data-table-wrap"><table class="data-table"><thead><tr>' +
            '<th>Arm & Timing</th><th>||E[g_rew]||</th><th>||g_samp||</th><th>Cond Noise RMS</th><th>SNR</th><th>Cosine</th><th>ΔJ Shrink</th><th>ΔJ Reward</th><th>ΔJ Entropy</th><th>ΔJ Full Step</th>' +
            '</tr></thead><tbody>' + gRows + '</tbody></table></div>';
        }
      }

      // Q39 N5 closure: dynamic per-checkpoint 20-pair details table across ALL present arms INCLUDING F!
      const tableEp = root.__SIGNALLAB_QA_FAULT_FIXED_5K_TABLE__ ? 5000 : state.mechSelectedEp;
      const shownArms = root.__SIGNALLAB_QA_FAULT_OMIT_F__
        ? fm.arms.filter(function (a) { return a !== 'F'; })
        : fm.arms.slice();
      const detailsList = (fm.pairDetailsByCheckpoint && fm.pairDetailsByCheckpoint[String(tableEp)]) || [];
      const hasEB = shownArms.indexOf('E') >= 0 && shownArms.indexOf('B') >= 0;
      const hasOrigBE = fm.returnToOriginal && fm.returnToOriginal.B && fm.returnToOriginal.E;
      const pairHeaders =
        '<th>Pair (Seeds)</th>' +
        shownArms.map(function (a) { return '<th>' + a + '@' + tableEp + '</th>'; }).join('') +
        (hasEB ? '<th>E−B@' + tableEp + '</th>' : '') +
        (hasOrigBE ? '<th>' + (isEn ? 'Orig B / E (S→R0 | S0→R)' : '原搭档 B / E (均值)') + '</th>' : '');
      const pairRows = detailsList.map(function (pd) {
        const armTds = shownArms.map(function (a) {
          return '<td class="tabular">' + fmtPct(pd.arms[a]) + '</td>';
        }).join('');
        const ebTd = hasEB
          ? '<td class="tabular"><strong>' + (pd.E_minus_B >= 0 ? '+' : '') + (pd.E_minus_B * 100).toFixed(2) + ' pp</strong></td>'
          : '';
        const origTd = hasOrigBE
          ? '<td class="tabular">' + fmtPct(pd.orig.B.mean) + ' / ' + fmtPct(pd.orig.E.mean) + '</td>'
          : '';
        return '<tr><td class="tabular">' + pd.pairIndex + ' (' + pd.seedA + '/' + pd.seedB + ')</td>' + armTds + ebTd + origTd + '</tr>';
      }).join('');

      // Separate backup extensions addendum (never merged with discovery runs/011!)
      let extHtml = '';
      if (exp.forgettingExtensions && Object.keys(exp.forgettingExtensions).length > 0) {
        const extLabels = {
          g2Anneal: isEn ? 'Addendum B1 · Delayed Annealing Clock (runs/012: G2 vs G)' : '附加实验 B1 · 延迟对照退火时钟（runs/012：G2 对 G）',
          replication: isEn ? 'Addendum B2 · Independent Replication (runs/013: Fresh Seeds 17001/18001)' : '附加实验 B2 · 独立新种子重复验证（runs/013：17001/18001）',
          k4Boundary: isEn ? 'Addendum B3a · Capacity Boundary K=4, p=0 (runs/014: 19001/20001)' : '附加实验 B3a · 低容量边界 K=4, p=0（runs/014：19001/20001）',
          noiseP02: isEn ? 'Addendum B3b · Noisy Channel K=8, p=0.2 (runs/015: 21001/22001)' : '附加实验 B3b · 带噪信道 K=8, p=0.2（runs/015：21001/22001）'
        };
        const extCards = Object.keys(exp.forgettingExtensions).map(function (ek) {
          const ex = exp.forgettingExtensions[ek];
          const i5 = ex.checkpoints.indexOf(5000);
          let detail = '';
          if (ek === 'g2Anneal' && ex.contrasts.G2_minus_G) {
            const g2g = ex.contrasts.G2_minus_G[i5];
            detail = '5k G=' + fmtPct(ex.byArm.G[i5].mean) + ', G2=' + fmtPct(ex.byArm.G2[i5].mean) + ', G2−G=' + fmtPp(g2g) + ' (' + g2g.posCount + '+/' + g2g.negCount + '-)';
          } else if (ex.primaryDiffEB5000) {
            const retB = ex.returnToOriginal && ex.returnToOriginal.B ? fmtPct(ex.returnToOriginal.B.meanRetention[i5].mean) : '—';
            const retE = ex.returnToOriginal && ex.returnToOriginal.E ? fmtPct(ex.returnToOriginal.E.meanRetention[i5].mean) : '—';
            const exVerdictLbl = (ex.primaryDiffEB5000.ci95Low >= -0.02 && ex.primaryDiffEB5000.ci95High <= 0.02)
              ? 'WITHIN_PRACTICAL_BOUND'
              : ex.primaryPracticalVerdict;
            detail = 'K=' + ex.K + ', p=' + ex.noiseP + ' (bound ' + fmtPct(ex.exactUpperBound, 0) + ') · 5k: A=' + fmtPct(ex.byArm.A[i5].mean) +
              ', B=' + fmtPct(ex.byArm.B[i5].mean) + ', C=' + fmtPct(ex.byArm.C[i5].mean) + ', D=' + fmtPct(ex.byArm.D[i5].mean) +
              ', E=' + fmtPct(ex.byArm.E[i5].mean) + ' · E−B=' + fmtPp(ex.primaryDiffEB5000) + ' [' + exVerdictLbl + '] · Orig@5k B=' + retB + ', E=' + retE;
          }
          return '<tr><td><strong>' + (extLabels[ek] || ek) + '</strong></td><td class="tabular">n=' + ex.nPairs + '</td><td>' + detail + '</td></tr>';
        }).join('');
        extHtml =
          '<h4 style="margin:0.9rem 0 0.35rem;font-size:0.92rem;">' +
          (isEn ? 'Separate Pre-Registered Extension Addenda (Reported Separately From Discovery Set runs/011)' : '独立附加延伸实验（与发现集 runs/011 严格分列报告，不合并）') +
          '</h4>' +
          '<div class="data-table-wrap"><table class="data-table"><thead><tr><th>Extension</th><th>Sample</th><th>5,000-Episode Results</th></tr></thead><tbody>' + extCards + '</tbody></table></div>';
      }

      const corrTxt = fm.earlyReuseCorrelation
        ? (isEn
          ? (' Early 1,000-ep B − D = ' + fmtPp(fm.contrasts.B_minus_D[fm.checkpoints.indexOf(1000)]) + ' (' + fm.contrasts.B_minus_D[fm.checkpoints.indexOf(1000)].posCount + '/20 positive); observational correlation with initial cross compatibility r = ' + fm.earlyReuseCorrelation.pairLevelR_BD_1k.toFixed(3) + ' (n=20 pairs) / ' + fm.earlyReuseCorrelation.dirLevelR_BD_1k.toFixed(3) + ' (n=40 dirs)' + (fm.earlyReuseCorrelation.pairLevelR_EF_1k !== undefined ? ', vs E − F r = ' + fm.earlyReuseCorrelation.pairLevelR_EF_1k.toFixed(3) : '') + ' (observational only).')
          : (' 第 1,000 回合 B − D = ' + fmtPp(fm.contrasts.B_minus_D[fm.checkpoints.indexOf(1000)]) + '（' + fm.contrasts.B_minus_D[fm.checkpoints.indexOf(1000)].posCount + '/20 对正向）；与初始跨队兼容度的观察性相关 r = ' + fm.earlyReuseCorrelation.pairLevelR_BD_1k.toFixed(3) + '（n=20 对）/ ' + fm.earlyReuseCorrelation.dirLevelR_BD_1k.toFixed(3) + '（n=40 方向）' + (fm.earlyReuseCorrelation.pairLevelR_EF_1k !== undefined ? '，而 E − F 仅 r = ' + fm.earlyReuseCorrelation.pairLevelR_EF_1k.toFixed(3) : '') + '（仅为观察性相关，非因果操纵）。'))
        : '';

      const headSummary = eb5
        ? (isEn
          ? ('Dataset ' + fm.sourceRun + ' (n=' + fm.nPairs + ' pairs, K=' + fm.K + ', p=' + fm.noiseP + ', oneShotMultiplier=' + (fm.oneShotMultiplier !== null ? fm.oneShotMultiplier.toFixed(6) : '—') + '): 5,000-ep E − B = <strong>' + fmtPp(eb5) + '</strong> ' + fmtCiRange(eb5) + ' (' + eb5.posCount + '/' + fm.nPairs + ' positive) → <strong>' + verdictTxt + '</strong>.' + (fm.cExtra3000 && fm.G5k_minus_C3k ? (' C at 3,000 ep = ' + fmtPct(fm.cExtra3000.mean) + ' vs G at 5,000 ep = ' + fmtPct(fm.byArm.G[fm.checkpoints.indexOf(5000)].mean) + ' (G5k−C3k ' + fmtPp(fm.G5k_minus_C3k) + ').') : '') + corrTxt)
          : ('数据集 ' + fm.sourceRun + '（n=' + fm.nPairs + ' 对，K=' + fm.K + '，p=' + fm.noiseP + '，一次收缩倍率=' + (fm.oneShotMultiplier !== null ? fm.oneShotMultiplier.toFixed(6) : '—') + '）：5,000 回合 E − B = <strong>' + fmtPp(eb5) + '</strong> ' + fmtCiRange(eb5) + '（' + eb5.posCount + '/' + fm.nPairs + ' 对正向）→ <strong>' + verdictTxt + '</strong>。' + (fm.cExtra3000 && fm.G5k_minus_C3k ? (' C 在 3,000 回合为 ' + fmtPct(fm.cExtra3000.mean) + '，G 在 5,000 回合为 ' + fmtPct(fm.byArm.G[fm.checkpoints.indexOf(5000)].mean) + '（G5k−C3k ' + fmtPp(fm.G5k_minus_C3k) + '）。') : '') + corrTxt))
        : (isEn
          ? ('Dataset ' + fm.sourceRun + ' (n=' + fm.nPairs + ' pairs, K=' + fm.K + ', p=' + fm.noiseP + '): delayed annealing clock comparison G2 vs G.')
          : ('数据集 ' + fm.sourceRun + '（n=' + fm.nPairs + ' 对，K=' + fm.K + '，p=' + fm.noiseP + '）：延迟退火时钟对照 G2 与 G。'));

      body.innerHTML =
        (state.mechSelectedDataset === 'main011'
          ? '<div class="chart-img-frame"><img src="reports/charts/forgetting_mechanisms.svg" alt="Seven-Arm Re-Adaptation Comparison at K = 8" /></div>' +
            '<div class="chart-img-frame" style="margin-top:0.6rem;"><img src="reports/charts/partner_retention.svg" alt="New-Partner Gain and Original-Partner Retention Trade-Off at K = 8" /></div>'
          : '') +
        '<div style="display:flex;align-items:center;gap:0.4rem;flex-wrap:wrap;margin:0.6rem 0 0.35rem;">' +
        '<strong style="font-size:0.84rem;">' + (isEn ? 'Study Dataset (Separate, Never Merged):' : '切换独立数据集（分列展示、绝不合并）：') + '</strong>' + dsButtons +
        '</div>' +
        '<p class="muted" style="margin:0.45rem 0;">' + headSummary + '</p>' +
        '<div style="display:flex;align-items:center;gap:0.45rem;flex-wrap:wrap;margin:0.55rem 0;">' +
        '<strong style="font-size:0.86rem;">' + (isEn ? 'Inspect Checkpoint Episode:' : '按回合切换查看：') + '</strong>' + epButtons +
        '</div>' +
        '<div class="data-table-wrap"><table class="data-table"><thead><tr>' +
        '<th>' + (isEn ? 'Arm (Ep ' + state.mechSelectedEp + ')' : '实验组（回合 ' + state.mechSelectedEp + '）') + '</th>' +
        '<th>' + (isEn ? 'New Partner (95% CI)' : '新搭档解析正确率') + '</th>' +
        '<th>95% CI</th>' +
        '<th>' + (isEn ? 'Orig Partner Retention' : '原搭档保留率') + '</th>' +
        '<th>' + (isEn ? 'Orig Loss' : '原搭档损失') + '</th>' +
        '<th>' + (isEn ? '15k <Bound−2% Dirs' : '15k 低于上限−2%') + '</th>' +
        '</tr></thead><tbody>' + armRows + '</tbody></table></div>' +
        '<h4 style="margin:0.85rem 0 0.35rem;font-size:0.92rem;">' + (isEn ? 'Paired Contrasts at Ep ' + state.mechSelectedEp + ' (n=' + fm.nPairs + ' Independent Seed Pairs)' : '回合 ' + state.mechSelectedEp + ' 配对差值与 95% 区间（n=' + fm.nPairs + ' 独立种子对）') + '</h4>' +
        '<div class="data-table-wrap"><table class="data-table"><thead><tr><th>Contrast</th><th>Mean ± Half-CI</th><th>95% CI</th><th>Pairs (+ / − / =)</th></tr></thead><tbody>' + contrastRows + '</tbody></table></div>' +
        retHtml +
        gradHtml +
        extHtml +
        '<details id="mech-pair-details" style="margin-top:0.8rem;"><summary style="cursor:pointer;font-weight:700;font-size:0.88rem;">' +
        (isEn
          ? ('Traceable ' + fm.nPairs + '-Pair Raw Table at Ep ' + tableEp + ' (All ' + shownArms.length + ' Arms: ' + shownArms.join(', ') + ')')
          : ('展开 ' + fm.nPairs + ' 对原始样本明细表（回合 ' + tableEp + ' · 全部 ' + shownArms.length + ' 组：' + shownArms.join('、') + '，随回合同步更新）')) +
        '</summary><div class="data-table-wrap" style="margin-top:0.45rem;"><table class="data-table"><thead><tr>' +
        pairHeaders +
        '</tr></thead><tbody>' + pairRows + '</tbody></table></div></details>';

      body.querySelectorAll('.mech-ep-btn').forEach(function (btn) {
        btn.addEventListener('click', function () {
          state.mechSelectedEp = Number(btn.getAttribute('data-ep'));
          renderBatchPanel();
        });
      });
      body.querySelectorAll('.mech-ds-btn').forEach(function (btn) {
        btn.addEventListener('click', function () {
          state.mechSelectedDataset = btn.getAttribute('data-ds');
          renderBatchPanel();
        });
      });
      return;
    }

    if (tab === 'retention') {
      const v6 = exp.v060RetentionStudies;
      const isEn = state.lang === 'en';
      if (!v6 || !v6.q42 || !v6.q43 || !v6.q44 || !v6.q43.dualGatesAt5000 || !v6.q43.dualGatesAt5000.gate1_origMeanGainVsE || !v6.q43.dualGatesAt5000.gate2_newPartnerDiffVsE) {
        body.innerHTML =
          '<div id="v060-headline-banner" class="batch-banner" style="background:#FFF8E7;border-left:4px solid #C27A2B;color:#18212B;margin-bottom:0.75rem;">' +
          '<strong>' + (isEn ? 'Q43 Confirmation Data Missing: ' : 'Q43 确认数据缺失：') + '</strong>' +
          (isEn ? 'Required v0.6.0 confirmation summary fields are absent. Run scripts/verify_q43_confirmation_independent.py and report.py.' : '缺少完整的 v0.6.0 确认集摘要字段，请运行独立复算与报告脚本生成。') +
          '</div>';
        return;
      }
      const fmtPp = function (stat) {
        return (stat.mean * 100 >= 0 ? '+' : '') + (stat.mean * 100).toFixed(2) + ' ± ' + (stat.halfCi95 * 100).toFixed(2) + ' pp';
      };
      const fmtCi = function (stat) {
        return '[' + (stat.ci95Low * 100 >= 0 ? '+' : '') + (stat.ci95Low * 100).toFixed(2) + ', ' + (stat.ci95High * 100 >= 0 ? '+' : '') + (stat.ci95High * 100).toFixed(2) + '] pp';
      };

      // 1. Q40 Confidence Attenuation vs Codebook Rewriting
      let q40Html = '';
      if (v6.q40 && v6.q40.runs011) {
        const q40_11 = v6.q40.runs011;
        const stOrder = ['0-', '0+', '25', '50', '200', '1000', '5000'];
        const q40Rows = stOrder.map(function (st) {
          const d = q40_11.armEStages[st];
          if (!d) return '';
          return '<tr>' +
            '<td><strong>' + st + '</strong></td>' +
            '<td>' + fmtPct(d.origSoft) + '</td>' +
            '<td>' + fmtPct(d.origFixedInvCal) + '</td>' +
            '<td>' + fmtPct(d.origGreedy) + '</td>' +
            '<td>' + d.totalPreservedArgmax + ' / 640</td>' +
            '<td>' + fmtPct(d.newSoft) + '</td>' +
            '</tr>';
        }).join('');
        const b40 = q40_11.armB40Batch1kTo2k;
        q40Html =
          '<h4 style="margin:0.85rem 0 0.35rem;font-size:0.94rem;">' +
          (isEn ? '1. Q40 Confidence Drop vs True Codebook Rewriting (runs/011 Read-Only Replay, Parity Error 0.00e+00)' : '1. Q40 置信度衰减与真实改码分离（runs/011 只读重放，轨迹误差 0.00e+00）') +
          '</h4>' +
          '<p class="muted" style="margin:0 0 0.45rem;font-size:0.82rem;">' +
          (isEn
            ? ('One-shot shrink (0- → 0+) drops soft original-partner accuracy 99.27% → 16.37% while keeping 640/640 argmax actions and 99.69% greedy intact; fixed inverse temperature (×' + q40_11.fixedInverseTempMultiplier.toFixed(2) + ') restores exact 99.27%. True irreversible rewriting occurs during subsequent training (25→5,000 ep). In Arm B 1k→2k (40 batches, 0.00e+00 recon err): soft drops ' + (b40.softTotalDelta.mean * 100).toFixed(2) + ' pp = shrink ' + (b40.softShrinkSum.mean * 100).toFixed(2) + ' + learn +' + (b40.softLearnSum.mean * 100).toFixed(2) + ' pp while greedy rises +' + (b40.greedyTotalDelta.mean * 100).toFixed(2) + ' pp (shrink 0.00 pp).')
            : ('一次收缩（0- → 0+）仅把按概率回配从 99.27% 压低到 16.37%，全部 640/640 首选动作与 99.69% 贪心回配完好无损，固定逆倍数（×' + q40_11.fixedInverseTempMultiplier.toFixed(2) + '）可精确恢复至 99.27%；真正的不可逆改码发生在后续训练（25→5,000 回合）。B 组 1k→2k 全部 40 批精分（还原误差 0.00e+00）：按概率净降 ' + (b40.softTotalDelta.mean * 100).toFixed(2) + ' pp = 收缩 ' + (b40.softShrinkSum.mean * 100).toFixed(2) + ' + 学习 +' + (b40.softLearnSum.mean * 100).toFixed(2) + ' pp，而贪心净升 +' + (b40.greedyTotalDelta.mean * 100).toFixed(2) + ' pp（收缩项严格 0.00 pp）。')) +
          '</p>' +
          '<div class="data-table-wrap"><table class="data-table"><thead><tr>' +
          '<th>' + (isEn ? 'Arm E Stage' : 'E 组阶段') + '</th>' +
          '<th>' + (isEn ? 'Orig Soft' : '原搭档概率') + '</th>' +
          '<th>' + (isEn ? 'Fixed Inverse Cal' : '固定逆温校准') + '</th>' +
          '<th>' + (isEn ? 'Orig Greedy' : '原搭档贪心') + '</th>' +
          '<th>' + (isEn ? 'Argmax Preserved' : '首选保持') + '</th>' +
          '<th>' + (isEn ? 'New Partner Soft' : '新搭档概率') + '</th>' +
          '</tr></thead><tbody>' + q40Rows + '</tbody></table></div>';
      }

      // 2. Q42 13-Arm Screening
      const q42 = v6.q42;
      const q42Rows = q42.arms.map(function (arm) {
        const a5 = q42.byArm[arm].at5000;
        const origStr = a5.meanRetention ? fmtPct(a5.meanRetention.mean) : 'N/A';
        const sbStr = a5.senderBack ? fmtPct(a5.senderBack.mean) : 'N/A';
        const rbStr = a5.receiverBack ? fmtPct(a5.receiverBack.mean) : 'N/A';
        const wsStr = a5.worstSide ? fmtPct(a5.worstSide.mean) : 'N/A';
        const diffNew = a5.newSoftMinusE ? fmtPp(a5.newSoftMinusE) : '—';
        const mark = arm === q42.selectedCandidate ? ' ★' : '';
        return '<tr' + (arm === q42.selectedCandidate ? ' style="font-weight:700;background:rgba(42,127,98,0.08);"' : '') + '>' +
          '<td>' + arm + mark + '</td>' +
          '<td>' + fmtPct(a5.newSoft.mean) + '</td>' +
          '<td>' + diffNew + '</td>' +
          '<td>' + origStr + '</td>' +
          '<td>' + sbStr + '</td>' +
          '<td>' + rbStr + '</td>' +
          '<td>' + wsStr + '</td>' +
          '</tr>';
      }).join('');

      // 3. Q43 Independent Confirmation
      const q43 = v6.q43;
      const g1 = q43.dualGatesAt5000.gate1_origMeanGainVsE;
      const g2 = q43.dualGatesAt5000.gate2_newPartnerDiffVsE;
      const bd = q43.bilateralDisclosureAt5000;
      const cand = q43.lockedCandidate;
      const q43Rows = ['A', 'B', 'C', 'E', cand].map(function (arm) {
        const a5 = q43.byArm[arm].at5000;
        const a15 = q43.byArm[arm].at15000;
        return '<tr' + (arm === cand ? ' style="font-weight:700;background:rgba(42,127,98,0.08);"' : '') + '>' +
          '<td>' + arm + '</td>' +
          '<td>' + fmtPct(a5.newSoft.mean) + ' ± ' + fmtPct(a5.newSoft.halfCi95) + '</td>' +
          '<td>' + (a5.meanRetention ? fmtPct(a5.meanRetention.mean) + ' ± ' + fmtPct(a5.meanRetention.halfCi95) : 'N/A') + '</td>' +
          '<td>' + (a5.senderBack ? fmtPct(a5.senderBack.mean) : 'N/A') + '</td>' +
          '<td>' + (a5.receiverBack ? fmtPct(a5.receiverBack.mean) : 'N/A') + '</td>' +
          '<td>' + (a5.worstSide ? fmtPct(a5.worstSide.mean) : 'N/A') + '</td>' +
          '<td>' + fmtPct(a15.newSoft.mean) + '</td>' +
          '</tr>';
      }).join('');

      // 4. Q44 Real Return Retraining & Switch-Back
      const q44 = v6.q44;
      const q44Rows = q44.arms.map(function (arm) {
        const d = q44.byArm[arm];
        const last = d.meanReturnCurveSoft.length - 1;
        return '<tr>' +
          '<td><strong>' + arm + '</strong></td>' +
          '<td>' + fmtPct(d.preReturn5k_newSoft.mean) + '</td>' +
          '<td>' + fmtPct(d.preReturn5k_origMeanSoft.mean) + '</td>' +
          '<td>' + fmtPct(d.meanReturnCurveSoft[last].mean) + ' ± ' + fmtPct(d.meanReturnCurveSoft[last].halfCi95) + '</td>' +
          '<td>' + fmtPct(d.senderReturnCurveSoft[last].mean) + ' / ' + fmtPct(d.receiverReturnCurveSoft[last].mean) + '</td>' +
          '<td>' + fmtPct(d.switchBackAfterReturn_soft.mean) + ' (' + (-d.switchBackLossVs5k_soft.mean * 100).toFixed(1) + ' pp)</td>' +
          '<td>' + fmtPct(d.continueCtrl2k_newSoft.mean) + '</td>' +
          '</tr>';
      }).join('');

      // 5. Exploratory Extensions X1–X3
      let extHtml = '';
      if (v6.extensions) {
        const ex = v6.extensions;
        const bullets = [];
        if (ex.x1 && ex.x1.runs014 && ex.x1.runs019) {
          bullets.push(isEn
            ? ('<li><strong>X1 (K=4 Who Changes First):</strong> runs/014 had only ' + ex.x1.runs014.even2222SenderTablesCount + '/40 even 2/2/2/2 sender tables and Arm A @1k changed ' + ex.x1.runs014.armA_ownDecoded.rawCorrectChanged + ' own-decoded vs ' + ex.x1.runs014.armA_ownDecoded.rawWrongChanged + ' wrong targets; fresh runs/019 replicated ' + ex.x1.runs019.even2222SenderTablesCount + '/40 even tables and ' + ex.x1.runs019.armA_ownDecoded.rawCorrectChanged + ' vs ' + ex.x1.runs019.armA_ownDecoded.rawWrongChanged + ' (20/20 pairs positive).</li>')
            : ('<li><strong>X1（K=4 谁先改码）：</strong>runs/014 仅 ' + ex.x1.runs014.even2222SenderTablesCount + '/40 张均匀 2/2/2/2 发送表，A 组 1k 正确目标改码 ' + ex.x1.runs014.armA_ownDecoded.rawCorrectChanged + '、错误目标 ' + ex.x1.runs014.armA_ownDecoded.rawWrongChanged + '；全新样本 runs/019 复现为 ' + ex.x1.runs019.even2222SenderTablesCount + '/40 张均匀表与 ' + ex.x1.runs019.armA_ownDecoded.rawCorrectChanged + ' vs ' + ex.x1.runs019.armA_ownDecoded.rawWrongChanged + '（20/20 对正向）。</li>'));
        }
        if (ex.x2 && ex.x2.decompositionAt5000) {
          const d5 = ex.x2.decompositionAt5000;
          const d15 = ex.x2.decompositionAt15000;
          bullets.push(isEn
            ? ('<li><strong>X2 (Schedule Decomposition, runs/020, 0.00e+00 equivalence):</strong> At 5k, total G2−C (' + (d5.total_G2_minus_Cstd.mean * 100).toFixed(2) + ' pp) = budget loss (' + (d5.factor1_pureBudgetLoss_CstdEffMinusCstdFull.mean * 100).toFixed(2) + ' pp) + RNG offset (' + (d5.factor2_pureRngOffset_atEffBudget.mean * 100).toFixed(2) + ' pp, 10/20+) + anneal shift (+' + (d5.factor3_pureAnnealShift_G2MinusG.mean * 100).toFixed(2) + ' pp, 20/20+). At 15k, faster anneal reverses in mean (' + (d15.factor3_pureAnnealShift_G2MinusG.mean * 100).toFixed(2) + ' pp) due to occasional 7/8 symbol collapse.</li>')
            : ('<li><strong>X2（训练日程精确拆解，runs/020，等价误差 0.00e+00）：</strong>5,000 回合总差 G2−C（' + (d5.total_G2_minus_Cstd.mean * 100).toFixed(2) + ' pp）= 少学 2k 预算（' + (d5.factor1_pureBudgetLoss_CstdEffMinusCstdFull.mean * 100).toFixed(2) + ' pp）+ 随机段偏移（' + (d5.factor2_pureRngOffset_atEffBudget.mean * 100).toFixed(2) + ' pp，10/20 正）+ 退火时钟提前（+' + (d5.factor3_pureAnnealShift_G2MinusG.mean * 100).toFixed(2) + ' pp，20/20 正）。但 15,000 回合终点处提前退火均值反转（' + (d15.factor3_pureAnnealShift_G2MinusG.mean * 100).toFixed(2) + ' pp），源于偶发 7/8 符号塌缩。</li>'));
        }
        if (ex.x3 && ex.x3.x3a_noise02_K8 && ex.x3.x3b_capacity_K4) {
          const x3a = ex.x3.x3a_noise02_K8;
          const x3b = ex.x3.x3b_capacity_K4;
          const u3a = x3a.summary.ep5000.UL_S_minus_E;
          const u3b = x3b.summary.ep5000.UL_S_minus_E;
          bullets.push(isEn
            ? ('<li><strong>X3 (Out-of-Domain Generalization &amp; Chaos Invariant):</strong> Under K=8, p=0.20 (ceiling 80%, runs/021), UL_S beats E by +' + (u3a.newSoft.mean * 100).toFixed(2) + ' pp new (' + fmtPct(x3a.summary.ep5000.arms.UL_S.newSoft.mean) + ') and +' + (u3a.origMean.mean * 100).toFixed(2) + ' pp orig; under K=4, p=0 (ceiling 50%, runs/022), UL_S beats E by +' + (u3b.newSoft.mean * 100).toFixed(2) + ' pp new (' + fmtPct(x3b.summary.ep5000.arms.UL_S.newSoft.mean) + ') and +' + (u3b.origMean.mean * 100).toFixed(2) + ' pp orig (still single-side frozen). Chaos p=(K−1)/K exact 12.50% analytical/greedy &amp; 0.0 bits MI verified across K=2,4,8.</li>')
            : ('<li><strong>X3（带噪与低容量外推及混沌 12.5% 不变量）：</strong>K=8, p=0.20（上限 80%，runs/021）下 UL_S 新搭档高出 E +' + (u3a.newSoft.mean * 100).toFixed(2) + ' pp（达 ' + fmtPct(x3a.summary.ep5000.arms.UL_S.newSoft.mean) + '）、原搭档均值高 +' + (u3a.origMean.mean * 100).toFixed(2) + ' pp；K=4, p=0（上限 50%，runs/022）下新搭档高 +' + (u3b.newSoft.mean * 100).toFixed(2) + ' pp（达 ' + fmtPct(x3b.summary.ep5000.arms.UL_S.newSoft.mean) + '）、原搭档均值高 +' + (u3b.origMean.mean * 100).toFixed(2) + ' pp（仍属单侧冻结保护）。混沌边界 p=(K−1)/K 在 K=2/4/8 精确验证 12.50% 解析/贪心率与 0.0 bit 互信息。</li>'));
        }
        if (bullets.length > 0) {
          extHtml =
            '<h4 style="margin:0.85rem 0 0.35rem;font-size:0.94rem;">' +
            (isEn ? '5. Exploratory Extensions X1–X3 (Separate From Confirmatory Verdict)' : '5. 探索性扩展研究 X1–X3（独立单列，不改写确认结论）') +
            '</h4><ul style="margin:0.2rem 0 0.4rem 1.2rem;font-size:0.84rem;line-height:1.5;">' + bullets.join('') + '</ul>';
        }
      }

      // Q48 N5 closure: compute Q43 banner dynamically from real gate thresholds, counts & verdict; detect contradictions!
      const dg5 = q43.dualGatesAt5000;
      const g1Thr = typeof g1.thresholdCiLow === 'number' ? g1.thresholdCiLow : 0.05;
      const g2Thr = typeof g2.thresholdCiLow === 'number' ? g2.thresholdCiLow : -0.03;
      const calcG1Pass = Number.isFinite(g1.ci95Low) && g1.ci95Low > g1Thr;
      const calcG2Pass = Number.isFinite(g2.ci95Low) && g2.ci95Low > g2Thr;
      const calcBothPass = calcG1Pass && calcG2Pass;
      const expectedVerdict = calcBothPass ? 'CONFIRMED_DUAL_GATE_PASS' : 'UNCONFIRMED_GATE_FAILED';
      const q43Contradictory =
        (typeof dg5.bothGatesPassed === 'boolean' && dg5.bothGatesPassed !== calcBothPass) ||
        (typeof g1.passed === 'boolean' && g1.passed !== calcG1Pass) ||
        (typeof g2.passed === 'boolean' && g2.passed !== calcG2Pass) ||
        (typeof dg5.verdict === 'string' && dg5.verdict !== expectedVerdict);
      const bannerStyle = q43Contradictory
        ? 'background:#FDECEC;border-left:4px solid #C0392B;color:#18212B;margin-bottom:0.75rem;'
        : (calcBothPass
          ? 'background:#EEF6F2;border-left:4px solid #2A7F62;color:#18212B;margin-bottom:0.75rem;'
          : 'background:#FFF5EB;border-left:4px solid #C25A2B;color:#18212B;margin-bottom:0.75rem;');
      const g1PosStr = (g1.posCount !== undefined && g1.n !== undefined) ? (g1.posCount + '/' + g1.n) : ('?/' + q43.nPairs);
      const g2PosStr = (g2.posCount !== undefined && g2.n !== undefined) ? (g2.posCount + '/' + g2.n) : ('?/' + q43.nPairs);
      const statusPhrase = q43Contradictory
        ? (isEn
          ? ('CONTRADICTORY SUMMARY (stored verdict=' + dg5.verdict + ', bothGatesPassed=' + dg5.bothGatesPassed + ' disagrees with numeric gates: G1=' + (calcG1Pass ? 'PASS' : 'FAIL') + ', G2=' + (calcG2Pass ? 'PASS' : 'FAIL') + ')')
          : ('摘要判定矛盾（记录结论 ' + dg5.verdict + ' / bothGatesPassed=' + dg5.bothGatesPassed + ' 与数值门槛冲突：门槛1=' + (calcG1Pass ? '过' : '未过') + '，门槛2=' + (calcG2Pass ? '过' : '未过') + '）'))
        : (calcBothPass
          ? (isEn
            ? ('PASSED both gates (OrigMean ' + g1PosStr + ' positive, NewSoft ' + g2PosStr + ' positive)')
            : ('通过双门槛（原搭档 ' + g1PosStr + ' 对正向，新搭档 ' + g2PosStr + ' 对正向）'))
          : (isEn
            ? ('FAILED dual gates (UNCONFIRMED_GATE_FAILED — Gate 1 ' + (calcG1Pass ? 'PASS' : 'FAIL') + ' [' + g1PosStr + '+], Gate 2 ' + (calcG2Pass ? 'PASS' : 'FAIL') + ' [' + g2PosStr + '+])')
            : ('未通过双门槛（UNCONFIRMED_GATE_FAILED — 门槛1' + (calcG1Pass ? '通过' : '未通过') + ' [' + g1PosStr + ' 正向]，门槛2' + (calcG2Pass ? '通过' : '未通过') + ' [' + g2PosStr + ' 正向]）')));

      body.innerHTML =
        '<div id="v060-headline-banner" class="batch-banner" style="' + bannerStyle + '">' +
          '<strong>' + (isEn ? 'Q43 Confirmatory Verdict (' + q43.sourceRun + ', n=' + q43.nPairs + ' unseen pairs): ' : 'Q43 独立确认结论（' + q43.sourceRun + '，全新 n=' + q43.nPairs + ' 对）：') + '</strong>' +
          (isEn
            ? ('Locked candidate ' + cand + ' ' + statusPhrase + ': OrigMean ' + fmtPp(g1) + ' ' + fmtCi(g1) + ', NewSoft ' + fmtPp(g2) + ' ' + fmtCi(g2) + '. MANDATORY CAVEAT: ' + bd.bilateralStatus + ' — ReceiverBack ' + fmtPct(bd.candidate_receiverBack.mean) + ' (frozen) vs SenderBack ' + fmtPct(bd.candidate_senderBack.mean) + ' (rewritten).')
            : ('锁定候选 ' + cand + ' ' + statusPhrase + '：原搭档均值 ' + fmtPp(g1) + ' ' + fmtCi(g1) + '，新搭档 ' + fmtPp(g2) + ' ' + fmtCi(g2) + '。<strong>重要边界披露（' + bd.bilateralStatus + '）：</strong>仅冻结接收者侧保住 ' + fmtPct(bd.candidate_receiverBack.mean) + '，更新发送者侧降至 ' + fmtPct(bd.candidate_senderBack.mean) + '（双侧均保请看筛选集 P50/P70）。')) +
        '</div>' +
        q40Html +
        '<h4 style="margin:0.85rem 0 0.35rem;font-size:0.94rem;">' +
        (isEn ? '2. Q42 13-Arm Screening Trade-Off (runs/016, n=20, 5,000 Ep)' : '2. Q42 十三组筛选取舍曲线（runs/016，n=20 对，5,000 回合）') +
        '</h4>' +
        '<div class="chart-img-frame"><img src="reports/charts/q42_screening_tradeoff.svg" alt="Thirteen-Arm Retention and New-Partner Tradeoff at 5000 Ep" /></div>' +
        '<div class="data-table-wrap"><table class="data-table"><thead><tr>' +
        '<th>Arm</th><th>New 5k</th><th>New − E</th><th>Orig Mean</th><th>Sender Back</th><th>Recv Back</th><th>Worst Side</th>' +
        '</tr></thead><tbody>' + q42Rows + '</tbody></table></div>' +
        '<h4 style="margin:0.85rem 0 0.35rem;font-size:0.94rem;">' +
        (isEn ? '3. Q43 Independent Confirmation &amp; Fixed-Policy Weighted Scenarios (runs/017, n=20)' : '3. Q43 独立确认与固定策略加权情景（runs/017，n=20 对）') +
        '</h4>' +
        '<div class="chart-img-frame"><img src="reports/charts/q43_confirmation_gates.svg" alt="Independent Confirmation of Locked Candidate UL_S at 5000 Ep" /></div>' +
        '<div class="data-table-wrap"><table class="data-table"><thead><tr>' +
        '<th>Arm</th><th>New 5k (95% CI)</th><th>Orig Mean 5k</th><th>Sender Back</th><th>Recv Back</th><th>Worst Side</th><th>New 15k</th>' +
        '</tr></thead><tbody>' + q43Rows + '</tbody></table></div>' +
        '<h4 style="margin:0.85rem 0 0.35rem;font-size:0.94rem;">' +
        (isEn ? '4. Q44 Real Return-to-Original Retraining &amp; Secondary Switch-Back (runs/018, 0→2,000 Ep)' : '4. Q44 真实换回原搭档重学与二次切回试验（runs/018，0→2,000 回合）') +
        '</h4>' +
        '<p class="muted" style="margin:0 0 0.45rem;font-size:0.82rem;">' +
        (isEn
          ? 'Note: Read-only back-eval (ep 0), real single-side return retraining (0→2,000 ep, no re-shrink, original partners bit-exact frozen), and fixed-policy weighted scenarios above are distinct experiments. Without re-shrinking at 5k, saturated UL_S senders show second-order inertia (only 29.20% at 2k), whereas B rebounds fastest bilaterally (89.19%) at the cost of a −63.72 pp secondary switch-back loss.'
          : '口径区分：上方加权情景仅评估固定策略；下方为真实单侧回访训练（5k 处不再次收缩，原冻结搭档零漂移）。未再收缩时，UL_S 已饱和发送者出现二次惯性（2k 回访仅达 29.20%），而 B 组双侧回访最快（89.19%），但二次切回新搭档损失最大（−63.72 pp）。') +
        '</p>' +
        '<div class="chart-img-frame"><img src="reports/charts/q44_return_and_switchback.svg" alt="Real Return-to-Original Retraining and Secondary Switch-Back" /></div>' +
        '<div class="data-table-wrap"><table class="data-table"><thead><tr>' +
        '<th>Arm</th><th>Pre-5k New</th><th>Pre-5k Orig</th><th>Return @2k Mean</th><th>Return @2k S / R</th><th>Switch-Back (Δ vs 5k)</th><th>+2k Ctrl New</th>' +
        '</tr></thead><tbody>' + q44Rows + '</tbody></table></div>' +
        extHtml;
      return;
    }

    if (tab === 'v080') {
      const guide = exp.v080PartnerStudies?.guide;
      const en = state.lang === 'en';
      const local = (zh, english) => en ? english : zh;
      const cases = {
        '049': [local('换人后还要回原队','Return to the original teams'), 'N10', 'Keep65',
          local('八个暗号。每方保留自己的八个旧首选。对原搭档的较差侧有帮助，代价是磨合中少答对一些。','Eight signals. Both roles remember their old favorites. The weaker return improves at a cost in training hits.'),
          'partners.html?study=049'],
        '059': [local('更在意磨合过程','Prioritize early rewards'), 'Keep65', 'Ease16',
          local('八个暗号。先提高学习率，再回到原节奏。这一批在磨合期多答对，终点较差侧相近。','Eight signals. A higher initial learning rate improved training success here. Weaker-role scores finished close together.'),
          'partners.html?study=059'],
        '067': [local('八个目标只有四个暗号','Use four signals for eight targets'), 'N10', 'UL10@90',
          local('只训练发送方。把握不足时恢复自己的旧首选。这个规则在八暗号下失效，不能跨条件照搬。','Train only the sender. Restore old favorites where confidence is low. This failed to transfer to eight signals.'),
          'partners.html?study=052#confidence'],
        '070': [local('回访时突然有噪声','Handle noise on a return visit'), 'Cal1', 'Track',
          local('长回访，不告知换人时间。训练时无噪声，回访时有 20% 噪声。继续跟踪反馈能改善全程得分，但换人后的前八次更差。','Long visits with unannounced changes. Noise rises from zero to 20%. Tracking feedback helps overall but hurts the first eight interactions.'),
          'returns.html?test=20#calibration'],
        '071': [local('可以约定轮流试探','Agree on a probing schedule'), 'Ease16', 'Split800',
          local('无噪声，磨合后双方都用首选，原搭档仍按概率选。Split800 包括每方 800 次示范，另需约 131 字节记忆。','No noise. Both active players take their top action. Original partners keep sampling. Split800 includes 800 demonstrations and about 131 extra bytes per role.'),
          'partners.html?study=056#deployment'],
        '072': [local('想更早结束磨合','Stop adapting earlier'), 'Full', 'Short',
          local('无噪声。完整磨合与每方示范 350 次后固定动作的比较。两种方法都实际互动 5,000 次。页面可切换 20% 噪声，并试用紧凑计数器。',
          'Clean conditions. Compare full training with freezing after 350 demonstrations per role. Both run 5,000 interactions. Explore 20% noise and try the compact counter.'),
          'partners.html?study=056#compact']
      };
      const key = state.guideStudy || '049';
      const number = guide?.[key];
      if (!number || !number.measures || !Object.keys(cases).every(id=>guide[id])) {
        body.textContent = local('请检查换人实验汇总文件是否完整。','Check the partner summary for missing studies.');
        return;
      }
      const item = cases[key];
      const names = {
        N: local('新搭档 N','New partner N'), W: local('旧搭档较差侧 W','Weaker old role W'),
        success: local('磨合成功率','Training success'), total: local('全程成功率','Overall success'),
        first8: local('换人后前八次','First eight after a switch'), later: local('第九次起','From interaction nine')
      };
      if (key === '072') names.success=local('全程成功率','Overall success');
      const fields = key === '070' ? ['total','first8','later'] : ['N','W','success'];
      const measures = fields.map(k=>[k,number.measures[k]]);
      const expectedMethods = key === '067' ? ['N10','Restore'] :
        key === '071' ? ['Ease16/both','Split800/both'] : item.slice(1,3);
      const valid = number.reference === expectedMethods[0] && number.candidate === expectedMethods[1] &&
        number.n * (['070','071','072'].includes(key)?2:1) === exp.v080PartnerStudies.studies?.[key]?.n &&
        Object.keys(number.measures).length === fields.length && measures.every(([k,v])=>
          Array.isArray(v) && v.length === 2 && v.every(x=>Number.isFinite(x)&&x>=0&&x<=1));
      if (!valid || !Number.isInteger(number.n) || number.n<=0) {
        body.textContent = local('比较数据不完整。','Study data incomplete.');
        return;
      }
      const tiles = measures.map(([k,[oldValue,newValue]])=>{
        const delta = (newValue-oldValue)*100;
        const sign = Math.abs(delta)<.005 ? (delta===0?'0.00':'≈0.00') : (delta>0?'+':'') + delta.toFixed(2);
        return '<div data-guide-measure="'+k+'"><dt>'+names[k]+'</dt><dd><span>'+fmtPct(oldValue,2)+
          '</span> → <strong>'+fmtPct(newValue,2)+'</strong></dd><dd class="'+(delta<0?'cost':'')+'">'+
          sign+local(' 个百分点',' pp')+'</dd></div>';
      }).join('');
      const [destination, fragment] = item[4].split('#');
      const href = destination+'&amp;lang='+(en?'en':'zh')+(fragment?'#'+fragment:'');
      body.innerHTML = '<div id="partner-guide"><div class="guide-head"><h3>'+
        local('换人之后，该选哪种方法？','What helps after changing partners?')+
        '</h3><label>'+local('想解决的问题','Situation')+' <select id="guide-case">'+
        Object.entries(cases).map(([id,info])=>'<option value="'+id+'"'+(id===key?' selected':'')+'>'+info[0]+'</option>').join('')+
        '</select></label></div><div aria-live="polite"><div class="guide-compare">'+key+' · '+number.n+
        local(' 对队伍',' pairs')+' · '+item[1]+' → '+item[2]+'</div><dl>'+tiles+'</dl>'+
        '<p>'+item[3]+'</p></div><a class="btn btn-primary btn-sm" id="guide-link" href="'+href+'">'+
        local('查看逐对结果与限制','Inspect results and limits')+' ↗</a></div>';
      $('guide-case').onchange=function(event) {
        if (!Object.hasOwn(cases,event.target.value)) return;
        state.guideStudy=event.target.value;
        renderBatchPanel();
        $('guide-case').focus({preventScroll:true});
      };
      return;
    }

    if (tab === 'v070') {
      const v7 = exp.v070BilateralStudies;
      const isEn = state.lang === 'en';
      if (!v7 || !v7.q50_block1) {
        body.innerHTML =
          '<div id="v070-headline-banner" class="batch-banner" style="background:#FFF8E7;border-left:4px solid #C27A2B;color:#18212B;">' +
          (isEn ? 'v0.7.0 Bilateral & Switching study data not generated yet.' : 'v0.7.0 双侧保留与切换研究数据尚未生成。') +
          '</div>';
        return;
      }
      if (!state.v070View) state.v070View = 'block1';
      if (state.v070Ep === undefined) state.v070Ep = 5000;
      if (!state.v070Dir) state.v070Dir = 'PAIR';
      if (state.v070WeightIdx === undefined) state.v070WeightIdx = 2; // 50%
      if (!state.v070WeightMetric) state.v070WeightMetric = 'W';

      const fmtPp7 = function (st) {
        return (st.mean * 100 >= 0 ? '+' : '') + (st.mean * 100).toFixed(2) + ' ± ' + (st.halfCi95 * 100).toFixed(2) + ' pp';
      };
      const fmtCi7 = function (st) {
        return '[' + (st.ci95Low * 100 >= 0 ? '+' : '') + (st.ci95Low * 100).toFixed(2) + ', ' + (st.ci95High * 100 >= 0 ? '+' : '') + (st.ci95High * 100).toFixed(2) + '] pp';
      };

      const views = [
        ['block1', isEn ? 'Block I · P50 Confirmation (024)' : '区块 I · P50 正式确认 (024)'],
        ['block23', isEn ? 'Blocks II–III · 11-Arm Screen & Confirm (025/026)' : '区块 II–III · 11 组探索与独立确认 (025/026)'],
        ['block4', isEn ? 'Block IV · Return Probe & 3-Cycle Switch (027/028)' : '区块 IV · 回访机制与三轮切换 (027/028)'],
        ['bounds', isEn ? 'Blocks V–VI · K=4 / Noise p=0.2 & Y1–Y5' : '区块 V–VI · K=4 / 噪声边界与 Y1–Y5 探索'],
        ['discovery', isEn ? 'Mechanisms & Sphere-Norm Breakthrough (Y6–Y13c)' : '深度机制与球面范数突破 (Y6–Y13c)']
      ];
      const viewBtns = views.map(function (v) {
        const act = state.v070View === v[0] ? ' btn-primary' : '';
        return '<button type="button" class="btn btn-sm v070-view-btn' + act + '" data-v7view="' + v[0] + '">' + v[1] + '</button>';
      }).join(' ');

      const q50 = v7.q50_block1;
      const g1 = q50.dualGatesAt5000.gate1_N_P50_minus_UL_S;
      const g2 = q50.dualGatesAt5000.gate2_W_P50_minus_UL_S;
      const rk = q50.lowScoreRiskCheckAt5000;
      const p50Pass = q50.dualGatesAt5000.bothGatesPassed;
      const bannerCss = p50Pass
        ? 'background:#EEF6F2;border-left:4px solid #2A7F62;color:#18212B;margin-bottom:0.75rem;'
        : 'background:#FFF5EB;border-left:4px solid #C25A2B;color:#18212B;margin-bottom:0.75rem;';

      let viewHtml = '';
      if (state.v070View === 'block1') {
        const weightKeys = ['0%', '25%', '50%', '75%', '100%'];
        const wKey = weightKeys[state.v070WeightIdx] || '50%';
        const wTable = state.v070WeightMetric === 'W' ? q50.weightedTablesAt5000.byW : q50.weightedTablesAt5000.byM;
        const armOrder = Object.keys(q50.byArmAt5000);
        const armRows = armOrder.map(function (a) {
          const s = q50.byArmAt5000[a];
          const wScore = wTable[a] ? wTable[a][wKey] : null;
          return '<tr' + (a === 'P50' ? ' style="font-weight:700;background:rgba(42,127,98,0.08);"' : '') + '>' +
            '<td><strong>' + a + '</strong></td>' +
            '<td class="tabular">' + fmtPct(s.N.mean) + ' ± ' + fmtPct(s.N.halfCi95) + '</td>' +
            '<td class="tabular">' + fmtPct(s.S.mean) + '</td>' +
            '<td class="tabular">' + fmtPct(s.R.mean) + '</td>' +
            '<td class="tabular">' + fmtPct(s.M.mean) + '</td>' +
            '<td class="tabular"><strong>' + fmtPct(s.W.mean) + ' ± ' + fmtPct(s.W.halfCi95) + '</strong></td>' +
            '<td class="tabular">' + s.pairMeanWLeChanceOf20 + '/20 (' + s.anyDirWLeChanceOf20 + '/20 any)</td>' +
            '<td class="tabular"><strong>' + (wScore !== null ? fmtPct(wScore) : '—') + '</strong></td>' +
            '</tr>';
        }).join('');

        // Interactive per-pair / per-direction / per-checkpoint drilldown (zero stale numbers on switch!)
        const dd = (v7.pairDrilldown && v7.pairDrilldown.block1_024) || [];
        const epChoices = [0, 50, 200, 500, 1000, 2000, 3000, 5000, 15000];
        if (epChoices.indexOf(state.v070Ep) < 0) state.v070Ep = 5000;
        const epBtns = epChoices.map(function (ep) {
          return '<button type="button" class="btn btn-sm v070-ep-btn' + (state.v070Ep === ep ? ' btn-primary' : '') + '" data-v7ep="' + ep + '">' + ep + '</button>';
        }).join(' ');
        const dirBtns = ['PAIR', 'AB', 'BA'].map(function (dm) {
          const lbl = dm === 'PAIR' ? (isEn ? 'Pair Mean' : '对均值') : dm;
          return '<button type="button" class="btn btn-sm v070-dir-btn' + (state.v070Dir === dm ? ' btn-primary' : '') + '" data-v7dir="' + dm + '">' + lbl + '</button>';
        }).join(' ');
        const epKey = String(state.v070Ep);
        const pairRows = dd.map(function (pr) {
          const pick = function (arm) {
            if (state.v070Dir === 'AB') return pr.dirs.AB[arm][epKey];
            if (state.v070Dir === 'BA') return pr.dirs.BA[arm][epKey];
            const a = pr.dirs.AB[arm][epKey], b = pr.dirs.BA[arm][epKey];
            return [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]), 0.5 * (a[2] + b[2]), 0.5 * (a[3] + b[3]), 0.5 * (a[4] + b[4])];
          };
          const p5 = pick('P50'), ul = pick('UL_S'), p7 = pick('P70'), e = pick('E');
          return '<tr>' +
            '<td class="tabular">' + pr.pairIndex + ' (' + pr.seedA + '/' + pr.seedB + ')</td>' +
            '<td class="tabular">' + fmtPct(p5[0]) + ' / ' + fmtPct(p5[1]) + ' / ' + fmtPct(p5[2]) + ' / <strong>' + fmtPct(p5[4]) + '</strong></td>' +
            '<td class="tabular">' + fmtPct(ul[0]) + ' / ' + fmtPct(ul[1]) + ' / ' + fmtPct(ul[2]) + ' / ' + fmtPct(ul[4]) + '</td>' +
            '<td class="tabular">' + fmtPct(p7[0]) + ' / ' + fmtPct(p7[4]) + '</td>' +
            '<td class="tabular">' + fmtPct(e[0]) + ' / ' + fmtPct(e[4]) + '</td>' +
            '<td class="tabular"><strong>' + ((p5[4] - ul[4]) * 100 >= 0 ? '+' : '') + ((p5[4] - ul[4]) * 100).toFixed(1) + ' pp</strong></td>' +
            '</tr>';
        }).join('');

        viewHtml =
          '<div class="chart-img-frame"><img src="reports/charts/q50_block1_p50_confirm.svg" alt="Block I Confirmatory Tradeoff and Dual Gates" /></div>' +
          '<div style="display:flex;flex-wrap:wrap;gap:0.75rem;align-items:center;margin:0.5rem 0;">' +
            '<label style="font-size:0.84rem;font-weight:600;">' + (isEn ? 'Old-Partner Weight: ' : '旧搭档权重：') + '<span id="v070-weight-val">' + wKey + '</span> ' +
              '<input type="range" id="v070-weight-slider" min="0" max="4" step="1" value="' + state.v070WeightIdx + '" style="vertical-align:middle;" />' +
            '</label>' +
            '<button type="button" class="btn btn-sm v070-wmet-btn' + (state.v070WeightMetric === 'W' ? ' btn-primary' : '') + '" data-v7wm="W">' + (isEn ? 'Objective: Worst-Side W' : '目标：较差侧 W') + '</button>' +
            '<button type="button" class="btn btn-sm v070-wmet-btn' + (state.v070WeightMetric === 'M' ? ' btn-primary' : '') + '" data-v7wm="M">' + (isEn ? 'Objective: Mean M (masks 1-side loss)' : '目标：均值 M（会掩盖单侧塌陷）') + '</button>' +
          '</div>' +
          '<div class="data-table-wrap"><table class="data-table"><thead><tr>' +
          '<th>Arm</th><th>N @5k</th><th>S @5k</th><th>R @5k</th><th>M @5k</th><th>W = min(S,R)</th><th>W≤12.5% Risk</th><th>Weighted (' + wKey + ' ' + state.v070WeightMetric + ')</th>' +
          '</tr></thead><tbody>' + armRows + '</tbody></table></div>' +
          '<h4 style="margin:0.85rem 0 0.35rem;font-size:0.92rem;">' +
            (isEn ? 'Per-Pair & Per-Direction Drill-Down (Block I, 37001/38001, Ep ' + state.v070Ep + ', ' + state.v070Dir + ')' : '逐对与逐方向明细（区块 I，37001/38001，回合 ' + state.v070Ep + '，视角 ' + state.v070Dir + '）') +
          '</h4>' +
          '<div style="display:flex;flex-wrap:wrap;gap:0.35rem;margin-bottom:0.45rem;">' + epBtns + ' &nbsp;|&nbsp; ' + dirBtns + '</div>' +
          '<div class="data-table-wrap" id="v070-pair-table"><table class="data-table"><thead><tr>' +
          '<th>Pair (Seeds)</th><th>P50 (N / S / R / W)</th><th>UL_S (N / S / R / W)</th><th>P70 (N / W)</th><th>E (N / W)</th><th>ΔW (P50−UL_S)</th>' +
          '</tr></thead><tbody>' + pairRows + '</tbody></table></div>';
      } else if (state.v070View === 'block23') {
        const b2 = v7.q51_block2, b3 = v7.q51_block3;
        if (!b2 || !b3) {
          viewHtml = '<p class="muted">' + (isEn ? 'Block II/III data pending.' : '区块 II/III 数据尚未就绪。') + '</p>';
        } else {
          const r2 = b2.fullRankingAt5000.map(function (x, i) {
            return '<tr' + (x.qualified ? ' style="font-weight:700;background:rgba(42,127,98,0.08);"' : '') + '>' +
              '<td>#' + (i + 1) + ' ' + x.arm + (x.arm === b2.lockedChallenger ? ' ★' : '') + '</td>' +
              '<td class="tabular">' + fmtPct(x.N_mean) + '</td>' +
              '<td class="tabular">' + fmtPct(x.S_mean) + ' / ' + fmtPct(x.R_mean) + '</td>' +
              '<td class="tabular"><strong>' + fmtPct(x.W_mean) + '</strong></td>' +
              '<td class="tabular">' + x.anyDirWLeChanceOf20 + '/20 (' + x.totalDirsWLeChanceOf40 + '/40 dirs)</td>' +
              '<td class="tabular">' + x.extraStorageFloats + ' floats</td>' +
              '<td>' + (x.qualified ? 'QUALIFIED' : (x.isCandidate ? '—' : 'BASELINE')) + '</td>' +
              '</tr>';
          }).join('');
          const r3 = Object.keys(b3.byArmAt5000).map(function (a) {
            const s = b3.byArmAt5000[a];
            return '<tr><td><strong>' + a + '</strong></td><td class="tabular">' + fmtPct(s.N.mean) + ' ± ' + fmtPct(s.N.halfCi95) + '</td>' +
              '<td class="tabular">' + fmtPct(s.S.mean) + ' / ' + fmtPct(s.R.mean) + '</td>' +
              '<td class="tabular"><strong>' + fmtPct(s.W.mean) + ' ± ' + fmtPct(s.W.halfCi95) + '</strong></td>' +
              '<td class="tabular">' + s.pairMeanWLeChanceOf20 + '/20 (' + s.anyDirWLeChanceOf20 + '/20 any)</td></tr>';
          }).join('');
          const rep3 = b3.p50VsUlSReplication;
          const ce3 = b3.challengerConfirmation;
          viewHtml =
            '<div class="chart-img-frame"><img src="reports/charts/q51_bilateral_screening_confirm.svg" alt="Block II Screening and Block III Confirmation" /></div>' +
            '<p class="muted" style="font-size:0.83rem;margin:0.35rem 0;">' +
              (isEn
                ? ('Source: Block II runs/025 (39001/40001, fresh n=20) locked challenger=' + (b2.lockedChallenger || 'NONE') + ' -> Block III runs/026 (41001/42001, fresh n=20) mode=' + b3.block3Mode + ', verdict=' + b3.verdict + '. Independent P50−UL_S replication on Block III: N ' + fmtPp7(rep3.gate1_N_P50_minus_UL_S) + ', W ' + fmtPp7(rep3.gate2_W_P50_minus_UL_S) + ' (bothGates=' + rep3.bothGatesPassed + ', risk=' + rep3.riskPassed + ').' + (ce3 ? (' Challenger ' + ce3.challenger + ' − P50: N ' + fmtPp7(ce3.vsP50.N_diff) + ', W ' + fmtPp7(ce3.vsP50.W_diff) + ' -> ' + ce3.verdict + '.') : ''))
                : ('数据来源：区块 II runs/025（39001/40001，全新 n=20）锁定挑战者=' + (b2.lockedChallenger || '无合格候选') + ' -> 区块 III runs/026（41001/42001，全新 n=20）模式=' + b3.block3Mode + '，结论=' + b3.verdict + '。区块 III 独立重复 P50−UL_S：N ' + fmtPp7(rep3.gate1_N_P50_minus_UL_S) + '，W ' + fmtPp7(rep3.gate2_W_P50_minus_UL_S) + '（双门=' + rep3.bothGatesPassed + '，风险=' + rep3.riskPassed + '）。' + (ce3 ? (' 挑战者 ' + ce3.challenger + ' − P50：N ' + fmtPp7(ce3.vsP50.N_diff) + '，W ' + fmtPp7(ce3.vsP50.W_diff) + ' -> ' + ce3.verdict + '。') : ''))) +
            '</p>' +
            '<h4 style="margin:0.65rem 0 0.3rem;font-size:0.9rem;">' + (isEn ? 'Block II · 11-Arm Screening Ranking (runs/025 @ 5,000 Ep)' : '区块 II · 11 组探索排名（runs/025，5,000 回合）') + '</h4>' +
            '<div class="data-table-wrap"><table class="data-table"><thead><tr><th>Rank & Arm</th><th>N @5k</th><th>S / R @5k</th><th>W @5k</th><th>Low-Score Risk</th><th>Extra Storage</th><th>Status</th></tr></thead><tbody>' + r2 + '</tbody></table></div>' +
            '<h4 style="margin:0.75rem 0 0.3rem;font-size:0.9rem;">' + (isEn ? 'Block III · Independent Confirmation (runs/026 @ 5,000 Ep)' : '区块 III · 独立样本确认（runs/026，5,000 回合）') + '</h4>' +
            '<div class="data-table-wrap"><table class="data-table"><thead><tr><th>Arm</th><th>N @5k</th><th>S / R @5k</th><th>W @5k</th><th>W≤12.5% Risk</th></tr></thead><tbody>' + r3 + '</tbody></table></div>';
        }
      } else if (state.v070View === 'block4') {
        const q52 = v7.q52_block4;
        if (!q52) {
          viewHtml = '<p class="muted">' + (isEn ? 'Block IV data pending.' : '区块 IV 数据尚未就绪。') + '</p>';
        } else {
          const p1Rows = [];
          ['UL_S', 'UL_R'].forEach(function (u) {
            ['streamA', 'streamB'].forEach(function (sn) {
              const obj = q52.part1_returnProbe[u][sn];
              const bm = obj.byMode;
              const rfA = obj.contrasts.reshrink_minus_fresh_auc500;
              const rfE = obj.contrasts.reshrink_minus_fresh_ep2000;
              p1Rows.push(
                '<tr><td><strong>' + u + ' · ' + sn + '</strong></td>' +
                '<td class="tabular">' + fmtPct(bm.continue.ep2000.mean) + ' (' + bm.continue.nonReachersDirsOf40 + '/40 &lt;80%)</td>' +
                '<td class="tabular">' + fmtPct(bm.reshrink.ep2000.mean) + ' (AUC ' + fmtPct(bm.reshrink.aucFirst500.mean) + ')</td>' +
                '<td class="tabular">' + fmtPct(bm.fresh.ep2000.mean) + ' (AUC ' + fmtPct(bm.fresh.aucFirst500.mean) + ')</td>' +
                '<td class="tabular"><strong>AUC ' + fmtPp7(rfA) + ' | 2k ' + fmtPp7(rfE) + '</strong></td>' +
                '<td class="tabular">' + fmtPct(bm.backup.ep2000.mean) + ' (64 floats)</td>' +
                '<td>' + obj.interpretation + '</td></tr>'
              );
            });
          });
          const p3 = q52.part3_threeCycleSwitch;
          const p3Rows = p3 ? Object.keys(p3.byArm).map(function (a) {
            const s = p3.byArm[a];
            return '<tr><td><strong>' + a + '</strong></td><td>' + s.mechanismCategory + ' (' + s.extraStorageFloats + 'f)</td>' +
              '<td class="tabular">' + fmtPct(s.meanCycleEndNewN.mean) + '</td>' +
              '<td class="tabular">' + fmtPct(s.meanCycleEndOldW.mean) + '</td>' +
              '<td class="tabular">' + fmtPct(s.meanSwitchBackInstantBoth.mean) + '</td>' +
              '<td class="tabular">' + fmtPct(s.worstSegmentNewN.mean) + ' / ' + fmtPct(s.worstSegmentOldW.mean) + '</td></tr>';
          }).join('') : '';
          viewHtml =
            '<div class="chart-img-frame"><img src="reports/charts/q52_return_and_3cycle.svg" alt="Block IV Return Mechanism and Three-Cycle Switching" /></div>' +
            '<p class="muted" style="font-size:0.83rem;margin:0.35rem 0;">' +
              (isEn ? 'Source: Block IV (runs/027 & runs/028 share seed block 43001/44001, n=20; NOT separate independent seed blocks). Separates zero-shot retention, training-driven relearning, and snapshot backup restore (extra storage disclosed).' : '数据来源：区块 IV（runs/027 与 runs/028 同源分支自 43001/44001，n=20，不重复计为独立样本）。严格区分无需训练即用、训练后重学与快照恢复（额外存储单列）。') +
            '</p>' +
            '<h4 style="margin:0.65rem 0 0.3rem;font-size:0.9rem;">' + (isEn ? 'Part 1 · Relearning vs Memory Recovery Probe (UL_S & UL_R, 2 RNG Streams)' : '第一部分 · 重学与记忆恢复辨别（UL_S 与 UL_R，双随机流）') + '</h4>' +
            '<div class="data-table-wrap"><table class="data-table"><thead><tr><th>Base · Stream</th><th>Continue @2k</th><th>Reshrink @2k</th><th>Fresh Random @2k</th><th>Reshrink − Fresh</th><th>Backup Ref</th><th>Verdict</th></tr></thead><tbody>' + p1Rows.join('') + '</tbody></table></div>' +
            '<h4 style="margin:0.75rem 0 0.3rem;font-size:0.9rem;">' + (isEn ? 'Part 3 · 3-Cycle Repeated Switching (runs/028, 3 × [1k+1k Ret + 2k New])' : '第三部分 · 三轮旧↔新反复切换（runs/028，3 × [1k+1k 回访 + 2k 新搭档]）') + '</h4>' +
            '<div class="data-table-wrap"><table class="data-table"><thead><tr><th>Arm</th><th>Category (Extra Storage)</th><th>Cycle-End N</th><th>Cycle-End Old W</th><th>Switch Instant Both</th><th>Worst Seg N / Old W</th></tr></thead><tbody>' + p3Rows + '</tbody></table></div>';
        }
      } else if (state.v070View === 'discovery') {
        const ex = v7.exploratory || {};
        const y11 = ex.y11_gradientBifurcation;
        const y13b = ex.y13b_norm1000Lr10Confirm;
        const y13c = ex.y13c_stressTest;
        const y7b = ex.y7b_lrHorizon;
        const y8 = ex.y8_phaseDiagram;
        if (!y11 || !y13b) {
          viewHtml = '<p class="muted">' + (isEn ? 'Deep mechanism discovery studies (Y6–Y13c) pending.' : '深度机制探索（Y6–Y13c）数据尚未就绪。') + '</p>';
        } else {
          const y13bRows = ['UL_S', 'UL_S_LR10', 'P50', 'P50_LR10', 'P50_NORM_1000_LR10'].map(function (a) {
            const s = y13b.byArmAt5000[a];
            const r = s.lowScoreRisk;
            const hi = a === 'P50_NORM_1000_LR10' ? ' style="font-weight:700;background:rgba(42,127,98,0.08);"' : '';
            return '<tr' + hi + '><td><strong>' + a + '</strong></td>' +
              '<td class="tabular">' + fmtPct(s.N.mean) + ' ± ' + fmtPct(s.N.halfCi95) + '</td>' +
              '<td class="tabular">' + fmtPct(s.S.mean) + ' / ' + fmtPct(s.R.mean) + '</td>' +
              '<td class="tabular"><strong>' + fmtPct(s.W.mean) + ' ± ' + fmtPct(s.W.halfCi95) + '</strong></td>' +
              '<td class="tabular">' + r.dirsWLe125Of80 + '/80 (' + r.anyDirWLe125Of40 + '/40 pairs)</td>' +
              '<td class="tabular">' + r.collDirsOf80 + '/80</td></tr>';
          }).join('');
          const cp50 = y13b.pairedContrasts.P50_NORM_1000_LR10_minus_P50;
          const cp10 = y13b.pairedContrasts.P50_NORM_1000_LR10_minus_P50_LR10;
          const culs = y13b.pairedContrasts.P50_NORM_1000_LR10_minus_UL_S;
          const culs10 = y13b.pairedContrasts.P50_NORM_1000_LR10_minus_UL_S_LR10;

          let stressRows = '';
          if (y13c) {
            const c3 = y13c.threeCycle_k8p0.byArm;
            const n2 = y13c.noise02_k8.byArm;
            const k4 = y13c.cap_k4p0.byArm;
            stressRows =
              '<tr><td>3-Cycle K=8 p=0 (044)</td><td class="tabular">' + fmtPct(c3.P50.meanEndN.mean) + ' / ' + fmtPct(c3.P50.worstOldW.mean) + '</td><td class="tabular"><strong>' + fmtPct(c3.P50_NORM_1000_LR10.meanEndN.mean) + ' / ' + fmtPct(c3.P50_NORM_1000_LR10.worstOldW.mean) + '</strong></td><td class="tabular">' + fmtPp7(y13c.threeCycle_k8p0.cand_minus_P50.meanEndN) + ' / ' + fmtPp7(y13c.threeCycle_k8p0.cand_minus_P50.worstOldW) + '</td></tr>' +
              '<tr><td>Noise K=8 p=0.2 (ceil 80%)</td><td class="tabular">' + fmtPct(n2.P50.N.mean) + ' / ' + fmtPct(n2.P50.W.mean) + ' (' + n2.P50.dirsLe125Of40 + '/40)</td><td class="tabular"><strong>' + fmtPct(n2.P50_NORM_1000_LR10.N.mean) + ' / ' + fmtPct(n2.P50_NORM_1000_LR10.W.mean) + ' (' + n2.P50_NORM_1000_LR10.dirsLe125Of40 + '/40)</strong></td><td class="tabular"><strong>' + fmtPp7(y13c.noise02_k8.cand_minus_P50.N) + '</strong> / ' + fmtPp7(y13c.noise02_k8.cand_minus_P50.W) + '</td></tr>' +
              '<tr><td>Bottleneck K=4 p=0 (ceil 50%)</td><td class="tabular">' + fmtPct(k4.P50.N.mean) + ' / ' + fmtPct(k4.P50.W.mean) + ' (' + k4.P50.dirsLe125Of40 + '/40)</td><td class="tabular"><strong>' + fmtPct(k4.P50_NORM_1000_LR10.N.mean) + ' / ' + fmtPct(k4.P50_NORM_1000_LR10.W.mean) + ' (' + k4.P50_NORM_1000_LR10.dirsLe125Of40 + '/40)</strong></td><td class="tabular"><strong>' + fmtPp7(y13c.cap_k4p0.cand_minus_P50.N) + '</strong> / ' + fmtPp7(y13c.cap_k4p0.cand_minus_P50.W) + '</td></tr>';
          }

          const bullets = [];
          const h2 = y11.partB_causalHop2NormMatch;
          const h2Delta = fmtPp7(h2.contrasts.NORM_MATCH_minus_RAW_W_B1vsC);
          bullets.push(isEn
            ? '<li><strong>Y11 · Three teams (runs/039).</strong> The change in W after the second switch was ' + h2Delta + '. Matching used the other agent’s norm. Training draws differed across methods, so the effect of matching alone is uncertain.</li>'
            : '<li><strong>Y11 · 三队连续换人（runs/039）</strong> 第二次换人时，匹配范数组与对照的 W 差为 ' + h2Delta + '。匹配时需要另一方的范数，各组训练随机序列也不同，尚不能单独确定匹配带来的收益。</li>');
          if (y7b) {
            const p15 = y7b.at15000.byArm.P50, u15 = y7b.at15000.byArm.UL_S;
            bullets.push('<li><strong>Y7b · 15,000 ' + (isEn ? 'episodes' : '回合') +
              ' (runs/035)</strong> P50 N ' + fmtPct(p15.N.mean) + ', W ' + fmtPct(p15.W.mean) +
              ' · UL_S N ' + fmtPct(u15.N.mean) + ', W ' + fmtPct(u15.W.mean) + '.</li>');
          }
          if (y8) {
            const k2 = y8.regimes.k2_p0.byArmAt5000, p1 = y8.regimes.k8_p01.byArmAt5000;
            bullets.push('<li><strong>Y8 · K=2 / p=0.1 (runs/036)</strong> ' +
              (isEn ? 'Two of 20 pairs reused pilot seeds. Descriptive P50 scores (N / W)' : '20 对中有两对复用了试跑种子。下列为 P50 的描述性均值（N / W）') +
              ' · K=2, p=0 ' + fmtPct(k2.P50.N.mean) + ' / ' + fmtPct(k2.P50.W.mean) +
              ' · K=8, p=0.1 ' + fmtPct(p1.P50.N.mean) + ' / ' + fmtPct(p1.P50.W.mean) + '.</li>');
          }
          const accepted = cp10.N.ci95Low > -0.01 && cp10.W.ci95Low > 0.02;
          const consistent = y13b.gates && Number.isFinite(cp10.N.ci95Low) && Number.isFinite(cp10.W.ci95Low) &&
            y13b.gates.vs_P50_LR10_W_superiority_gt_2pp === (cp10.W.ci95Low > 0.02) &&
            y13b.gates.vs_P50_LR10_N_nonInferior_gt_neg1pp === (cp10.N.ci95Low > -0.01);
          const title = !consistent ? (isEn ? 'Inconsistent evidence' : '判据与数据矛盾') :
            (accepted ? (isEn ? 'Both thresholds passed' : '两项均通过') : (isEn ? 'Thresholds not both met' : '未同时过关'));
          viewHtml =
            '<div class="batch-banner" id="v7-matched" style="background:#fff6e6;border-left:4px solid #b97516;color:#18212B;margin-bottom:0.65rem;">' +
            '<strong>Y13b · runs/043 · ' + (isEn ? 'Matched learning rate 10' : '双方学习率同为 10') + ' · ' + title + '</strong><br>' +
            'P50_NORM_1000_LR10 − P50_LR10 · N ' + fmtPp7(cp10.N) + ' · W <strong>' + fmtPp7(cp10.W) + '</strong>' +
            '<br>' + (isEn ? 'The 95% lower bounds must exceed −1 pp for N and +2 pp for W. W improved in ' : '要求 95% 区间下限超过 N −1、W +2 个百分点。W 提升的样本有 ') +
            cp10.W.posCount + '/' + cp10.W.n + (isEn ? ' pairs.' : ' 对。') +
            '<br>' + (isEn ? 'Other comparisons' : '其余对照') + ' · P50 (lr 8) N ' + fmtPp7(cp50.N) + ', W ' + fmtPp7(cp50.W) +
            ' · UL_S N ' + fmtPp7(culs.N) + ', W ' + fmtPp7(culs.W) +
            ' · UL_S_LR10 N ' + fmtPp7(culs10.N) + ', W ' + fmtPp7(culs10.W) +
            '<br>' + (isEn ? 'Each agent retains one local norm. No access to partner weights.' : '每方仅额外记录自身的一个范数，不能读取搭档权重。') +
            '</div>' +
            '<div class="chart-img-frame"><img src="reports/charts/v070_y11_y13_discovery.svg" alt="' + (isEn ? 'Y11 switching and Y13b paired controls' : 'Y11 连续换人与 Y13b 配对对照') + '" /></div>' +
            '<h4 style="margin:0.65rem 0 0.3rem;font-size:0.9rem;">' + (isEn ? 'Y13b · Matched controls (runs/043, n=40 unseen pairs / 80 dirs, raw-logits max|err|=' + y13b.rawLogitsMaxAbsError.toExponential(1) + ')' : 'Y13b · 同学习率对照（runs/043，全新 n=40 对 / 80 方向，原始 logits 复算误差 ' + y13b.rawLogitsMaxAbsError.toExponential(1) + '）') + '</h4>' +
            '<div class="data-table-wrap"><table class="data-table"><thead><tr><th>Arm</th><th>N @5k</th><th>S / R @5k</th><th>W @5k</th><th>Low-Score Risk (≤12.5%)</th><th>7/8 Collisions</th></tr></thead><tbody>' + y13bRows + '</tbody></table></div>' +
            (stressRows ? ('<h4 style="margin:0.75rem 0 0.3rem;font-size:0.9rem;">' + (isEn ? 'Y13c · Boundary checks with different learning rates (runs/044, n=20 unseen pairs)' : 'Y13c · 学习率不同的边界测试（runs/044，全新 n=20 对）') + '</h4><div class="data-table-wrap"><table class="data-table"><thead><tr><th>Regime</th><th>P50 (N / W)</th><th>P50_NORM_1000_LR10 (N / W)</th><th>Paired Δ (N / W)</th></tr></thead><tbody>' + stressRows + '</tbody></table></div>') : '') +
            '<h4 style="margin:0.75rem 0 0.3rem;font-size:0.9rem;">' + (isEn ? 'Exploratory results (Y6–Y11)' : '探索结果（Y6–Y11）') + '</h4>' +
            '<ul style="font-size:0.83rem;margin:0.2rem 0 0.4rem 1.2rem;line-height:1.5;">' + bullets.join('') + '</ul>';
        }
      } else {
        const q53 = v7.q53_boundaries, ex = v7.exploratory || {};
        if (!q53) {
          viewHtml = '<p class="muted">' + (isEn ? 'Boundary studies pending.' : '边界研究数据尚未就绪。') + '</p>';
        } else {
          const mkB = function (blk, label) {
            return Object.keys(blk.byArmAt5000).map(function (a) {
              const s = blk.byArmAt5000[a];
              return '<tr><td>' + label + '</td><td><strong>' + a + '</strong></td>' +
                '<td class="tabular">' + fmtPct(blk.theoreticalCeiling, 0) + '</td>' +
                '<td class="tabular">' + fmtPct(s.N.mean) + ' (' + fmtPct(s.N_relToCeiling) + ' ceil)</td>' +
                '<td class="tabular">' + fmtPct(s.M.mean) + '</td>' +
                '<td class="tabular"><strong>' + fmtPct(s.W.mean) + '</strong> (' + fmtPct(s.W_relToCeiling) + ' ceil)</td>' +
                '<td class="tabular">' + s.totalDirsWLeChanceOf40 + '/40</td></tr>';
            }).join('');
          };
          const bRows = mkB(q53.block5_k4_p0, 'Block V · K=4, p=0 (029)') + mkB(q53.block6_k8_p02, 'Block VI · K=8, p=0.2 (030)');
          const yBullets = [];
          if (ex.y1_recodingFrontier) {
            const fr = ex.y1_recodingFrontier.informedOfflineBijectionFrontierK8;
            const p50y1 = ex.y1_recodingFrontier.byArmAt5000.P50.actualVsFrontier;
            const ulsy1 = ex.y1_recodingFrontier.byArmAt5000.UL_S.actualVsFrontier;
            yBullets.push('<li><strong>Y1 (8! DP Frontier & Recoding):</strong> Offline informed max W=' + fmtPct(fr.maxW.mean) + ', max M=' + fmtPct(fr.maxM.mean) + ' (K=4 brute-force 100/100 exact); P50 reaches W_greedy=' + fmtPct(p50y1.W_greedy.mean) + ' (' + fmtPct(p50y1.wCaptureRatioOfFrontier) + ' of frontier) vs UL_S ' + fmtPct(ulsy1.W_greedy.mean) + ' (' + fmtPct(ulsy1.wCaptureRatioOfFrontier) + ').</li>');
          }
          if (ex.y3_oldRehearsal && ex.y3_oldRehearsal.byArm) {
            const r5 = ex.y3_oldRehearsal.byArm.P50_reh5_interleaved;
            const r10 = ex.y3_oldRehearsal.byArm.P50_reh10_interleaved;
            const c5 = ex.y3_oldRehearsal.byArm.P50_ctrl_5000;
            yBullets.push('<li><strong>Y3 (Exploratory 5%/10% Old-Partner Rehearsal, runs/031, extra-access disclosed):</strong> Zero-access P50 ctrl N=' + fmtPct(c5.N.mean) + '/W=' + fmtPct(c5.W.mean) + ' vs 5% interleaved N=' + fmtPct(r5.N.mean) + '/W=' + fmtPct(r5.W.mean) + ' vs 10% interleaved N=' + fmtPct(r10.N.mean) + '/W=' + fmtPct(r10.W.mean) + '.</li>');
          }
          if (ex.y5_externalAudit) {
            yBullets.push('<li><strong>Y5 (External Standalone Reader & Edge Audit):</strong> allPassed=' + ex.y5_externalAudit.allPassed + ', Block I max|err|=' + ex.y5_externalAudit.minimalReaderBlock1_clean.maxAbsError.toExponential(1) + ', Block VI (p=0.2) max|err|=' + ex.y5_externalAudit.minimalReaderBlock6_noise02.maxAbsError.toExponential(1) + '.</li>');
          }
          viewHtml =
            (ex.y1_recodingFrontier ? '<div class="chart-img-frame"><img src="reports/charts/q53_boundaries_and_frontier.svg" alt="Capacity and Noise Boundaries Alongside Eight-Factorial Frontier" /></div>' : '') +
            '<p class="muted" style="font-size:0.83rem;margin:0.35rem 0;">' +
              (isEn ? 'Boundary studies reported strictly separately from K=8 p=0 confirmation. K=4 exact single-symbol ceiling is 50%; K=8 p=0.2 exact ceiling is 80%; chaos p=(K−1)/K verified exact 12.50%.' : '边界研究与主条件严格分列。K=4 单符号上限严格为 50%，K=8 p=0.2 理论上限严格为 80%，混沌边界 p=(K−1)/K 精确验证 12.50%。') +
            '</p>' +
            '<div class="data-table-wrap"><table class="data-table"><thead><tr><th>Boundary Block</th><th>Arm</th><th>Ceiling</th><th>N @5k (% Ceil)</th><th>M @5k</th><th>W @5k (% Ceil)</th><th>Dirs ≤12.5%</th></tr></thead><tbody>' + bRows + '</tbody></table></div>' +
            (yBullets.length ? ('<h4 style="margin:0.75rem 0 0.3rem;font-size:0.9rem;">' + (isEn ? 'Exploratory Extensions Y1–Y5 (Strictly Separate From Confirmatory Verdicts)' : '探索性扩展 Y1–Y5（与正式确认结论严格分列）') + '</h4><ul style="font-size:0.83rem;margin:0.2rem 0 0.4rem 1.2rem;line-height:1.5;">' + yBullets.join('') + '</ul>') : '');
        }
      }

      body.innerHTML =
        '<div id="v070-headline-banner" class="batch-banner" style="' + bannerCss + '">' +
          '<strong>' + (isEn ? 'Q50 Block I Confirmatory Verdict (runs/024, fresh n=20, 37001/38001): ' : 'Q50 区块 I 正式确认结论（runs/024，全新 n=20，37001/38001）：') + '</strong>' +
          'P50 − UL_S @5k: N ' + fmtPp7(g1) + ' ' + fmtCi7(g1) + ' (' + (q50.dualGatesAt5000.gate1Passed ? 'PASS' : 'FAIL') + '), ' +
          'W ' + fmtPp7(g2) + ' ' + fmtCi7(g2) + ' (' + (q50.dualGatesAt5000.gate2Passed ? 'PASS' : 'FAIL') + ') → <strong>' + q50.verdict + '</strong> | ' +
          (isEn ? 'Low-score risk: ' : '低分风险检查：') + 'P50 pair-mean≤12.5%=' + rk.P50_pairMeanWLeChanceOf20 + '/20, any-dir=' + rk.P50_anyDirWLeChanceOf20 + '/20 vs UL_S ' + rk.UL_S_anyDirWLeChanceOf20 + '/20 → <strong>' + q50.riskCheckBadge + '</strong>.' +
        '</div>' +
        '<div style="display:flex;flex-wrap:wrap;gap:0.4rem;margin-bottom:0.65rem;">' + viewBtns + '</div>' +
        viewHtml;

      body.querySelectorAll('.v070-view-btn').forEach(function (btn) {
        btn.addEventListener('click', function () {
          state.v070View = btn.getAttribute('data-v7view');
          renderBatchPanel();
        });
      });
      body.querySelectorAll('.v070-ep-btn').forEach(function (btn) {
        btn.addEventListener('click', function () {
          state.v070Ep = Number(btn.getAttribute('data-v7ep'));
          renderBatchPanel();
        });
      });
      body.querySelectorAll('.v070-dir-btn').forEach(function (btn) {
        btn.addEventListener('click', function () {
          state.v070Dir = btn.getAttribute('data-v7dir');
          renderBatchPanel();
        });
      });
      body.querySelectorAll('.v070-wmet-btn').forEach(function (btn) {
        btn.addEventListener('click', function () {
          state.v070WeightMetric = btn.getAttribute('data-v7wm');
          renderBatchPanel();
        });
      });
      const wSlider = $('v070-weight-slider');
      if (wSlider) {
        wSlider.addEventListener('input', function (ev) {
          state.v070WeightIdx = Number(ev.target.value);
          renderBatchPanel();
        });
      }
      return;
    }

    if (tab === 'pop') {
      const pop = exp.population;
      if (!pop || !pop.byK) {
        body.innerHTML = '<p class="muted">Population experiment results not loaded yet.</p>';
        return;
      }
      let rows = '';
      ['4', '8'].forEach(function (k) {
        const kd = pop.byK[k];
        if (!kd) return;
        ['fixed', 'rotating'].forEach(function (mode) {
          const md = kd[mode];
          if (!md) return;
          rows +=
            '<tr>' +
            '<td>K=' + k + ' · ' + (mode === 'fixed' ? (state.lang === 'en' ? 'Fixed Pairs' : '固定搭档') : (state.lang === 'en' ? 'Rotating 3×3' : '轮换群体 3×3')) + ' (n=' + md.seenWithin.n + ')</td>' +
            '<td>' + md.episodesPerAgent + '</td>' +
            '<td>' + fmtPct(md.seenWithin.mean) + ' ± ' + fmtPct(md.seenWithin.halfCi95) + '</td>' +
            '<td>' + fmtPct(md.heldOutWithin.mean) + ' ± ' + fmtPct(md.heldOutWithin.halfCi95) + '</td>' +
            '<td>' + fmtPct(md.crossPopulation.mean) + ' ± ' + fmtPct(md.crossPopulation.halfCi95) + '</td>' +
            '</tr>';
        });
      });
      body.innerHTML =
        '<div class="chart-img-frame"><img src="reports/charts/population_comparison.svg" alt="Fixed Pairs and Rotating Community Generalization at K = 8" /></div>' +
        '<div class="data-table-wrap"><table class="data-table"><thead><tr>' +
        '<th>' + (state.lang === 'en' ? 'Condition (Unit: Independent Group Pair)' : '实验组（按独立群体对统计）') + '</th>' +
        '<th>' + (state.lang === 'en' ? 'Ep / Agent' : '每人回合') + '</th>' +
        '<th>' + (state.lang === 'en' ? 'Seen Within' : '群内曾共同训练') + '</th>' +
        '<th>' + (state.lang === 'en' ? 'Held-Out Within' : '群内留出新组合') + '</th>' +
        '<th>' + (state.lang === 'en' ? 'Cross-Community' : '跨独立群体') + '</th>' +
        '</tr></thead><tbody>' + rows + '</tbody></table></div>';
      return;
    }

    if (tab === 'noise') {
      const ns = exp.noise;
      if (!ns || !ns.byK || !ns.byK['8']) {
        body.innerHTML = '<p class="muted">Channel noise experiment results not loaded yet.</p>';
        return;
      }
      let rows = '';
      ns.byK['8'].forEach(function (lv) {
        const pLbl = lv.isChaosBound ? '7/8 (0.875)' : lv.noiseP.toFixed(2);
        rows +=
          '<tr>' +
          '<td>p = ' + pLbl + '</td>' +
          '<td>' + fmtPct(lv.cleanTrain_testP_own.mean) + ' ± ' + fmtPct(lv.cleanTrain_testP_own.halfCi95) + '</td>' +
          '<td>' + fmtPct(lv.noiseTrain_testP_own.mean) + ' ± ' + fmtPct(lv.noiseTrain_testP_own.halfCi95) + '</td>' +
          '<td>' + fmtPct(lv.noiseTrain_test0_own.mean) + ' ± ' + fmtPct(lv.noiseTrain_test0_own.halfCi95) + '</td>' +
          '</tr>';
      });
      body.innerHTML =
        '<div class="chart-img-frame"><img src="reports/charts/channel_noise.svg" alt="Channel Noise Impact at K = 8" /></div>' +
        '<div class="data-table-wrap"><table class="data-table"><thead><tr>' +
        '<th>' + (state.lang === 'en' ? 'Noise p (K=8)' : '噪声概率 p (K=8)') + '</th>' +
        '<th>' + (state.lang === 'en' ? 'Clean-Trained, Test p' : '无噪训练·测噪 p') + '</th>' +
        '<th>' + (state.lang === 'en' ? 'Noise-Trained, Test p' : '有噪训练·测噪 p') + '</th>' +
        '<th>' + (state.lang === 'en' ? 'Noise-Trained, Test 0' : '有噪训练·测无噪') + '</th>' +
        '</tr></thead><tbody>' + rows + '</tbody></table></div>';
      return;
    }

    // Tab 5: Recoverable Browser Mini-Batch Experiment Mode (works without Node or Python)
    renderBrowserBatchTab(body);
  }

  function loadBrowserBatchStore() {
    if (state.browserBatchMemStore && typeof state.browserBatchMemStore.items === 'object') {
      return state.browserBatchMemStore;
    }
    try {
      const raw = root.localStorage.getItem(BATCH_STORAGE_KEY);
      const parsed = raw ? JSON.parse(raw) : { items: {} };
      if (parsed && typeof parsed.items === 'object' && parsed.items !== null) {
        state.browserBatchMemStore = parsed;
        return state.browserBatchMemStore;
      }
    } catch (_) {
      state.browserBatchStorageMode = 'memory';
    }
    state.browserBatchMemStore = { items: {} };
    return state.browserBatchMemStore;
  }

  function saveBrowserBatchStore(store) {
    state.browserBatchMemStore = { items: Object.assign({}, store.items) };
    try {
      root.localStorage.setItem(BATCH_STORAGE_KEY, JSON.stringify(state.browserBatchMemStore));
    } catch (_) {
      state.browserBatchStorageMode = 'memory';
    }
  }

  const BROWSER_BATCH_PLAN = [
    { K: 2, idx: 0, sA: 9101, sB: 9201 },
    { K: 2, idx: 1, sA: 9111, sB: 9211 },
    { K: 4, idx: 0, sA: 9101, sB: 9201 },
    { K: 4, idx: 1, sA: 9111, sB: 9211 },
    { K: 8, idx: 0, sA: 9101, sB: 9201 },
    { K: 8, idx: 1, sA: 9111, sB: 9211 }
  ];

  function renderBrowserBatchTab(body) {
    const store = loadBrowserBatchStore();
    const doneCount = Object.keys(store.items).length;
    let rows = '';
    BROWSER_BATCH_PLAN.forEach(function (job) {
      const key = 'K' + job.K + '_p' + job.idx;
      const r = store.items[key];
      rows +=
        '<tr>' +
        '<td>K=' + job.K + ' · Seed ' + job.sA + '/' + job.sB + '</td>' +
        '<td>' + (r ? fmtPct(r.ownMean) : '—') + '</td>' +
        '<td>' + (r ? fmtPct(r.crossMean) : '—') + '</td>' +
        '<td>' + (r ? (r.activeMean.toFixed(1) + '/' + job.K) : (state.lang === 'en' ? 'Pending' : '待运行')) + '</td>' +
        '</tr>';
    });

    const memNoticeHtml = state.browserBatchStorageMode === 'memory'
      ? '<div class="toast toast-err" style="margin-bottom:0.65rem;" role="status">' + tr('bbMemoryNotice') + '</div>'
      : '';

    body.innerHTML =
      '<p class="muted" style="margin-top:0;">' + tr('bbDesc') + '</p>' +
      memNoticeHtml +
      '<div class="action-group" style="margin-bottom:0.75rem;">' +
        '<button type="button" class="btn btn-sm btn-primary" id="btn-bb-start"' + (state.browserBatchRunning || doneCount >= BROWSER_BATCH_PLAN.length ? ' disabled' : '') + '>' + tr('bbStart') + '</button>' +
        '<button type="button" class="btn btn-sm" id="btn-bb-pause"' + (!state.browserBatchRunning ? ' disabled' : '') + '>' + tr('bbPause') + '</button>' +
        '<button type="button" class="btn btn-sm" id="btn-bb-clear">' + tr('bbClear') + '</button>' +
        '<span class="badge badge-neutral tabular">' + doneCount + ' / ' + BROWSER_BATCH_PLAN.length + '</span>' +
      '</div>' +
      '<div class="data-table-wrap"><table class="data-table"><thead><tr>' +
      '<th>' + (state.lang === 'en' ? 'Seed Pair (10,000 ep)' : '独立种子组（10,000 回合）') + '</th>' +
      '<th>' + (state.lang === 'en' ? 'Own Partner' : '原搭档') + '</th>' +
      '<th>' + (state.lang === 'en' ? 'Cross-Team' : '跨队交换') + '</th>' +
      '<th>' + (state.lang === 'en' ? 'Active Symbols' : '活跃符号') + '</th>' +
      '</tr></thead><tbody>' + rows + '</tbody></table></div>';

    $('btn-bb-start').addEventListener('click', startBrowserBatch);
    $('btn-bb-pause').addEventListener('click', function () {
      stopBrowserBatch();
      renderBatchPanel();
    });
    $('btn-bb-clear').addEventListener('click', function () {
      stopBrowserBatch();
      state.browserBatchRunsExecuted = 0;
      state.browserBatchStorageMode = 'localStorage';
      saveBrowserBatchStore({ items: {} });
      renderBatchPanel();
    });
  }

  function startBrowserBatch() {
    if (state.browserBatchRunning) return;
    stopAllCompute(); // Mutual exclusion with live training
    state.browserBatchRunning = true;
    renderAll();

    function runNextJob() {
      state.browserBatchTimer = null;
      if (!state.browserBatchRunning) return;
      const store = loadBrowserBatchStore();
      const next = BROWSER_BATCH_PLAN.find(function (job) {
        return !store.items['K' + job.K + '_p' + job.idx];
      });
      if (!next) {
        state.browserBatchRunning = false;
        renderBatchPanel();
        return;
      }

      const cfg = SL.mergeConfig({ K: next.K });
      const teamA = SL.createPairState(next.sA, 'A', cfg);
      const teamB = SL.createPairState(next.sB, 'B', cfg);
      const targetBatches = 400; // 10,000 episodes
      let doneB = 0;

      function chunk() {
        state.browserBatchTimer = null;
        if (!state.browserBatchRunning) return;
        const t0 = performance.now();
        while (doneB < targetBatches && performance.now() - t0 < 14) {
          SL.trainBatch(teamA, cfg);
          SL.trainBatch(teamB, cfg);
          doneB++;
        }
        if (doneB < targetBatches) {
          state.browserBatchTimer = setTimeout(chunk, 0);
          return;
        }
        const cross = SL.computeCrossTeamMatrix(teamA, teamB, 0);
        const dA = SL.computeProtocolDiagnostics(SL.softmaxMatrix(teamA.sender.logits), SL.softmaxMatrix(teamA.receiver.logits), 0);
        const dB = SL.computeProtocolDiagnostics(SL.softmaxMatrix(teamB.sender.logits), SL.softmaxMatrix(teamB.receiver.logits), 0);
        const freshStore = loadBrowserBatchStore();
        freshStore.items['K' + next.K + '_p' + next.idx] = {
          ownMean: cross.ownMean,
          crossMean: cross.crossMean,
          activeMean: 0.5 * (dA.activeSymbols + dB.activeSymbols)
        };
        state.browserBatchRunsExecuted += 1;
        saveBrowserBatchStore(freshStore);
        renderBatchPanel();
        state.browserBatchTimer = setTimeout(runNextJob, 10);
      }

      state.browserBatchTimer = setTimeout(chunk, 0);
    }

    runNextJob();
  }

  // ==================== Controls, JSON I/O & Modals ====================
  function syncControlsFromState() {
    $('ctrl-k').value = String(state.config.K);
    $('ctrl-seed-a').value = String(state.seedA);
    $('ctrl-seed-b').value = String(state.seedB);
    $('ctrl-speed').value = state.speed;
    const maxNoise = (state.config.K - 1) / state.config.K;
    const nSlider = $('ctrl-noise');
    nSlider.max = String(maxNoise);
    nSlider.value = String(Math.min(maxNoise, state.config.noiseP));
    $('ctrl-noise-val').textContent = state.config.noiseP.toFixed(3).replace(/0$/, '');
    $('ctrl-reduced-motion').checked = state.reducedMotion;
    document.body.classList.toggle('reduced-motion', state.reducedMotion);
  }

  function showToast(message, ok) {
    const el = $('json-toast');
    el.hidden = false;
    el.className = 'toast ' + (ok ? 'toast-ok' : 'toast-err');
    el.textContent = message;
  }

  function buildDownloadJSONString() {
    return SL.exportExperimentJSON({
      seedA: state.seedA,
      seedB: state.seedB,
      config: state.config,
      activePairing: state.activePairing,
      teamA: state.teamA,
      teamB: state.teamB,
      checkpoints: state.checkpoints,
      meta: Object.assign({}, state.snapshotMeta || {}, { sourceMode: state.sourceMode })
    });
  }

  function handleExportJSON() {
    try {
      const jsonStr = buildDownloadJSONString();
      const blob = new Blob([jsonStr], { type: 'application/json;charset=utf-8' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = 'signallab_K' + state.config.K + '_ep' + state.teamA.episodes + '.json';
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      setTimeout(function () { URL.revokeObjectURL(url); }, 1000);
      showToast(state.lang === 'en' ? 'Exported versioned JSON snapshot.' : '已导出版本化 JSON 快照。', true);
    } catch (err) {
      showToast(tr('importFailPrefix') + err.message, false);
    }
  }

  function handleImportJSONText(text) {
    // Parse and validate BEFORE mutating any live state so failures preserve state cleanly!
    try {
      const restored = SL.importExperimentJSON(text);
      stopAllCompute();
      exitGuessMode(true);
      clearReadaptState();
      state.viewCheckpointIdx = -1;
      state.viewCheckpointPinned = null;
      state.config = restored.config;
      state.seedA = restored.seedA;
      state.seedB = restored.seedB;
      state.teamA = restored.teamA;
      state.teamB = restored.teamB;
      state.activePairing = restored.activePairing;
      state.checkpoints = stampCheckpoints(restored.checkpoints || []);
      state.snapshotMeta = restored.meta ? Object.assign({}, restored.meta) : {};
      state.sourceMode = 'imported';
      state.selectedSymbol = 0;
      syncControlsFromState();
      syncResponsiveDetails();
      refreshSampledMatrixCache();
      sampleLiveBenchEpisode();
      renderAll();
      showToast(tr('importOk'), true);
      return true;
    } catch (err) {
      showToast(tr('importFailPrefix') + (err && err.message ? err.message : String(err)), false);
      return false;
    }
  }

  function renderHelpModal() {
    $('help-modal-title').textContent = tr('helpTitle');
    $('btn-help-close').textContent = tr('close');
    const paras = I18n.STRINGS[state.lang].helpBody || [];
    $('help-modal-body').innerHTML = paras.map(function (p) {
      return '<p>' + p + '</p>';
    }).join('');
  }

  function renderAll() {
    renderTopAndLabels();
    renderScreen1();
    renderCodebookSection();
    renderMatrixAndCurve();
    renderReplay();
    renderBatchPanel();
    renderHelpModal();
  }

  // ==================== Event Wiring ====================
  function wireEvents() {
    $('btn-lang').addEventListener('click', function () {
      state.lang = state.lang === 'zh' ? 'en' : 'zh';
      renderAll();
    });

    $('btn-help').addEventListener('click', function () {
      renderHelpModal();
      $('help-modal').hidden = false;
      $('btn-help-close').focus();
    });
    $('btn-help-close').addEventListener('click', function () {
      $('help-modal').hidden = true;
      $('btn-help').focus();
    });
    $('help-modal').addEventListener('click', function (ev) {
      if (ev.target === $('help-modal')) $('help-modal').hidden = true;
    });

    $('btn-start').addEventListener('click', startTraining);
    $('btn-pause').addEventListener('click', function () {
      stopAllCompute();
      renderAll();
    });
    $('btn-swap').addEventListener('click', toggleSwapPartner);
    $('btn-guess').addEventListener('click', function () {
      if (state.guessActive) exitGuessMode(false);
      else enterGuessMode();
    });
    $('btn-scratch').addEventListener('click', function () {
      const K = Number($('ctrl-k').value);
      const sA = parseSeedInput($('ctrl-seed-a'), 1001);
      const sB = parseSeedInput($('ctrl-seed-b'), 2001);
      const p = Math.min((K - 1) / K, Number($('ctrl-noise').value) || 0);
      resetFromScratch(K, sA, sB, p, true);
    });
    $('btn-readapt').addEventListener('click', function () {
      if (state.isReadapting) {
        stopAllCompute();
        renderAll();
      } else {
        startReadaptation();
      }
    });
    $('btn-step').addEventListener('click', function () {
      if (state.guessActive) return;
      sampleLiveBenchEpisode();
      renderScreen1();
    });

    $('pairing-pills').querySelectorAll('.pairing-pill').forEach(function (btn) {
      btn.addEventListener('click', function () {
        setPairing(btn.getAttribute('data-pairing'));
      });
    });

    // Guess panel controls
    $('btn-guess-action').addEventListener('click', advanceGuess);
    $('btn-guess-exit').addEventListener('click', function () { exitGuessMode(false); });
    $('btn-guess-clear').addEventListener('click', function () {
      saveGuessHistory([]);
      renderScreen1();
    });

    // Checkpoint slider (pins immutable checkpoint by stable cpId; switching back to live syncs all fields!)
    $('checkpoint-slider').addEventListener('input', function (ev) {
      const idx = Number(ev.target.value);
      if (idx >= state.checkpoints.length) {
        state.viewCheckpointIdx = -1;
        state.viewCheckpointPinned = null;
      } else {
        const clamped = Math.max(0, Math.min(state.checkpoints.length - 1, idx));
        state.viewCheckpointIdx = clamped;
        state.viewCheckpointPinned = state.checkpoints[clamped];
      }
      refreshSampledMatrixCache();
      sampleLiveBenchEpisode();
      renderAll();
    });

    // Replay buttons
    $('btn-replay-prev').addEventListener('click', function () {
      state.replayStep = (state.replayStep + 2) % 3;
      renderReplay();
    });
    $('btn-replay-next').addEventListener('click', function () {
      state.replayStep = (state.replayStep + 1) % 3;
      renderReplay();
    });
    $('btn-replay-copy').addEventListener('click', function () {
      const rep = getActiveReplayData();
      const str = JSON.stringify(rep, null, 2);
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(str).then(function () {
          $('btn-replay-copy').textContent = tr('replayCopied');
          setTimeout(function () { $('btn-replay-copy').textContent = tr('replayCopy'); }, 1500);
        }).catch(function () {});
      }
    });

    // Controls
    $('ctrl-k').addEventListener('change', function (ev) {
      const nextK = Number(ev.target.value);
      const maxNoise = (nextK - 1) / nextK;
      const nSlider = $('ctrl-noise');
      nSlider.max = String(maxNoise);
      const clamped = Math.min(maxNoise, Number(nSlider.value) || 0);
      nSlider.value = String(clamped);
      $('ctrl-noise-val').textContent = clamped.toFixed(3).replace(/0$/, '');
      if (nextK !== state.config.K) {
        // Q48 R8 closure: changing K while training or readapting (or paused in AB/BA readapt, even at noiseP=0!)
        // MUST cancel active compute, clear readapt state, AND refresh sampled matrix + current single-episode
        // so displayed episode/explanation NEVER reference a cleared readapt policy!
        if (state.isTraining || state.isReadapting) stopAllCompute();
        clearReadaptState();
        if (state.config.noiseP > maxNoise) {
          state.config = SL.mergeConfig(Object.assign({}, state.config, { noiseP: clamped }));
        }
        refreshSampledMatrixCache();
        sampleLiveBenchEpisode();
        renderAll();
        showToast(
          state.lang === 'en'
            ? ('Pending K=' + nextK + ' (active model is K=' + state.config.K + '). Active/readapt task cleared; click Apply & Reset to switch.')
            : ('待应用容量 K=' + nextK + '（当前模型仍为 K=' + state.config.K + '）。已停止当前任务并恢复当前模型显示，请点击「重置并从零开始」以切换。'),
          true
        );
      } else if (state.config.noiseP > maxNoise) {
        if (state.isTraining || state.isReadapting) stopAllCompute();
        clearReadaptState();
        state.config = SL.mergeConfig(Object.assign({}, state.config, { noiseP: clamped }));
        refreshSampledMatrixCache();
        sampleLiveBenchEpisode();
        renderAll();
      }
    });
    $('ctrl-speed').addEventListener('change', function (ev) {
      state.speed = ev.target.value;
    });
    $('ctrl-noise').addEventListener('input', function (ev) {
      const maxNoise = (state.config.K - 1) / state.config.K;
      const val = Math.min(maxNoise, Math.max(0, Number(ev.target.value) || 0));
      const changed = Math.abs(val - state.config.noiseP) > 1e-12;
      if (changed) {
        // Q24: Any parameter change cancels active tasks (dropping stale Worker messages)
        // and clears old re-adaptation clone/history so one curve never mixes two noise levels.
        if (state.isTraining || state.isReadapting) stopAllCompute();
        clearReadaptState();
      }
      state.config = SL.mergeConfig(Object.assign({}, state.config, { noiseP: val }));
      $('ctrl-noise-val').textContent = val.toFixed(3).replace(/0$/, '');
      refreshSampledMatrixCache();
      sampleLiveBenchEpisode();
      renderAll();
    });
    $('ctrl-reduced-motion').addEventListener('change', function (ev) {
      state.reducedMotion = !!ev.target.checked;
      document.body.classList.toggle('reduced-motion', state.reducedMotion);
    });
    $('btn-apply-reset').addEventListener('click', function () {
      const K = Number($('ctrl-k').value);
      const sA = parseSeedInput($('ctrl-seed-a'), 1001);
      const sB = parseSeedInput($('ctrl-seed-b'), 2001);
      const p = Math.min((K - 1) / K, Number($('ctrl-noise').value) || 0);
      resetFromScratch(K, sA, sB, p, false);
    });
    $('btn-load-canonical').addEventListener('click', loadCanonicalSnapshot);
    $('btn-export-json').addEventListener('click', handleExportJSON);
    $('input-import-file').addEventListener('change', function (ev) {
      const file = ev.target.files && ev.target.files[0];
      if (!file) return;
      if (file.size > SL.MAX_JSON_BYTES) {
        showToast(tr('importFailPrefix') + tr('importTooLarge'), false);
        ev.target.value = '';
        return;
      }
      const reader = new FileReader();
      reader.onload = function () {
        handleImportJSONText(String(reader.result || ''));
        ev.target.value = '';
      };
      reader.readAsText(file);
    });

    root.addEventListener('resize', syncResponsiveDetails);

    // Batch tabs
    $('batch-tabs').querySelectorAll('.tab-btn').forEach(function (btn) {
      btn.addEventListener('click', function () {
        state.activeBatchTab = btn.getAttribute('data-tab');
        renderBatchPanel();
      });
    });

    // Keyboard shortcuts (1-8 in I Guess, Space pause/resume, Esc close modal)
    document.addEventListener('keydown', function (ev) {
      const tag = ev.target && ev.target.tagName ? ev.target.tagName.toLowerCase() : '';
      const inInput = tag === 'input' || tag === 'select' || tag === 'textarea';

      // Q25: When Help modal is open, trap Escape and block ALL background hotkeys (1-8, Space)!
      if (!$('help-modal').hidden) {
        if (ev.key === 'Escape') {
          ev.preventDefault();
          $('help-modal').hidden = true;
          $('btn-help').focus();
        } else if (ev.key === ' ' || (ev.key >= '1' && ev.key <= '8')) {
          ev.preventDefault();
        }
        return;
      }

      if (inInput) return;

      if (state.guessActive && state.guessPhase === 'quiz' && state.guessRound && !state.guessRound.answered) {
        if (ev.key >= '1' && ev.key <= '8') {
          const slot = Number(ev.key) - 1;
          const cid = state.guessRound.displayOrder[slot];
          if (cid !== undefined) {
            ev.preventDefault();
            submitGuessChoice(cid);
          }
          return;
        }
      }

      if (ev.key === ' ' && tag !== 'button') {
        ev.preventDefault();
        if (state.isTraining || state.isReadapting) {
          stopAllCompute();
          renderAll();
        } else if (!state.guessActive) {
          startTraining();
        }
      }
    });
  }

  // Expose controlled test hook for automated UI QA (read-only inspection + controlled fault/import tests)
  root.__SIGNALLAB_UI__ = {
    getStateSummary: function () {
      const cross = SL.computeCrossTeamMatrix(state.teamA, state.teamB, state.config.noiseP);
      return {
        lang: state.lang,
        K: state.config.K,
        seedA: state.seedA,
        seedB: state.seedB,
        noiseP: state.config.noiseP,
        episodesA: state.teamA.episodes,
        episodesB: state.teamB.episodes,
        activePairing: state.activePairing,
        isTraining: state.isTraining,
        isReadapting: state.isReadapting,
        readaptEpisodes: state.readaptPair ? state.readaptPair.episodes : 0,
        readaptHistory: state.readaptHistory.slice(),
        evalRngState: state.evalSampleRng.getState(),
        guessActive: state.guessActive,
        guessPhase: state.guessPhase,
        guessScore: state.guessScore,
        cross: cross,
        workerMode: Bridge.getMode()
      };
    },
    getActivePolicyDiagnostics: function () {
      const act = getActivePolicies(true);
      let epMatches = false;
      if (state.currentEpisode) {
        const S = SL.softmaxMatrix(act.sender.logits);
        const R = SL.softmaxMatrix(act.receiver.logits);
        const expS = S[state.currentEpisode.target];
        const expR = R[state.currentEpisode.received];
        epMatches =
          expS && expR &&
          expS.length === state.currentEpisode.senderProbs.length &&
          expR.length === state.currentEpisode.receiverProbs.length &&
          expS.every(function (v, i) { return Math.abs(v - state.currentEpisode.senderProbs[i]) < 1e-12; }) &&
          expR.every(function (v, i) { return Math.abs(v - state.currentEpisode.receiverProbs[i]) < 1e-12; });
      }
      return {
        activePairing: state.activePairing,
        senderId: act.sender.id,
        receiverId: act.receiver.id,
        isReadapt: act.isReadapt,
        isHistorical: act.isHistorical,
        currentEpisodeMatchesActivePolicy: epMatches,
        senderMatchesFrozenA: matricesEqual(act.sender.logits, state.teamA.sender.logits),
        receiverMatchesFrozenA: matricesEqual(act.receiver.logits, state.teamA.receiver.logits),
        senderMatchesFrozenB: matricesEqual(act.sender.logits, state.teamB.sender.logits),
        receiverMatchesFrozenB: matricesEqual(act.receiver.logits, state.teamB.receiver.logits)
      };
    },
    getIsolationFingerprint: function () {
      return JSON.stringify({
        seedA: state.seedA,
        seedB: state.seedB,
        config: state.config,
        evalRngState: state.evalSampleRng.getState(),
        teamA: SL.serializePairState(state.teamA),
        teamB: SL.serializePairState(state.teamB),
        readapt: state.readaptPair ? SL.serializePairState(state.readaptPair) : null
      });
    },
    enterGuessWithSeed: function (seed) {
      enterGuessMode(seed);
    },
    getGuessAudit: function () {
      const answered = state.guessRound ? !!state.guessRound.answered : false;
      return {
        active: state.guessActive,
        phase: state.guessPhase,
        answered: answered,
        corrupted: state.guessRound ? !!state.guessRound.corrupted : false,
        userChoice: answered && state.guessRound ? state.guessRound.userChoice : undefined,
        target: answered && state.guessRound ? state.guessRound.target : undefined
      };
    },
    getBrowserBatchStatus: function () {
      const store = loadBrowserBatchStore();
      return {
        running: state.browserBatchRunning,
        completedCount: Object.keys(store.items).length,
        runsExecuted: state.browserBatchRunsExecuted,
        storageMode: state.browserBatchStorageMode
      };
    },
    simulateWorkerErrorOnce: function () {
      Bridge.simulateWorkerErrorOnce();
    },
    exportJSON: function () {
      return buildDownloadJSONString();
    },
    importJSONText: handleImportJSONText
  };

  // Boot
  wireEvents();
  loadCanonicalSnapshot();
  if (showGuide && root.location?.hash === '#partner-guide') {
    root.requestAnimationFrame(()=> $('partner-guide')?.scrollIntoView({block:'start'}));
  }
})(typeof globalThis !== 'undefined' ? globalThis : this);
