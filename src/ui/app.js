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
  const state = {
    lang: 'zh',
    reducedMotion: false,
    sourceMode: 'snapshot', // 'snapshot' | 'scratch' | 'imported'
    config: SL.mergeConfig({}),
    seedA: 1001,
    seedB: 2001,
    teamA: null,
    teamB: null,
    activePairing: 'AA', // 'AA' | 'BB' | 'AB' | 'BA'
    checkpoints: [], // [{ episodes, teamASenderLogits, teamAReceiverLogits, teamBSenderLogits, teamBReceiverLogits }]
    viewCheckpointIdx: -1, // -1 means latest live state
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
    activeBatchTab: 'swap',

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
  function getViewedTeams() {
    if (state.viewCheckpointIdx >= 0 && state.viewCheckpointIdx < state.checkpoints.length) {
      const cp = state.checkpoints[state.viewCheckpointIdx];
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

  function refreshSampledMatrixCache() {
    const viewed = getViewedTeams();
    const SA = SL.softmaxMatrix(viewed.teamA.sender.logits);
    const RA = SL.softmaxMatrix(viewed.teamA.receiver.logits);
    const SB = SL.softmaxMatrix(viewed.teamB.sender.logits);
    const RB = SL.softmaxMatrix(viewed.teamB.receiver.logits);
    const N = 400;
    const p = state.config.noiseP;
    state.sampledMatrixCache = {
      AA: SL.sampleAccuracy(SA, RA, N, state.evalSampleRng, p).sampledAccuracy,
      BB: SL.sampleAccuracy(SB, RB, N, state.evalSampleRng, p).sampledAccuracy,
      AB: SL.sampleAccuracy(SA, RB, N, state.evalSampleRng, p).sampledAccuracy,
      BA: SL.sampleAccuracy(SB, RA, N, state.evalSampleRng, p).sampledAccuracy,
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
      // Thin older intermediate points while preserving first and recent points
      const keep = [state.checkpoints[0]];
      for (let i = 1; i < state.checkpoints.length - 1; i += 2) keep.push(state.checkpoints[i]);
      keep.push(state.checkpoints[state.checkpoints.length - 1]);
      state.checkpoints = keep;
    }
    state.checkpoints.push({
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

    if (root.SIGNALLAB_DEMO_SNAPSHOT) {
      try {
        const imported = SL.importExperimentJSON(JSON.stringify(root.SIGNALLAB_DEMO_SNAPSHOT));
        state.config = imported.config;
        state.seedA = imported.seedA;
        state.seedB = imported.seedB;
        state.teamA = imported.teamA;
        state.teamB = imported.teamB;
        state.activePairing = imported.activePairing || 'AA';
        state.checkpoints = imported.checkpoints || [];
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
    state.isReadapting = false;
    clearReadaptState();
    const wasHistorical = state.viewCheckpointIdx >= 0;
    state.viewCheckpointIdx = -1;
    if (wasHistorical) {
      refreshSampledMatrixCache();
      sampleLiveBenchEpisode();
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
      refreshSampledMatrixCache();
      sampleLiveBenchEpisode();
      renderAll();
      if (state.isTraining) {
        state.loopTimer = setTimeout(scheduleTrainTick, cadence.delayMs);
      }
    });
  }

  function startReadaptation() {
    if (state.activePairing !== 'AB' && state.activePairing !== 'BA') return;
    // Q24: Reject batchSize values that cannot land cleanly on all exact milestones
    const bSize = state.config.batchSize;
    const allMilestonesDivisible = READAPT_NODES.every(function (n) {
      return n % bSize === 0;
    });
    if (!allMilestonesDivisible) {
      stopAllCompute();
      showToast(tr('readaptBatchIncompatible') + ' (batchSize=' + bSize + ')', false);
      renderAll();
      return;
    }

    stopAllCompute();
    stopBrowserBatch();
    exitGuessMode(true);
    const wasHistorical = state.viewCheckpointIdx >= 0;
    state.viewCheckpointIdx = -1;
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
      state.readaptSampledCache = SL.sampleAccuracy(S, R, 400, state.evalSampleRng, state.config.noiseP).sampledAccuracy;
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
      state.readaptSampledCache = SL.sampleAccuracy(S, R, 400, state.evalSampleRng, state.config.noiseP).sampledAccuracy;
      state.readaptHistory.push({
        episodes: state.readaptPair.episodes,
        analytical: SL.computeAnalyticalAccuracy(S, R, state.config.noiseP),
        greedy: SL.computeGreedyAccuracy(S, R, state.config.noiseP)
      });
      if (root.__SIGNALLAB_QA_FAULT_STOP_FIRST_STEP__) {
        state.isReadapting = false;
        sampleLiveBenchEpisode();
        renderAll();
        return;
      }
      sampleLiveBenchEpisode();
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
    $('val-k-pill').textContent = 'K=' + state.config.K;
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

    // Checkpoint slider
    const slider = $('checkpoint-slider');
    const maxIdx = state.checkpoints.length; // maxIdx represents live latest
    slider.max = String(maxIdx);
    slider.value = String(state.viewCheckpointIdx < 0 ? maxIdx : state.viewCheckpointIdx);
    const viewed = getViewedTeams();
    $('cp-slider-val').textContent = viewed.isHistorical
      ? (state.lang === 'en' ? 'Checkpoint ep ' : '历史检查点 ') + viewed.episodes
      : tr('liveLatest') + ' (' + viewed.episodes + ')';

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
    const selIdx = state.viewCheckpointIdx >= 0 ? state.viewCheckpointIdx : histPts.length - 1;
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
          (state.lang === 'en' ? 'Direct Measured Gradient Norms & Policy Entropy (Interval Means Across n=' + ff.nPairs + ' Pairs)' : '直接测量的梯度范数、衰减更新量与策略熵（n=' + ff.nPairs + ' 对区间均值）') +
          '</h4>' +
          '<div class="data-table-wrap"><table class="data-table"><thead><tr>' +
          '<th>Ep</th>' +
          '<th>' + (state.lang === 'en' ? 'Condition' : '实验组') + '</th>' +
          '<th>||logits||₂</th>' +
          '<th>H(S) nats</th>' +
          '<th>||g_rew||₂</th>' +
          '<th>||g_ent||₂</th>' +
          '<th>||Δ_dec||₂</th>' +
          '<th>||lr·g||₂</th>' +
          '</tr></thead><tbody>' + mRows + '</tbody></table></div>';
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
        mechHtml;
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

  function handleExportJSON() {
    try {
      const jsonStr = SL.exportExperimentJSON({
        seedA: state.seedA,
        seedB: state.seedB,
        config: state.config,
        activePairing: state.activePairing,
        teamA: state.teamA,
        teamB: state.teamB,
        checkpoints: state.checkpoints,
        meta: { sourceMode: state.sourceMode }
      });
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
      state.config = restored.config;
      state.seedA = restored.seedA;
      state.seedB = restored.seedB;
      state.teamA = restored.teamA;
      state.teamB = restored.teamB;
      state.activePairing = restored.activePairing;
      state.checkpoints = restored.checkpoints || [];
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

    // Checkpoint slider (synchronizes BOTH Screen 1 & Screen 2 cleanly)
    $('checkpoint-slider').addEventListener('input', function (ev) {
      const idx = Number(ev.target.value);
      state.viewCheckpointIdx = idx >= state.checkpoints.length ? -1 : idx;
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
      if (state.config.noiseP > maxNoise) {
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
      return {
        activePairing: state.activePairing,
        senderId: act.sender.id,
        receiverId: act.receiver.id,
        isReadapt: act.isReadapt,
        isHistorical: act.isHistorical,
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
      return {
        active: state.guessActive,
        phase: state.guessPhase,
        answered: state.guessRound ? !!state.guessRound.answered : false,
        corrupted: state.guessRound ? !!state.guessRound.corrupted : false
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
      return SL.exportExperimentJSON({
        seedA: state.seedA,
        seedB: state.seedB,
        config: state.config,
        activePairing: state.activePairing,
        teamA: state.teamA,
        teamB: state.teamB,
        checkpoints: state.checkpoints
      });
    },
    importJSONText: handleImportJSONText
  };

  // Boot
  wireEvents();
  loadCanonicalSnapshot();
})(typeof globalThis !== 'undefined' ? globalThis : this);
