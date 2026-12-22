'use strict';

/**
 * SignalLab Node.js Offline Experiment Runner (zero external dependencies).
 * Usage:
 *   node experiment.cjs --mode main --config configs/main.json --run-dir runs/003 --minutes 20 --resume
 *
 * Parity equivalent to experiment.py; uses the exact shared JS core in src/core/.
 */

const fs = require('fs');
const path = require('path');
const crypto = require('crypto');
const SL = require('./src/core/index.js');

const ROOT = __dirname;
const STOP_FILE = path.join(ROOT, 'STOP_REQUESTED');
const CODE_VERSION = 'v1.0';

function parseArgs(argv) {
  const out = { mode: 'smoke', config: 'configs/baseline.json', runDir: 'runs/001', minutes: 20, resume: false };
  for (let i = 2; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--mode' && argv[i + 1]) out.mode = argv[++i];
    else if (a === '--config' && argv[i + 1]) out.config = argv[++i];
    else if (a === '--run-dir' && argv[i + 1]) out.runDir = argv[++i];
    else if (a === '--minutes' && argv[i + 1]) out.minutes = parseFloat(argv[++i]);
    else if (a === '--resume') out.resume = true;
  }
  return out;
}

function atomicWriteJSON(filePath, data) {
  fs.mkdirSync(path.dirname(filePath), { recursive: true });
  const tmp = filePath + '.tmp.' + process.pid;
  fs.writeFileSync(tmp, JSON.stringify(data, null, 2), 'utf8');
  fs.renameSync(tmp, filePath);
}

function configHash(obj) {
  return crypto.createHash('sha256').update(JSON.stringify(obj)).digest('hex').slice(0, 12);
}

function shouldStop(deadlineMs) {
  if (fs.existsSync(STOP_FILE)) return 'STOP_REQUESTED file detected (preserved untouched)';
  if (Date.now() >= deadlineMs) return 'Invocation time budget (--minutes) reached';
  return null;
}

function main() {
  const args = parseArgs(process.argv);
  const cfgPath = path.isAbsolute(args.config) ? args.config : path.join(ROOT, args.config);
  const cfgDoc = JSON.parse(fs.readFileSync(cfgPath, 'utf8'));
  const runDir = path.isAbsolute(args.runDir) ? args.runDir : path.join(ROOT, args.runDir);
  fs.mkdirSync(runDir, { recursive: true });

  const resultsPath = path.join(runDir, 'results.json');
  const store = args.resume && fs.existsSync(resultsPath)
    ? JSON.parse(fs.readFileSync(resultsPath, 'utf8'))
    : { codeVersion: CODE_VERSION, createdAt: new Date().toISOString(), updatedAt: new Date().toISOString(), records: {}, canonicalDemo: null, mistranslationReplay: null };

  const deadlineMs = Date.now() + Math.max(0.05, args.minutes) * 60 * 1000;
  const methodName = cfgDoc.methodName || 'default';
  const cHash = configHash({ method: methodName, trainer: cfgDoc.trainer, ep: cfgDoc.episodesPerTeam });
  const kList = cfgDoc.KList || [2, 4, 8];
  const nPairs = cfgDoc.numSeedPairs || 2;
  const baseA = cfgDoc.baseSeedA || 1001;
  const baseB = cfgDoc.baseSeedB || 2001;

  let ran = 0;
  let skipped = 0;
  for (const K of kList) {
    for (let idx = 0; idx < nPairs; idx++) {
      const key = `${args.mode}|${methodName}|${CODE_VERSION}|${cHash}|K${K}|pair${idx}`;
      if (args.resume && store.records[key]) {
        skipped++;
        continue;
      }
      const stopReason = shouldStop(deadlineMs);
      if (stopReason) {
        store.updatedAt = new Date().toISOString();
        atomicWriteJSON(resultsPath, store);
        console.log(`[STOP] ${stopReason}. Newly ran ${ran}, skipped ${skipped}.`);
        return;
      }
      const t0 = Date.now();
      const seedA = baseA + idx * 10;
      const seedB = baseB + idx * 10;
      const cfg = SL.mergeConfig(Object.assign({}, cfgDoc.trainer, { K }));
      const teamA = SL.createPairState(seedA, 'A', cfg);
      const teamB = SL.createPairState(seedB, 'B', cfg);
      const batches = Math.ceil(cfgDoc.episodesPerTeam / cfg.batchSize);
      const curveA = SL.trainPairBatches(teamA, batches, cfg, cfgDoc.trainCheckpoints || []);
      const curveB = SL.trainPairBatches(teamB, batches, cfg, cfgDoc.trainCheckpoints || []);
      const cross = SL.computeCrossTeamMatrix(teamA, teamB, cfg.noiseP);
      const SA = SL.softmaxMatrix(teamA.sender.logits);
      const RA = SL.softmaxMatrix(teamA.receiver.logits);
      const SB = SL.softmaxMatrix(teamB.sender.logits);
      const RB = SL.softmaxMatrix(teamB.receiver.logits);
      const diagA = SL.computeProtocolDiagnostics(SA, RA, cfg.noiseP);
      const diagB = SL.computeProtocolDiagnostics(SB, RB, cfg.noiseP);
      const evalRng = SL.createPRNG(SL.deriveSeed(`${seedA}-${seedB}-K${K}`, 'mc-eval'));
      const mcN = cfgDoc.mcEvalEpisodes || 2000;
      const mc = {
        AA: SL.sampleAccuracy(SA, RA, mcN, evalRng, cfg.noiseP),
        BB: SL.sampleAccuracy(SB, RB, mcN, evalRng, cfg.noiseP),
        AB: SL.sampleAccuracy(SA, RB, mcN, evalRng, cfg.noiseP),
        BA: SL.sampleAccuracy(SB, RA, mcN, evalRng, cfg.noiseP)
      };
      const mistranslation = SL.findMostInterestingMistranslation(teamA, teamB);
      store.records[key] = {
        experiment: 'pair_swap',
        method: methodName,
        K,
        pairIndex: idx,
        seedA,
        seedB,
        episodesPerTeam: cfgDoc.episodesPerTeam,
        config: cfg,
        elapsedSeconds: Number(((Date.now() - t0) / 1000).toFixed(4)),
        cross,
        mc,
        diagnostics: { A: diagA, B: diagB },
        mistranslation
      };
      if (K === 8 && idx === 0) {
        const cpList = curveA.map((c, i) => ({
          episodes: c.episodes,
          teamASenderLogits: c.senderLogits,
          teamAReceiverLogits: c.receiverLogits,
          teamBSenderLogits: curveB[i].senderLogits,
          teamBReceiverLogits: curveB[i].receiverLogits
        }));
        store.canonicalDemo = JSON.parse(
          SL.exportExperimentJSON({
            seedA,
            seedB,
            config: cfg,
            activePairing: 'AA',
            teamA,
            teamB,
            checkpoints: cpList,
            meta: { selectionRule: 'Pre-registered first seed pair (pairIndex=0, K=8)', method: methodName }
          })
        );
      }
      store.updatedAt = new Date().toISOString();
      atomicWriteJSON(resultsPath, store);
      ran++;
      console.log(`[node:${args.mode}] K=${K} pair=${idx} own=${(cross.ownMean * 100).toFixed(1)}% cross=${(cross.crossMean * 100).toFixed(1)}%`);
    }
  }
  console.log(`[DONE] newly_run=${ran}, skipped=${skipped}, total=${Object.keys(store.records).length}`);
}

main();
