'use strict';

/**
 * SignalLab Node.js Report Generator (zero external dependencies).
 * Usage: node report.cjs [--main runs/004]
 * Reads runs/*/results.json and outputs reports/summary.json, CSVs, and data/*.js.
 */

const fs = require('fs');
const path = require('path');

const ROOT = __dirname;

function atomicWrite(filePath, content) {
  fs.mkdirSync(path.dirname(filePath), { recursive: true });
  const tmp = filePath + '.tmp.' + process.pid;
  fs.writeFileSync(tmp, content, 'utf8');
  fs.renameSync(tmp, filePath);
}

function summarize(values) {
  const n = values.length;
  if (!n) return { n: 0, mean: null, sd: null, min: null, max: null, values: [] };
  const mean = values.reduce((a, b) => a + b, 0) / n;
  const sd = n > 1 ? Math.sqrt(values.reduce((a, b) => a + (b - mean) ** 2, 0) / (n - 1)) : 0;
  const sorted = values.slice().sort((a, b) => a - b);
  return { n, mean, sd, min: sorted[0], max: sorted[n - 1], values: values.slice() };
}

function loadRun(relPath) {
  const p = path.join(ROOT, relPath, 'results.json');
  if (!fs.existsSync(p)) return null;
  return JSON.parse(fs.readFileSync(p, 'utf8'));
}

function main() {
  const args = process.argv.slice(2);
  let mainDir = 'runs/004';
  const idx = args.indexOf('--main');
  if (idx !== -1 && args[idx + 1]) mainDir = args[idx + 1];

  const mainRun = loadRun(mainDir);
  if (!mainRun) {
    console.error('No results.json found in ' + mainDir);
    process.exit(1);
  }

  const records = Object.values(mainRun.records);
  const byK = {};
  const csvLines = ['K,pairIndex,seedA,seedB,AA,BB,AB,BA,ownMean,crossMean,swapDrop'];
  for (const r of records) {
    const k = String(r.K);
    if (!byK[k]) byK[k] = [];
    byK[k].push(r);
    csvLines.push([
      r.K, r.pairIndex, r.seedA, r.seedB,
      r.cross.AA.toFixed(6), r.cross.BB.toFixed(6),
      r.cross.AB.toFixed(6), r.cross.BA.toFixed(6),
      r.cross.ownMean.toFixed(6), r.cross.crossMean.toFixed(6),
      r.cross.swapDrop.toFixed(6)
    ].join(','));
  }

  atomicWrite(path.join(ROOT, 'reports', 'main_pairs.csv'), csvLines.join('\n') + '\n');

  const summaryByK = {};
  for (const [k, rs] of Object.entries(byK)) {
    summaryByK[k] = {
      K: Number(k),
      ownMean: summarize(rs.map((r) => r.cross.ownMean)),
      crossMean: summarize(rs.map((r) => r.cross.crossMean)),
      swapDrop: summarize(rs.map((r) => r.cross.swapDrop))
    };
  }

  atomicWrite(
    path.join(ROOT, 'reports', 'summary_node.json'),
    JSON.stringify({ main: { byK: summaryByK } }, null, 2)
  );
  if (mainRun.canonicalDemo) {
    atomicWrite(
      path.join(ROOT, 'data', 'demo_snapshot.js'),
      'window.SIGNALLAB_DEMO_SNAPSHOT = ' + JSON.stringify(mainRun.canonicalDemo) + ';\n' +
      'window.SIGNALLAB_MISTRANSLATION_REPLAY = ' + JSON.stringify(mainRun.mistranslationReplay || null) + ';\n'
    );
  }
  console.log('[REPORT-NODE] Wrote reports/main_pairs.csv, reports/summary_node.json, and data/demo_snapshot.js');
}

main();
