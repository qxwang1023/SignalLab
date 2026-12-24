'use strict';

/**
 * SignalLab Node.js Report CLI Entrypoint (Q16 unified wrapper).
 * Strictly validates flags and delegates directly to authoritative report.py
 * via the configured Python interpreter (SIGNALLAB_PYTHON or auto-detected python/python3/py)
 * so Node and Python share identical validation, CSV schema, SVG charts, and static page data.
 *
 * Usage:
 *   node report.cjs --main runs/004 --pop runs/005_full --noise runs/006
 */

const path = require('path');
const { spawnSync } = require('child_process');

const ROOT = __dirname;
const VALUE_FLAGS = new Set([
  '--ablation-lr',
  '--ablation-ac',
  '--ablation-ac-extra',
  '--main',
  '--pop',
  '--noise',
  '--forgetting',
  '--forgetting-factorial',
  '--forgetting-mechanisms',
  '--grad-010',
  '--grad-011',
  '--ext-g2',
  '--ext-repl',
  '--ext-k4',
  '--ext-noise',
  '--grad-015',
  '--q40',
  '--q42',
  '--q43',
  '--q44',
  '--x1',
  '--x2',
  '--x3',
  '--out-dir',
  '--data-dir'
]);
const BOOL_FLAGS = new Set(['--slim', '--allow-custom-runs', '--help', '-h']);

function validateArgs(argv) {
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (BOOL_FLAGS.has(a)) continue;
    if (a.includes('=')) {
      const eq = a.indexOf('=');
      const flag = a.slice(0, eq);
      const val = a.slice(eq + 1);
      if (!VALUE_FLAGS.has(flag)) {
        throw new Error(`Unknown CLI argument: ${a}`);
      }
      if (!val || val.trim().length === 0) {
        throw new Error(`Flag ${flag} requires a non-empty value.`);
      }
      continue;
    }
    if (VALUE_FLAGS.has(a)) {
      if (i + 1 >= argv.length || argv[i + 1].startsWith('--')) {
        throw new Error(`Flag ${a} requires a value.`);
      }
      const val = argv[++i];
      if (!val || val.trim().length === 0) {
        throw new Error(`Flag ${a} cannot be empty or whitespace.`);
      }
      continue;
    }
    throw new Error(`Unknown CLI argument: ${a}`);
  }
}

function resolvePython() {
  const candidates = [];
  if (process.env.SIGNALLAB_PYTHON) {
    candidates.push({ cmd: process.env.SIGNALLAB_PYTHON, prefix: [] });
  }
  candidates.push({ cmd: 'python', prefix: [] });
  candidates.push({ cmd: 'python3', prefix: [] });
  if (process.platform === 'win32') {
    candidates.push({ cmd: 'py', prefix: ['-3'] });
  }
  for (const cand of candidates) {
    const probe = spawnSync(cand.cmd, [...cand.prefix, '--version'], { encoding: 'utf8' });
    if (!probe.error && probe.status === 0) return cand;
  }
  return null;
}

function main() {
  const userArgs = process.argv.slice(2);
  try {
    validateArgs(userArgs);
  } catch (err) {
    console.error(`[ERROR] ${err.message}`);
    process.exit(2);
  }

  const py = resolvePython();
  if (!py) {
    console.error(
      '[ERROR] Python 3.10+ interpreter not found. Set SIGNALLAB_PYTHON or add python to PATH.'
    );
    process.exit(127);
  }

  const scriptPath = path.join(ROOT, 'report.py');
  const res = spawnSync(py.cmd, [...py.prefix, '-u', scriptPath, ...userArgs], {
    cwd: ROOT,
    stdio: 'inherit'
  });
  if (res.error) {
    console.error(`[ERROR] Failed to launch Python report generator: ${res.error.message}`);
    process.exit(1);
  }
  process.exit(res.status === null ? 1 : res.status);
}

main();
