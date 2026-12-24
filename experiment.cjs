'use strict';

/**
 * SignalLab Node.js Experiment CLI Entrypoint (Q16 unified wrapper).
 * Validates flags and modes strictly BEFORE delegating to authoritative experiment.py
 * via the configured Python interpreter (SIGNALLAB_PYTHON or auto-detected python/python3/py).
 *
 * Usage:
 *   node experiment.cjs --mode main --config configs/main.json --run-dir runs/008 --minutes 20 --resume
 *
 * Requirements: Python 3.10+ (for authoritative batch runner); standalone JS core unit tests
 * run independently via `node --test tests/core.test.cjs`.
 */

const path = require('path');
const { spawnSync } = require('child_process');

const ROOT = __dirname;
const ALLOWED_MODES = new Set(['smoke', 'ablation', 'main', 'population', 'noise', 'forgetting', 'forgetting_factorial', 'forgetting_mechanisms', 'retention_study']);
const VALUE_FLAGS = new Set(['--mode', '--config', '--run-dir', '--minutes', '--algo-version']);
const BOOL_FLAGS = new Set(['--resume', '--help', '-h']);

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
      if (flag === '--mode' && !ALLOWED_MODES.has(val.trim())) {
        throw new Error(`Unsupported --mode "${val}". Allowed: ${Array.from(ALLOWED_MODES).join(', ')}`);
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
      if (a === '--mode' && !ALLOWED_MODES.has(val.trim())) {
        throw new Error(`Unsupported --mode "${val}". Allowed: ${Array.from(ALLOWED_MODES).join(', ')}`);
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
      '[ERROR] Python 3.10+ interpreter not found. Set SIGNALLAB_PYTHON or add python to PATH. ' +
      '(Standalone JS core unit tests can still run with: node --test tests/core.test.cjs)'
    );
    process.exit(127);
  }

  const scriptPath = path.join(ROOT, 'experiment.py');
  const res = spawnSync(py.cmd, [...py.prefix, '-u', scriptPath, ...userArgs], {
    cwd: ROOT,
    stdio: 'inherit'
  });
  if (res.error) {
    console.error(`[ERROR] Failed to launch Python runner: ${res.error.message}`);
    process.exit(1);
  }
  process.exit(res.status === null ? 1 : res.status);
}

main();
