(function (root, factory) {
  const api = factory();
  if (typeof module === 'object' && module.exports) {
    module.exports = api;
  } else {
    root.SignalLab = root.SignalLab || {};
    Object.assign(root.SignalLab, api);
  }
})(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  'use strict';

  const NUM_OBJECTS = 8;

  /**
   * Numerically stable softmax over a 1D array of finite logits.
   */
  function softmaxRow(logits) {
    if (!Array.isArray(logits) || logits.length === 0) {
      throw new TypeError('softmaxRow requires a non-empty array');
    }
    let maxVal = -Infinity;
    for (let i = 0; i < logits.length; i++) {
      const v = logits[i];
      if (typeof v !== 'number' || !Number.isFinite(v)) {
        throw new RangeError('Non-finite logit at index ' + i + ': ' + v);
      }
      if (v > maxVal) maxVal = v;
    }
    const exps = new Array(logits.length);
    let sum = 0;
    for (let i = 0; i < logits.length; i++) {
      const e = Math.exp(logits[i] - maxVal);
      exps[i] = e;
      sum += e;
    }
    if (!Number.isFinite(sum) || sum <= 0) {
      throw new Error('Softmax normalization sum invalid: ' + sum);
    }
    const probs = new Array(logits.length);
    for (let i = 0; i < logits.length; i++) {
      probs[i] = exps[i] / sum;
    }
    return probs;
  }

  function softmaxMatrix(logitsMatrix) {
    if (!Array.isArray(logitsMatrix) || logitsMatrix.length === 0) {
      throw new TypeError('softmaxMatrix requires a non-empty 2D array');
    }
    const out = new Array(logitsMatrix.length);
    for (let r = 0; r < logitsMatrix.length; r++) {
      out[r] = softmaxRow(logitsMatrix[r]);
    }
    return out;
  }

  function validateLogitsMatrix(matrix, expectedRows, expectedCols, label) {
    if (!Array.isArray(matrix) || matrix.length !== expectedRows) {
      throw new RangeError((label || 'Matrix') + ' row count must be ' + expectedRows);
    }
    for (let r = 0; r < expectedRows; r++) {
      const row = matrix[r];
      if (!Array.isArray(row) || row.length !== expectedCols) {
        throw new RangeError((label || 'Matrix') + ' row ' + r + ' col count must be ' + expectedCols);
      }
      for (let c = 0; c < expectedCols; c++) {
        const v = row[c];
        if (typeof v !== 'number' || !Number.isFinite(v)) {
          throw new RangeError((label || 'Matrix') + '[' + r + '][' + c + '] is not finite: ' + v);
        }
      }
    }
  }

  function validateProbabilityMatrix(matrix, expectedRows, expectedCols, label) {
    validateLogitsMatrix(matrix, expectedRows, expectedCols, label);
    for (let r = 0; r < expectedRows; r++) {
      let sum = 0;
      for (let c = 0; c < expectedCols; c++) {
        const p = matrix[r][c];
        if (p < -1e-12 || p > 1 + 1e-12) {
          throw new RangeError((label || 'ProbMatrix') + '[' + r + '][' + c + '] out of [0,1]: ' + p);
        }
        sum += p;
      }
      if (Math.abs(sum - 1) > 1e-6) {
        throw new RangeError((label || 'ProbMatrix') + ' row ' + r + ' sum is ' + sum + ', expected 1');
      }
    }
  }

  function createRandomMatrix(rows, cols, rng, initScale) {
    const scale = initScale === undefined ? 0.05 : initScale;
    const mat = new Array(rows);
    for (let r = 0; r < rows; r++) {
      const row = new Array(cols);
      for (let c = 0; c < cols; c++) {
        row[c] = (rng.nextFloat() * 2 - 1) * scale;
      }
      mat[r] = row;
    }
    return mat;
  }

  function cloneMatrix(matrix) {
    return matrix.map(function (row) {
      return row.slice();
    });
  }

  function createSenderPolicy(K, rng, initScale, id) {
    if (!Number.isInteger(K) || K < 1 || K > 8) {
      throw new RangeError('Invalid channel capacity K: ' + K);
    }
    return {
      role: 'sender',
      id: id || 'S',
      K: K,
      logits: createRandomMatrix(NUM_OBJECTS, K, rng, initScale)
    };
  }

  function createReceiverPolicy(K, rng, initScale, id) {
    if (!Number.isInteger(K) || K < 1 || K > 8) {
      throw new RangeError('Invalid channel capacity K: ' + K);
    }
    return {
      role: 'receiver',
      id: id || 'R',
      K: K,
      logits: createRandomMatrix(K, NUM_OBJECTS, rng, initScale)
    };
  }

  function clonePolicy(policy) {
    return {
      role: policy.role,
      id: policy.id,
      K: policy.K,
      logits: cloneMatrix(policy.logits)
    };
  }

  /**
   * Build K x K symmetric channel noise transition matrix T:
   * With probability (1 - p), symbol stays unchanged;
   * With probability p, symbol flips uniformly to one of the other (K - 1) symbols.
   */
  function buildNoiseMatrix(K, noiseP) {
    if (!Number.isInteger(K) || K < 1) {
      throw new RangeError('Invalid K for noise matrix: ' + K);
    }
    const p = noiseP === undefined ? 0 : noiseP;
    if (typeof p !== 'number' || !Number.isFinite(p) || p < 0 || p > 1) {
      throw new RangeError('noiseP must be finite in [0, 1], got ' + p);
    }
    const T = new Array(K);
    const offDiag = K > 1 ? p / (K - 1) : 0;
    const diag = K > 1 ? 1 - p : 1;
    for (let i = 0; i < K; i++) {
      const row = new Array(K);
      for (let j = 0; j < K; j++) {
        row[j] = i === j ? diag : offDiag;
      }
      T[i] = row;
    }
    return T;
  }

  /**
   * Sample channel corruption for a sent symbol using the exact transition model T.
   */
  function applyChannelNoise(symbol, K, noiseP, rng) {
    if (!noiseP || noiseP <= 0 || K <= 1) return symbol;
    if (rng.nextFloat() < noiseP) {
      const offset = 1 + rng.nextInt(K - 1);
      return (symbol + offset) % K;
    }
    return symbol;
  }

  return {
    softmaxRow: softmaxRow,
    softmaxMatrix: softmaxMatrix,
    validateLogitsMatrix: validateLogitsMatrix,
    validateProbabilityMatrix: validateProbabilityMatrix,
    cloneMatrix: cloneMatrix,
    createSenderPolicy: createSenderPolicy,
    createReceiverPolicy: createReceiverPolicy,
    clonePolicy: clonePolicy,
    buildNoiseMatrix: buildNoiseMatrix,
    applyChannelNoise: applyChannelNoise
  };
});
