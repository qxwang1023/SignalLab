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

  /**
   * Hash an arbitrary number or string seed to a deterministic uint32
   * using FNV-1a followed by a SplitMix32 avalanche finalizer.
   */
  function hashSeed(seed) {
    const str = String(seed);
    let h = 2166136261 >>> 0;
    for (let i = 0; i < str.length; i++) {
      h ^= str.charCodeAt(i);
      h = Math.imul(h, 16777619) >>> 0;
    }
    h ^= h >>> 16;
    h = Math.imul(h, 0x85ebca6b) >>> 0;
    h ^= h >>> 13;
    h = Math.imul(h, 0xc2b2ae35) >>> 0;
    h ^= h >>> 16;
    return h >>> 0;
  }

  /**
   * Derive an independent uint32 seed for a named substream so training,
   * evaluation, display shuffling, and human quizzes never share RNG state.
   */
  function deriveSeed(baseSeed, tag) {
    return hashSeed(String(baseSeed) + '::' + String(tag));
  }

  /**
   * Deterministic Mulberry32 PRNG with serializable uint32 state.
   */
  function createPRNG(seedOrState, isRawState) {
    let state = isRawState ? (seedOrState >>> 0) : hashSeed(seedOrState);

    function nextUint32() {
      state = (state + 0x6d2b79f5) >>> 0;
      let t = Math.imul(state ^ (state >>> 15), 1 | state);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return (t ^ (t >>> 14)) >>> 0;
    }

    function nextFloat() {
      return nextUint32() / 4294967296;
    }

    /**
     * Exact uniform integer in [0, n - 1] via rejection sampling.
     */
    function nextInt(n) {
      if (!Number.isInteger(n) || n <= 0) {
        throw new RangeError('nextInt requires a positive integer, got ' + n);
      }
      if (n === 1) return 0;
      const limit = Math.floor(4294967296 / n) * n;
      let x;
      do {
        x = nextUint32();
      } while (x >= limit);
      return x % n;
    }

    /**
     * Sample an index from a discrete probability vector summing to 1.
     */
    function sampleCategorical(probs) {
      const u = nextFloat();
      let acc = 0;
      for (let i = 0; i < probs.length; i++) {
        acc += probs[i];
        if (u < acc) return i;
      }
      return probs.length - 1;
    }

    /**
     * Return a new shuffled copy of an array using Fisher-Yates.
     */
    function shuffle(arr) {
      const out = arr.slice();
      for (let i = out.length - 1; i > 0; i--) {
        const j = nextInt(i + 1);
        const tmp = out[i];
        out[i] = out[j];
        out[j] = tmp;
      }
      return out;
    }

    function getState() {
      return state >>> 0;
    }

    function setState(newState) {
      if (!Number.isInteger(newState) || newState < 0 || newState > 4294967295) {
        throw new RangeError('Invalid PRNG uint32 state: ' + newState);
      }
      state = newState >>> 0;
    }

    function clone() {
      return createPRNG(state, true);
    }

    return {
      nextUint32: nextUint32,
      nextFloat: nextFloat,
      nextInt: nextInt,
      sampleCategorical: sampleCategorical,
      shuffle: shuffle,
      getState: getState,
      setState: setState,
      clone: clone
    };
  }

  return {
    hashSeed: hashSeed,
    deriveSeed: deriveSeed,
    createPRNG: createPRNG
  };
});
