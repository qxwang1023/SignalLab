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
  const ALLOWED_K = [2, 4, 8];

  const COLORS = [
    {
      id: 'warm',
      fill: '#D95F38',
      stroke: '#7C2D12',
      patternFill: '#FFF3EC',
      pattern: 'hatch',
      zh: '暖陶红·斜纹',
      en: 'Vermilion · Striped'
    },
    {
      id: 'cool',
      fill: '#1D6F8A',
      stroke: '#0F3D4E',
      patternFill: '#E6F7FC',
      pattern: 'dots',
      zh: '深海青·点纹',
      en: 'Teal · Dotted'
    }
  ];

  const SHAPES = [
    { id: 'circle', zh: '圆形', en: 'Circle' },
    { id: 'square', zh: '方形', en: 'Square' },
    { id: 'triangle', zh: '三角形', en: 'Triangle' },
    { id: 'diamond', zh: '菱形', en: 'Diamond' }
  ];

  /**
   * 8 equiprobable target objects = 2 colors (with distinct fill textures) x 4 shapes.
   */
  const OBJECTS = [];
  for (let c = 0; c < COLORS.length; c++) {
    for (let s = 0; s < SHAPES.length; s++) {
      const id = c * 4 + s;
      OBJECTS.push({
        id: id,
        colorIndex: c,
        shapeIndex: s,
        colorId: COLORS[c].id,
        shapeId: SHAPES[s].id,
        fill: COLORS[c].fill,
        stroke: COLORS[c].stroke,
        patternFill: COLORS[c].patternFill,
        pattern: COLORS[c].pattern,
        labelZh: COLORS[c].zh + ' ' + SHAPES[s].zh,
        labelEn: COLORS[c].en + ' ' + SHAPES[s].en,
        shortZh: (c === 0 ? '红纹' : '青点') + SHAPES[s].zh.replace('形', ''),
        shortEn: (c === 0 ? 'V-' : 'T-') + SHAPES[s].en.slice(0, 3)
      });
    }
  }

  /**
   * Abstract non-linguistic symbols (neutral IDs S1..S8, pure geometric glyphs).
   * Never encodes target color or shape.
   */
  const SYMBOLS = [
    { id: 0, code: 'M1', glyph: '◈', zh: '符号 1', en: 'Symbol 1' },
    { id: 1, code: 'M2', glyph: '◬', zh: '符号 2', en: 'Symbol 2' },
    { id: 2, code: 'M3', glyph: '⬡', zh: '符号 3', en: 'Symbol 3' },
    { id: 3, code: 'M4', glyph: '⊞', zh: '符号 4', en: 'Symbol 4' },
    { id: 4, code: 'M5', glyph: '◎', zh: '符号 5', en: 'Symbol 5' },
    { id: 5, code: 'M6', glyph: '⋈', zh: '符号 6', en: 'Symbol 6' },
    { id: 6, code: 'M7', glyph: '✦', zh: '符号 7', en: 'Symbol 7' },
    { id: 7, code: 'M8', glyph: '◩', zh: '符号 8', en: 'Symbol 8' }
  ];

  const BASE_INDICES = [0, 1, 2, 3, 4, 5, 6, 7];

  function getObject(classId) {
    if (!Number.isInteger(classId) || classId < 0 || classId >= NUM_OBJECTS) {
      throw new RangeError('Invalid object classId: ' + classId);
    }
    return OBJECTS[classId];
  }

  function getSymbol(symbolId, K) {
    const limit = K === undefined ? SYMBOLS.length : K;
    if (!Number.isInteger(symbolId) || symbolId < 0 || symbolId >= limit) {
      throw new RangeError('Invalid symbolId ' + symbolId + ' for K=' + limit);
    }
    return SYMBOLS[symbolId];
  }

  /**
   * Independently shuffle candidate display positions using a dedicated display RNG.
   * Returns an array perm of length 8 where slot `pos` displays object class `perm[pos]`.
   */
  function shuffleDisplayOrder(displayRng) {
    return displayRng.shuffle(BASE_INDICES);
  }

  return {
    NUM_OBJECTS: NUM_OBJECTS,
    ALLOWED_K: ALLOWED_K,
    COLORS: COLORS,
    SHAPES: SHAPES,
    OBJECTS: OBJECTS,
    SYMBOLS: SYMBOLS,
    getObject: getObject,
    getSymbol: getSymbol,
    shuffleDisplayOrder: shuffleDisplayOrder
  };
});
