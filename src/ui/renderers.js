(function (root) {
  'use strict';

  /**
   * Pure SVG renderers for the 8 color+texture+shape objects, K abstract geometric symbols,
   * live learning curve SVG, and interactive batch result charts.
   * Zero external assets or CDN dependencies.
   */

  function renderObjectSVG(obj, size, uidPrefix) {
    const s = size || 56;
    const pid = (uidPrefix || 'pat') + '-' + obj.colorId + '-' + obj.id;
    let patternDef = '';
    if (obj.pattern === 'hatch') {
      patternDef =
        '<pattern id="' + pid + '" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">' +
        '<rect width="8" height="8" fill="' + obj.fill + '"/>' +
        '<line x1="0" y1="0" x2="0" y2="8" stroke="' + obj.patternFill + '" stroke-width="2.6" stroke-opacity="0.72"/>' +
        '</pattern>';
    } else {
      patternDef =
        '<pattern id="' + pid + '" width="8" height="8" patternUnits="userSpaceOnUse">' +
        '<rect width="8" height="8" fill="' + obj.fill + '"/>' +
        '<circle cx="4" cy="4" r="1.7" fill="' + obj.patternFill + '" fill-opacity="0.78"/>' +
        '</pattern>';
    }

    let shapeEl = '';
    const fillRef = 'url(#' + pid + ')';
    const sw = '2.4';
    if (obj.shapeId === 'circle') {
      shapeEl = '<circle cx="32" cy="32" r="22" fill="' + fillRef + '" stroke="' + obj.stroke + '" stroke-width="' + sw + '"/>';
    } else if (obj.shapeId === 'square') {
      shapeEl = '<rect x="11" y="11" width="42" height="42" rx="4" fill="' + fillRef + '" stroke="' + obj.stroke + '" stroke-width="' + sw + '"/>';
    } else if (obj.shapeId === 'triangle') {
      shapeEl = '<polygon points="32,8 55,52 9,52" stroke-linejoin="round" fill="' + fillRef + '" stroke="' + obj.stroke + '" stroke-width="' + sw + '"/>';
    } else {
      shapeEl = '<polygon points="32,7 56,32 32,57 8,32" stroke-linejoin="round" fill="' + fillRef + '" stroke="' + obj.stroke + '" stroke-width="' + sw + '"/>';
    }

    return (
      '<svg class="obj-svg" viewBox="0 0 64 64" width="' + s + '" height="' + s + '" aria-hidden="true">' +
      '<defs>' + patternDef + '</defs>' +
      shapeEl +
      '</svg>'
    );
  }

  /**
   * 8 crisp abstract geometric symbol glyphs (pure vector, zero letters/digits/object icons).
   */
  const SYMBOL_PATHS = [
    // M1: Nested diamond
    '<polygon points="32,8 56,32 32,56 8,32" fill="none" stroke="currentColor" stroke-width="3.6"/><circle cx="32" cy="32" r="7" fill="currentColor"/>',
    // M2: Split triangle with bar
    '<polygon points="32,10 54,50 10,50" fill="none" stroke="currentColor" stroke-width="3.6" stroke-linejoin="round"/><line x1="32" y1="10" x2="32" y2="50" stroke="currentColor" stroke-width="3"/>',
    // M3: Hexagon ring
    '<polygon points="32,8 52,20 52,44 32,56 12,44 12,20" fill="none" stroke="currentColor" stroke-width="3.6" stroke-linejoin="round"/><line x1="20" y1="32" x2="44" y2="32" stroke="currentColor" stroke-width="3.2"/>',
    // M4: Grid cross box
    '<rect x="12" y="12" width="40" height="40" rx="5" fill="none" stroke="currentColor" stroke-width="3.6"/><line x1="32" y1="12" x2="32" y2="52" stroke="currentColor" stroke-width="3"/><line x1="12" y1="32" x2="52" y2="32" stroke="currentColor" stroke-width="3"/>',
    // M5: Double concentric rings
    '<circle cx="32" cy="32" r="22" fill="none" stroke="currentColor" stroke-width="3.6"/><circle cx="32" cy="32" r="10" fill="none" stroke="currentColor" stroke-width="3.4"/>',
    // M6: Hourglass bowtie
    '<polygon points="12,14 52,14 32,32" fill="none" stroke="currentColor" stroke-width="3.4" stroke-linejoin="round"/><polygon points="12,50 52,50 32,32" fill="none" stroke="currentColor" stroke-width="3.4" stroke-linejoin="round"/>',
    // M7: Four-point star
    '<path d="M32 7 L38 26 L57 32 L38 38 L32 57 L26 38 L7 32 L26 26 Z" fill="none" stroke="currentColor" stroke-width="3.4" stroke-linejoin="round"/>',
    // M8: Diagonal split square
    '<rect x="12" y="12" width="40" height="40" rx="4" fill="none" stroke="currentColor" stroke-width="3.6"/><polygon points="12,12 52,12 12,52" fill="currentColor" fill-opacity="0.35"/><line x1="12" y1="52" x2="52" y2="12" stroke="currentColor" stroke-width="3.2"/>'
  ];

  function renderSymbolSVG(symbolId, size) {
    const s = size || 44;
    const body = SYMBOL_PATHS[symbolId % SYMBOL_PATHS.length];
    return (
      '<svg class="sym-svg" viewBox="0 0 64 64" width="' + s + '" height="' + s + '" aria-hidden="true">' +
      body +
      '</svg>'
    );
  }

  /**
   * Render live learning curve SVG (AA, BB, AB, BA across checkpoints + optional re-adaptation trace).
   */
  function renderLearningCurveSVG(history, K, lang, selectedCpIdx, readaptHistory) {
    const W = 540;
    const H = 240;
    const ml = 48;
    const mr = 18;
    const mt = 34;
    const mb = 36;
    const pw = W - ml - mr;
    const ph = H - mt - mb;

    const boundPct = (Math.min(K, 8) / 8) * 100;
    const title = lang === 'en' ? 'Analytical Accuracy Trajectory' : '解析正确率学习曲线';
    const lOwn = lang === 'en' ? 'Own Partner Mean' : '原搭档均值';
    const lCross = lang === 'en' ? 'Cross-Team Mean' : '跨队交换均值';
    const lRe = lang === 'en' ? 'Re-Adapt Clone' : '副本重新磨合';

    const pts = history && history.length > 0 ? history : [{ episodes: 0, ownMean: 0.125, crossMean: 0.125 }];
    const maxEp = Math.max(100, pts[pts.length - 1].episodes);

    function xPx(ep) {
      return ml + pw * (ep / maxEp);
    }
    function yPx(pct) {
      return mt + ph * (1 - pct / 100);
    }

    let out = '<svg class="chart-svg" viewBox="0 0 ' + W + ' ' + H + '" role="img" aria-label="' + title + '">';
    out += '<rect width="' + W + '" height="' + H + '" rx="8" fill="#FAF8F4"/>';
    out += '<rect x="' + ml + '" y="' + mt + '" width="' + pw + '" height="' + ph + '" rx="4" fill="#FFFFFF" stroke="#E7E2D8"/>';
    out += '<text x="' + ml + '" y="20" font-size="12.5" font-weight="700" fill="#18212B">' + title + '</text>';

    // Compact legend without parentheses or vs
    out += '<circle cx="' + (ml + 175) + '" cy="16" r="4" fill="#1B6B85"/><text x="' + (ml + 184) + '" y="20" font-size="11" fill="#525E6D">' + lOwn + '</text>';
    out += '<circle cx="' + (ml + 295) + '" cy="16" r="4" fill="#D65A31"/><text x="' + (ml + 304) + '" y="20" font-size="11" fill="#525E6D">' + lCross + '</text>';
    if (readaptHistory && readaptHistory.length > 1) {
      out += '<circle cx="' + (ml + 415) + '" cy="16" r="4" fill="#1D7A4C"/><text x="' + (ml + 424) + '" y="20" font-size="11" fill="#525E6D">' + lRe + '</text>';
    }

    // Horizontal grid
    [0, 25, 50, 75, 100].forEach(function (pct) {
      const y = yPx(pct);
      out += '<line x1="' + ml + '" y1="' + y.toFixed(1) + '" x2="' + (ml + pw) + '" y2="' + y.toFixed(1) + '" stroke="#ECE7DD"/>';
      out += '<text x="' + (ml - 7) + '" y="' + (y + 3.5).toFixed(1) + '" text-anchor="end" font-size="10" fill="#687382">' + pct + '%</text>';
    });

    // Chance & theoretical bound lines
    const yCh = yPx(12.5);
    out += '<line x1="' + ml + '" y1="' + yCh.toFixed(1) + '" x2="' + (ml + pw) + '" y2="' + yCh.toFixed(1) + '" stroke="#9AA3AF" stroke-dasharray="2 3"/>';
    const yBd = yPx(boundPct);
    out += '<line x1="' + ml + '" y1="' + yBd.toFixed(1) + '" x2="' + (ml + pw) + '" y2="' + yBd.toFixed(1) + '" stroke="#64748B" stroke-width="1.3" stroke-dasharray="5 4"/>';

    // X ticks
    const ticks = [0, Math.round(maxEp * 0.25), Math.round(maxEp * 0.5), Math.round(maxEp * 0.75), maxEp];
    ticks.forEach(function (ep) {
      const x = xPx(ep);
      out += '<text x="' + x.toFixed(1) + '" y="' + (mt + ph + 16) + '" text-anchor="middle" font-size="10" fill="#687382">' + ep + '</text>';
    });
    out += '<text x="' + (ml + pw / 2) + '" y="' + (H - 6) + '" text-anchor="middle" font-size="10.5" fill="#525E6D">' + (lang === 'en' ? 'Episodes' : '训练回合') + '</text>';

    // Curves
    const ownLine = pts.map(function (p) { return xPx(p.episodes).toFixed(1) + ',' + yPx(p.ownMean * 100).toFixed(1); }).join(' ');
    const crossLine = pts.map(function (p) { return xPx(p.episodes).toFixed(1) + ',' + yPx(p.crossMean * 100).toFixed(1); }).join(' ');
    out += '<polyline points="' + ownLine + '" fill="none" stroke="#1B6B85" stroke-width="2.4"/>';
    out += '<polyline points="' + crossLine + '" fill="none" stroke="#D65A31" stroke-width="2.2" stroke-dasharray="4 2"/>';

    if (readaptHistory && readaptHistory.length > 1) {
      const maxRe = Math.max(100, readaptHistory[readaptHistory.length - 1].episodes);
      const reLine = readaptHistory.map(function (p) {
        const x = ml + pw * Math.min(1, p.episodes / maxEp);
        return x.toFixed(1) + ',' + yPx(p.analytical * 100).toFixed(1);
      }).join(' ');
      out += '<polyline points="' + reLine + '" fill="none" stroke="#1D7A4C" stroke-width="2.3"/>';
      void maxRe;
    }

    // Highlight selected checkpoint
    if (selectedCpIdx >= 0 && selectedCpIdx < pts.length) {
      const sp = pts[selectedCpIdx];
      const sx = xPx(sp.episodes);
      out += '<line x1="' + sx.toFixed(1) + '" y1="' + mt + '" x2="' + sx.toFixed(1) + '" y2="' + (mt + ph) + '" stroke="#C48316" stroke-width="1.6" stroke-dasharray="3 2"/>';
      out += '<circle cx="' + sx.toFixed(1) + '" cy="' + yPx(sp.ownMean * 100).toFixed(1) + '" r="4.5" fill="#1B6B85" stroke="#FFF" stroke-width="1.5"/>';
      out += '<circle cx="' + sx.toFixed(1) + '" cy="' + yPx(sp.crossMean * 100).toFixed(1) + '" r="4.5" fill="#D65A31" stroke="#FFF" stroke-width="1.5"/>';
    }

    out += '</svg>';
    return out;
  }

  root.SignalLabRenderers = {
    renderObjectSVG: renderObjectSVG,
    renderSymbolSVG: renderSymbolSVG,
    renderLearningCurveSVG: renderLearningCurveSVG
  };
})(typeof globalThis !== 'undefined' ? globalThis : this);
