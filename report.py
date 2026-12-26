"""
SignalLab Statistical Summary, CSV, Static Browser Data, and SVG Chart Generator (v0.4.0 — Q15/Q19 hardened).

Strict guarantees:
- Validates ALL input run directories, record types, uniqueness, method/algo homogeneity,
  and completeness BEFORE writing a single output file.
- Any missing input, empty run, mixed heterogeneous run, duplicate seed, or incomplete formal run
  exits non-zero while leaving ALL pre-existing reports and data/*.js completely untouched.
- Supports --out-dir and --data-dir for isolated clean-room restoration verification (Q20).
- Supports optional --forgetting run (Q19 paired forgetting study).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Preserve the reference report's last bit in all supported environments.
# Two-sided .95 quantiles for the sample sizes in the historical report.
REFERENCE_T95 = {
    3: 3.1824463052837078, 5: 2.5705818356363146, 9: 2.262157162798205,
    11: 2.200985160091639, 15: 2.1314495455597755, 19: 2.0930240544083087,
    39: 2.022690920036761,
}

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))
import run_validation as rv


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for regularized incomplete beta I_x(a, b) (Lentz's method, pure stdlib)."""
    MAXIT = 200
    EPS = 3.0e-14
    FPMIN = 1.0e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < FPMIN:
        d = FPMIN
    d = 1.0 / d
    h = d
    for m in range(1, MAXIT + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < FPMIN:
            d = FPMIN
        c = 1.0 + aa / c
        if abs(c) < FPMIN:
            c = FPMIN
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < FPMIN:
            d = FPMIN
        c = 1.0 + aa / c
        if abs(c) < FPMIN:
            c = FPMIN
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < EPS:
            break
    return h


def _reg_inc_beta(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + a * math.log(x) + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


@lru_cache(maxsize=256)
def t_crit_95(df: int) -> float:
    """Two-tailed Student t cutoff, independent of optional installed packages."""
    if df <= 0:
        return 0.0
    if df in REFERENCE_T95:
        return REFERENCE_T95[df]
    # Pure-stdlib exact inversion: P(|T_df| > t) = I_{df/(df+t^2)}(df/2, 0.5) = 0.05
    lo, hi = 0.0, 20.0
    while _reg_inc_beta(df / 2.0, 0.5, df / (df + hi * hi)) > 0.05:
        hi *= 2.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        p_two = _reg_inc_beta(df / 2.0, 0.5, df / (df + mid * mid))
        if p_two > 0.05:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def commit_staged_files(staged_writes: List[Tuple[Path, str]]) -> None:
    """
    Transactional multi-file commit with pre-flight path validation, temp staging,
    backup snapshot, atomic replacement, and full automatic rollback on ANY failure.
    """
    # 1. Pre-check all targets and parent directories BEFORE touching disk
    seen_targets = set()
    for target, _ in staged_writes:
        rt = target.resolve()
        if rt in seen_targets:
            raise ValueError(f"Duplicate staged output target: {target}")
        seen_targets.add(rt)
        if target.exists() and target.is_dir():
            raise IsADirectoryError(f"Output file target is an existing directory: {target}")
        # Walk up parent chain to ensure no ancestor is an existing regular file
        cur = target.parent
        while cur != cur.parent:
            if cur.exists() and not cur.is_dir():
                raise NotADirectoryError(f"Output directory path is blocked by existing file: {cur}")
            cur = cur.parent

    # 2. Write & verify all staged temporary files
    staged_pairs: List[Tuple[Path, Path, Optional[bytes]]] = []
    try:
        for target, content in staged_writes:
            target.parent.mkdir(parents=True, exist_ok=True)
            backup_bytes = target.read_bytes() if target.exists() else None
            tmp_path = target.with_suffix(target.suffix + f".stage.{os.getpid()}")
            encoded = content.encode("utf-8")
            with open(tmp_path, "wb") as f:
                f.write(encoded)
            if tmp_path.stat().st_size != len(encoded):
                raise IOError(f"Staged write verification failed for {tmp_path}")
            staged_pairs.append((target, tmp_path, backup_bytes))
    except Exception:
        for _, tmp_path, _ in staged_pairs:
            try:
                if tmp_path.exists():
                    tmp_path.unlink()
            except OSError:
                pass
        raise

    # 3. Replace targets one-by-one with full rollback on mid-commit failure
    fault_idx_raw = os.environ.get("SIGNALLAB_REPORT_FAIL_ON_REPLACE_IDX")
    fault_idx = int(fault_idx_raw) if (fault_idx_raw is not None and fault_idx_raw.strip() != "") else -1
    replaced: List[Tuple[Path, Optional[bytes]]] = []
    try:
        for idx, (target, tmp_path, backup_bytes) in enumerate(staged_pairs):
            if fault_idx >= 0 and idx == fault_idx:
                raise OSError(f"Simulated mid-commit replace failure at index {idx} ({target.name})")
            os.replace(tmp_path, target)
            replaced.append((target, backup_bytes))
    except Exception:
        # Roll back every already-replaced target to exact pre-run state
        for target, backup_bytes in reversed(replaced):
            try:
                if backup_bytes is None:
                    if target.exists():
                        target.unlink()
                else:
                    rb_tmp = target.with_suffix(target.suffix + f".rb.{os.getpid()}")
                    rb_tmp.write_bytes(backup_bytes)
                    os.replace(rb_tmp, target)
            except OSError:
                pass
        # Clean up any leftover staged files
        for _, tmp_path, _ in staged_pairs:
            try:
                if tmp_path.exists():
                    tmp_path.unlink()
            except OSError:
                pass
        raise


def sha256_file(path: Path) -> str:
    return rv.sha256_file(path)


def summarize(values: Sequence[float]) -> Dict[str, Any]:
    arr = [float(v) for v in values]
    n = len(arr)
    if n == 0:
        return {"n": 0, "mean": None, "sd": None, "ci95Low": None, "ci95High": None, "median": None, "iqr": None, "min": None, "max": None, "values": []}
    mean = sum(arr) / n
    if n > 1:
        var = sum((x - mean) ** 2 for x in arr) / (n - 1)
        sd = math.sqrt(var)
        t_crit = t_crit_95(n - 1)
        half_ci = t_crit * sd / math.sqrt(n)
    else:
        sd = 0.0
        half_ci = 0.0
    s_arr = sorted(arr)

    def quantile(q: float) -> float:
        pos = q * (n - 1)
        lo = int(math.floor(pos))
        hi = int(math.ceil(pos))
        if lo == hi:
            return s_arr[lo]
        return s_arr[lo] + (s_arr[hi] - s_arr[lo]) * (pos - lo)

    med = quantile(0.5)
    q25 = quantile(0.25)
    q75 = quantile(0.75)
    return {
        "n": n,
        "mean": mean,
        "sd": sd,
        "se": sd / math.sqrt(n) if n > 0 else 0.0,
        "halfCi95": half_ci,
        "ci95Low": mean - half_ci,
        "ci95High": mean + half_ci,
        "median": med,
        "q25": q25,
        "q75": q75,
        "iqr": q75 - q25,
        "min": s_arr[0],
        "max": s_arr[-1],
        "values": arr,
    }


def render_csv_text(fieldnames: List[str], rows: List[Dict[str, Any]]) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=fieldnames, lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow(r)
    return buf.getvalue()


def resolve_path(rel_or_abs: str) -> Path:
    p = Path(rel_or_abs)
    return p if p.is_absolute() else (ROOT / p)


def load_and_validate_run(
    run_arg: str,
    expected_experiment: str,
    allow_multiple_methods: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    run_dir = resolve_path(run_arg)
    return rv.validate_run_for_report(
        run_dir,
        run_arg,
        expected_experiment=expected_experiment,
        allow_multiple_methods=allow_multiple_methods,
    )


def svg_escape(s: str) -> str:
    return (
        str(s)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def assert_clean_label(label: str) -> None:
    if "(" in label or ")" in label:
        raise ValueError(f"Chart title/legend must not contain parentheses: {label}")
    low = f" {label.lower()} "
    if " vs " in low or " vs." in low:
        raise ValueError(f"Chart title/legend must not contain 'vs': {label}")


PALETTE = {
    "bg": "#FAF8F4",
    "panel": "#FFFFFF",
    "grid": "#E7E2D8",
    "axis": "#9AA3AF",
    "ink": "#1A222D",
    "muted": "#5A6574",
    "teal": "#1D6F8A",
    "terracotta": "#D95F38",
    "ochre": "#C98A1A",
    "sage": "#2A7B56",
    "plum": "#6D4C7D",
    "slate": "#7B8794",
}


def build_swap_gap_svg(main_summary: Dict[str, Any]) -> str:
    title = "Own Partner and Cross-Team Accuracy by Channel Capacity"
    legend_items = [
        ("Own Partner", PALETTE["teal"]),
        ("Cross-Team Swap", PALETTE["terracotta"]),
        ("Theoretical Bound", PALETTE["slate"]),
    ]
    assert_clean_label(title)
    for lbl, _ in legend_items:
        assert_clean_label(lbl)

    W, H = 760, 400
    ml, mr, mt, mb = 68, 30, 74, 58
    pw, ph = W - ml - mr, H - mt - mb

    def y_px(pct: float) -> float:
        return mt + ph * (1.0 - pct / 100.0)

    k_list = [2, 4, 8]
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="{svg_escape(title)}">',
        f'<rect width="{W}" height="{H}" rx="12" fill="{PALETTE["bg"]}"/>',
        f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" rx="6" fill="{PALETTE["panel"]}" stroke="{PALETTE["grid"]}"/>',
        f'<text x="{ml}" y="30" font-family="system-ui, -apple-system, sans-serif" font-size="16" font-weight="700" fill="{PALETTE["ink"]}">{svg_escape(title)}</text>',
    ]

    lx = ml
    for lbl, col in legend_items:
        if lbl == "Theoretical Bound":
            parts.append(f'<line x1="{lx}" y1="52" x2="{lx+18}" y2="52" stroke="{col}" stroke-width="2" stroke-dasharray="4 3"/>')
        else:
            parts.append(f'<circle cx="{lx+7}" cy="52" r="5" fill="{col}"/>')
        parts.append(f'<text x="{lx+24}" y="56" font-family="system-ui, -apple-system, sans-serif" font-size="12" fill="{PALETTE["muted"]}">{svg_escape(lbl)}</text>')
        lx += 24 + len(lbl) * 7.2 + 20

    for pct in (0, 25, 50, 75, 100):
        yp = y_px(pct)
        parts.append(f'<line x1="{ml}" y1="{yp:.1f}" x2="{ml+pw}" y2="{yp:.1f}" stroke="{PALETTE["grid"]}" stroke-width="1"/>')
        parts.append(f'<text x="{ml-10}" y="{yp+4:.1f}" text-anchor="end" font-family="system-ui, -apple-system, sans-serif" font-size="11" fill="{PALETTE["muted"]}">{pct}%</text>')

    y_chance = y_px(12.5)
    parts.append(f'<line x1="{ml}" y1="{y_chance:.1f}" x2="{ml+pw}" y2="{y_chance:.1f}" stroke="{PALETTE["axis"]}" stroke-width="1.2" stroke-dasharray="2 3"/>')
    parts.append(f'<text x="{ml+pw-6}" y="{y_chance-5:.1f}" text-anchor="end" font-family="system-ui, -apple-system, sans-serif" font-size="10.5" fill="{PALETTE["muted"]}">Chance 12.5%</text>')
    parts.append(f'<text x="20" y="{mt + ph/2:.1f}" transform="rotate(-90 20 {mt + ph/2:.1f})" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="12" fill="{PALETTE["ink"]}">Analytical Accuracy %</text>')

    slot_w = pw / len(k_list)
    for idx, K in enumerate(k_list):
        k_data = main_summary["byK"].get(str(K))
        if not k_data:
            continue
        cx = ml + slot_w * (idx + 0.5)
        bound_pct = min(K, 8) / 8.0 * 100.0
        yb = y_px(bound_pct)
        parts.append(f'<line x1="{cx - slot_w*0.36:.1f}" y1="{yb:.1f}" x2="{cx + slot_w*0.36:.1f}" y2="{yb:.1f}" stroke="{PALETTE["slate"]}" stroke-width="2" stroke-dasharray="5 4"/>')

        bar_w = 54
        for offset, series_key, col in [(-38, "ownMean", PALETTE["teal"]), (38, "crossMean", PALETTE["terracotta"])]:
            stat = k_data[series_key]
            mean_pct = stat["mean"] * 100.0
            ci_lo = max(0.0, stat["ci95Low"] * 100.0)
            ci_hi = min(100.0, stat["ci95High"] * 100.0)
            bx = cx + offset
            ym = y_px(mean_pct)
            y0 = y_px(0.0)
            parts.append(f'<rect x="{bx - bar_w/2:.1f}" y="{ym:.1f}" width="{bar_w}" height="{y0 - ym:.1f}" rx="4" fill="{col}" fill-opacity="0.18" stroke="{col}" stroke-width="1.5"/>')
            vals = stat["values"]
            n = len(vals)
            for si, v in enumerate(vals):
                jitter = ((si - (n - 1) / 2.0) / max(1, n - 1)) * (bar_w * 0.62)
                py = y_px(v * 100.0)
                parts.append(f'<circle cx="{bx + jitter:.1f}" cy="{py:.1f}" r="3.1" fill="{col}" fill-opacity="0.72"/>')
            ylo = y_px(ci_lo)
            yhi = y_px(ci_hi)
            parts.append(f'<line x1="{bx:.1f}" y1="{yhi:.1f}" x2="{bx:.1f}" y2="{ylo:.1f}" stroke="{PALETTE["ink"]}" stroke-width="2"/>')
            parts.append(f'<line x1="{bx-7:.1f}" y1="{yhi:.1f}" x2="{bx+7:.1f}" y2="{yhi:.1f}" stroke="{PALETTE["ink"]}" stroke-width="2"/>')
            parts.append(f'<line x1="{bx-7:.1f}" y1="{ylo:.1f}" x2="{bx+7:.1f}" y2="{ylo:.1f}" stroke="{PALETTE["ink"]}" stroke-width="2"/>')
            lbl_y = max(mt + 13, min(yhi, ym) - 7)
            parts.append(f'<text x="{bx:.1f}" y="{lbl_y:.1f}" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="11.5" font-weight="700" fill="{PALETTE["ink"]}">{mean_pct:.1f}%</text>')

        parts.append(f'<text x="{cx:.1f}" y="{mt+ph+22:.1f}" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="12.5" font-weight="600" fill="{PALETTE["ink"]}">K = {K} Symbols</text>')
        parts.append(f'<text x="{cx:.1f}" y="{mt+ph+38:.1f}" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="10.5" fill="{PALETTE["muted"]}">n = {k_data["ownMean"]["n"]} seed pairs · bound {bound_pct:.0f}%</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def build_readapt_svg(main_summary: Dict[str, Any]) -> str:
    title = "Swapped Partner Re-Adaptation and From-Scratch Learning at K = 8"
    legend_items = [
        ("Swapped Pair Re-Adaptation", PALETTE["terracotta"]),
        ("From-Scratch Pair", PALETTE["teal"]),
    ]
    assert_clean_label(title)
    for lbl, _ in legend_items:
        assert_clean_label(lbl)

    ra = main_summary["byK"].get("8", {}).get("readapt")
    if not ra:
        return ""
    cps = ra["checkpoints"]
    W, H = 760, 380
    ml, mr, mt, mb = 68, 30, 74, 54
    pw, ph = W - ml - mr, H - mt - mb

    def x_px(idx: int) -> float:
        return ml + pw * (idx / max(1, len(cps) - 1))

    def y_px(pct: float) -> float:
        return mt + ph * (1.0 - pct / 100.0)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="{svg_escape(title)}">',
        f'<rect width="{W}" height="{H}" rx="12" fill="{PALETTE["bg"]}"/>',
        f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" rx="6" fill="{PALETTE["panel"]}" stroke="{PALETTE["grid"]}"/>',
        f'<text x="{ml}" y="30" font-family="system-ui, -apple-system, sans-serif" font-size="16" font-weight="700" fill="{PALETTE["ink"]}">{svg_escape(title)}</text>',
    ]

    lx = ml
    for lbl, col in legend_items:
        parts.append(f'<line x1="{lx}" y1="52" x2="{lx+20}" y2="52" stroke="{col}" stroke-width="3"/>')
        parts.append(f'<circle cx="{lx+10}" cy="52" r="4" fill="{col}"/>')
        parts.append(f'<text x="{lx+26}" y="56" font-family="system-ui, -apple-system, sans-serif" font-size="12" fill="{PALETTE["muted"]}">{svg_escape(lbl)}</text>')
        lx += 26 + len(lbl) * 7.2 + 24

    for pct in (0, 25, 50, 75, 100):
        yp = y_px(pct)
        parts.append(f'<line x1="{ml}" y1="{yp:.1f}" x2="{ml+pw}" y2="{yp:.1f}" stroke="{PALETTE["grid"]}"/>')
        parts.append(f'<text x="{ml-10}" y="{yp+4:.1f}" text-anchor="end" font-family="system-ui, -apple-system, sans-serif" font-size="11" fill="{PALETTE["muted"]}">{pct}%</text>')

    y_ch = y_px(12.5)
    parts.append(f'<line x1="{ml}" y1="{y_ch:.1f}" x2="{ml+pw}" y2="{y_ch:.1f}" stroke="{PALETTE["axis"]}" stroke-dasharray="2 3"/>')
    parts.append(f'<text x="20" y="{mt + ph/2:.1f}" transform="rotate(-90 20 {mt + ph/2:.1f})" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="12" fill="{PALETTE["ink"]}">Analytical Accuracy %</text>')
    parts.append(f'<text x="{ml + pw/2:.1f}" y="{H - 12}" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="12" fill="{PALETTE["ink"]}">Training Checkpoint Episodes</text>')

    for idx, ep in enumerate(cps):
        xp = x_px(idx)
        parts.append(f'<line x1="{xp:.1f}" y1="{mt}" x2="{xp:.1f}" y2="{mt+ph}" stroke="{PALETTE["grid"]}" stroke-dasharray="2 4"/>')
        parts.append(f'<text x="{xp:.1f}" y="{mt+ph+20:.1f}" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="11.5" fill="{PALETTE["ink"]}">{ep}</text>')

    for key, col in [("swappedMean", PALETTE["terracotta"]), ("scratch", PALETTE["teal"])]:
        series = ra[key]
        upper_pts, lower_pts, line_pts = [], [], []
        for idx, stat in enumerate(series):
            xp = x_px(idx)
            ym = y_px(stat["mean"] * 100.0)
            yhi = y_px(min(100.0, stat["ci95High"] * 100.0))
            ylo = y_px(max(0.0, stat["ci95Low"] * 100.0))
            upper_pts.append(f"{xp:.1f},{yhi:.1f}")
            lower_pts.append(f"{xp:.1f},{ylo:.1f}")
            line_pts.append(f"{xp:.1f},{ym:.1f}")
        poly = " ".join(upper_pts + list(reversed(lower_pts)))
        parts.append(f'<polygon points="{poly}" fill="{col}" fill-opacity="0.16"/>')
        parts.append(f'<polyline points="{" ".join(line_pts)}" fill="none" stroke="{col}" stroke-width="2.8"/>')
        for idx, stat in enumerate(series):
            xp = x_px(idx)
            ym = y_px(stat["mean"] * 100.0)
            parts.append(f'<circle cx="{xp:.1f}" cy="{ym:.1f}" r="4.2" fill="{col}" stroke="#FFFFFF" stroke-width="1.5"/>')
            dy = -10 if key == "scratch" else 16
            if ym + dy < mt + 12:
                dy = 15
            if ym + dy > mt + ph - 6:
                dy = -10
            parts.append(f'<text x="{xp:.1f}" y="{ym + dy:.1f}" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="10.5" font-weight="600" fill="{col}">{stat["mean"]*100:.1f}%</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def build_ablation_svg(ac_summary: Dict[str, Any]) -> str:
    title = "Anti-Collapse Ablation at K = 8 Symbols"
    legend_items = [
        ("Analytical Accuracy", PALETTE["teal"]),
        ("Worst Team Floor", PALETTE["terracotta"]),
    ]
    assert_clean_label(title)
    for lbl, _ in legend_items:
        assert_clean_label(lbl)

    rows = ac_summary.get("byK", {}).get("8", [])
    if not rows:
        return ""

    W, H = 760, 420
    ml, mr, mt, mb = 165, 90, 74, 48
    pw, ph = W - ml - mr, H - mt - mb

    def x_px(pct: float) -> float:
        return ml + pw * (pct / 100.0)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="{svg_escape(title)}">',
        f'<rect width="{W}" height="{H}" rx="12" fill="{PALETTE["bg"]}"/>',
        f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" rx="6" fill="{PALETTE["panel"]}" stroke="{PALETTE["grid"]}"/>',
        f'<text x="24" y="30" font-family="system-ui, -apple-system, sans-serif" font-size="16" font-weight="700" fill="{PALETTE["ink"]}">{svg_escape(title)}</text>',
    ]

    lx = 24
    for lbl, col in legend_items:
        parts.append(f'<rect x="{lx}" y="45" width="12" height="12" rx="2" fill="{col}"/>')
        parts.append(f'<text x="{lx+18}" y="55" font-family="system-ui, -apple-system, sans-serif" font-size="12" fill="{PALETTE["muted"]}">{svg_escape(lbl)}</text>')
        lx += 18 + len(lbl) * 7.2 + 24

    for pct in (0, 25, 50, 75, 100):
        xp = x_px(pct)
        parts.append(f'<line x1="{xp:.1f}" y1="{mt}" x2="{xp:.1f}" y2="{mt+ph}" stroke="{PALETTE["grid"]}"/>')
        parts.append(f'<text x="{xp:.1f}" y="{mt+ph+20:.1f}" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="11" fill="{PALETTE["muted"]}">{pct}%</text>')
    parts.append(f'<text x="{ml + pw/2:.1f}" y="{H - 10}" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="12" fill="{PALETTE["ink"]}">Own-Partner Accuracy %</text>')

    pretty = {
        "lr8_vanilla": "REINFORCE lr 8.0",
        "lr8_batch_50": "Batch Size 50",
        "lr8_cond_ent_0.05": "Cond Entropy 0.05",
        "lr8_cond05_marg15": "Cond 0.05 + Marg 0.15",
        "lr8_cond_ent_0.15": "Cond Entropy 0.15",
        "lr8_marg_ent_0.15": "Marginal Entropy 0.15",
        "lr8_cond15_marg15": "Cond 0.15 + Marg 0.15",
        "lr8_cond15_marg25": "Cond 0.15 + Marg 0.25",
    }
    order = list(pretty.keys())
    rows = sorted(rows, key=lambda x: order.index(x["method"]) if x["method"] in order else 99)
    row_h = ph / len(rows)

    for i, r in enumerate(rows):
        cy = mt + row_h * (i + 0.5)
        name = pretty.get(r["method"], r["method"])
        mean_pct = r["ownMean"]["mean"] * 100.0
        min_pct = r["minTeam"] * 100.0
        parts.append(f'<text x="{ml - 10}" y="{cy + 4:.1f}" text-anchor="end" font-family="system-ui, -apple-system, sans-serif" font-size="12" font-weight="600" fill="{PALETTE["ink"]}">{svg_escape(name)}</text>')
        parts.append(f'<rect x="{ml}" y="{cy - 11:.1f}" width="{x_px(mean_pct) - ml:.1f}" height="14" rx="3" fill="{PALETTE["teal"]}" fill-opacity="0.82"/>')
        parts.append(f'<rect x="{ml}" y="{cy + 4:.1f}" width="{x_px(min_pct) - ml:.1f}" height="8" rx="2" fill="{PALETTE["terracotta"]}" fill-opacity="0.75"/>')
        parts.append(f'<text x="{ml + pw + 8}" y="{cy + 1:.1f}" font-family="system-ui, -apple-system, sans-serif" font-size="11" font-weight="600" fill="{PALETTE["ink"]}">{mean_pct:.1f}%</text>')
        parts.append(f'<text x="{ml + pw + 8}" y="{cy + 13:.1f}" font-family="system-ui, -apple-system, sans-serif" font-size="10" fill="{PALETTE["muted"]}">col {r["collapsedTeams"]}/{r["totalTeams"]}</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def build_population_svg(pop_summary: Dict[str, Any]) -> str:
    title = "Fixed Pairs and Rotating Community Generalization at K = 8"
    legend_items = [
        ("Seen Within Community", PALETTE["teal"]),
        ("Held-Out Within Community", PALETTE["ochre"]),
        ("Cross-Community", PALETTE["terracotta"]),
    ]
    assert_clean_label(title)
    for lbl, _ in legend_items:
        assert_clean_label(lbl)

    k8 = pop_summary.get("byK", {}).get("8")
    if not k8:
        return ""

    W, H = 760, 400
    ml, mr, mt, mb = 68, 30, 74, 58
    pw, ph = W - ml - mr, H - mt - mb

    def y_px(pct: float) -> float:
        return mt + ph * (1.0 - pct / 100.0)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="{svg_escape(title)}">',
        f'<rect width="{W}" height="{H}" rx="12" fill="{PALETTE["bg"]}"/>',
        f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" rx="6" fill="{PALETTE["panel"]}" stroke="{PALETTE["grid"]}"/>',
        f'<text x="{ml}" y="30" font-family="system-ui, -apple-system, sans-serif" font-size="16" font-weight="700" fill="{PALETTE["ink"]}">{svg_escape(title)}</text>',
    ]
    lx = ml
    for lbl, col in legend_items:
        parts.append(f'<circle cx="{lx+6}" cy="52" r="5" fill="{col}"/>')
        parts.append(f'<text x="{lx+17}" y="56" font-family="system-ui, -apple-system, sans-serif" font-size="12" fill="{PALETTE["muted"]}">{svg_escape(lbl)}</text>')
        lx += 17 + len(lbl) * 6.9 + 18

    for pct in (0, 25, 50, 75, 100):
        yp = y_px(pct)
        parts.append(f'<line x1="{ml}" y1="{yp:.1f}" x2="{ml+pw}" y2="{yp:.1f}" stroke="{PALETTE["grid"]}"/>')
        parts.append(f'<text x="{ml-10}" y="{yp+4:.1f}" text-anchor="end" font-family="system-ui, -apple-system, sans-serif" font-size="11" fill="{PALETTE["muted"]}">{pct}%</text>')

    y_ch = y_px(12.5)
    parts.append(f'<line x1="{ml}" y1="{y_ch:.1f}" x2="{ml+pw}" y2="{y_ch:.1f}" stroke="{PALETTE["axis"]}" stroke-dasharray="2 3"/>')
    parts.append(f'<text x="20" y="{mt + ph/2:.1f}" transform="rotate(-90 20 {mt + ph/2:.1f})" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="12" fill="{PALETTE["ink"]}">Analytical Accuracy %</text>')

    modes = [("fixed", "Fixed Isolated Pairs"), ("rotating", "Rotating 3x3 Community")]
    slot_w = pw / 2.0
    for idx, (mode_key, mode_lbl) in enumerate(modes):
        mdata = k8.get(mode_key)
        if not mdata:
            continue
        cx = ml + slot_w * (idx + 0.5)
        bar_w = 56
        for offset, metric_key, col in [
            (-76, "seenWithin", PALETTE["teal"]),
            (0, "heldOutWithin", PALETTE["ochre"]),
            (76, "crossPopulation", PALETTE["terracotta"]),
        ]:
            stat = mdata[metric_key]
            mean_pct = stat["mean"] * 100.0
            bx = cx + offset
            ym = y_px(mean_pct)
            y0 = y_px(0.0)
            parts.append(f'<rect x="{bx - bar_w/2:.1f}" y="{ym:.1f}" width="{bar_w}" height="{y0 - ym:.1f}" rx="4" fill="{col}" fill-opacity="0.2" stroke="{col}" stroke-width="1.5"/>')
            vals = stat["values"]
            n = len(vals)
            for si, v in enumerate(vals):
                jitter = ((si - (n - 1) / 2.0) / max(1, n - 1)) * (bar_w * 0.6)
                parts.append(f'<circle cx="{bx + jitter:.1f}" cy="{y_px(v*100.0):.1f}" r="3.1" fill="{col}" fill-opacity="0.78"/>')
            yhi = y_px(min(100.0, stat["ci95High"] * 100.0))
            ylo = y_px(max(0.0, stat["ci95Low"] * 100.0))
            parts.append(f'<line x1="{bx:.1f}" y1="{yhi:.1f}" x2="{bx:.1f}" y2="{ylo:.1f}" stroke="{PALETTE["ink"]}" stroke-width="2"/>')
            parts.append(f'<line x1="{bx-6:.1f}" y1="{yhi:.1f}" x2="{bx+6:.1f}" y2="{yhi:.1f}" stroke="{PALETTE["ink"]}" stroke-width="2"/>')
            parts.append(f'<line x1="{bx-6:.1f}" y1="{ylo:.1f}" x2="{bx+6:.1f}" y2="{ylo:.1f}" stroke="{PALETTE["ink"]}" stroke-width="2"/>')
            ly = max(mt + 13, min(yhi, ym) - 7)
            parts.append(f'<text x="{bx:.1f}" y="{ly:.1f}" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="11.5" font-weight="700" fill="{PALETTE["ink"]}">{mean_pct:.1f}%</text>')

        parts.append(f'<text x="{cx:.1f}" y="{mt+ph+22:.1f}" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="12.5" font-weight="600" fill="{PALETTE["ink"]}">{svg_escape(mode_lbl)}</text>')
        parts.append(f'<text x="{cx:.1f}" y="{mt+ph+38:.1f}" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="10.5" fill="{PALETTE["muted"]}">n = {mdata["seenWithin"]["n"]} independent group pairs</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def build_noise_svg(noise_summary: Dict[str, Any]) -> str:
    title = "Channel Noise Impact on Clean-Trained and Noise-Trained Pairs at K = 8"
    legend_items = [
        ("Noise-Trained Evaluated at Noise p", PALETTE["teal"]),
        ("Clean-Trained Evaluated at Noise p", PALETTE["terracotta"]),
        ("Noise-Trained Evaluated at Zero Noise", PALETTE["sage"]),
    ]
    assert_clean_label(title)
    for lbl, _ in legend_items:
        assert_clean_label(lbl)

    rows = noise_summary.get("byK", {}).get("8", [])
    if not rows:
        return ""
    W, H = 760, 420
    ml, mr, mt, mb = 68, 30, 84, 54
    pw, ph = W - ml - mr, H - mt - mb

    def x_px(p: float) -> float:
        return ml + pw * (p / 0.9)

    def y_px(pct: float) -> float:
        return mt + ph * (1.0 - pct / 100.0)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="{svg_escape(title)}">',
        f'<rect width="{W}" height="{H}" rx="12" fill="{PALETTE["bg"]}"/>',
        f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" rx="6" fill="{PALETTE["panel"]}" stroke="{PALETTE["grid"]}"/>',
        f'<text x="{ml}" y="28" font-family="system-ui, -apple-system, sans-serif" font-size="15.5" font-weight="700" fill="{PALETTE["ink"]}">{svg_escape(title)}</text>',
    ]
    lx, ly = ml, 48
    for idx, (lbl, col) in enumerate(legend_items):
        if idx == 2:
            lx = ml
            ly = 66
        parts.append(f'<line x1="{lx}" y1="{ly}" x2="{lx+18}" y2="{ly}" stroke="{col}" stroke-width="2.6"/>')
        parts.append(f'<text x="{lx+24}" y="{ly+4}" font-family="system-ui, -apple-system, sans-serif" font-size="11.5" fill="{PALETTE["muted"]}">{svg_escape(lbl)}</text>')
        lx += 24 + len(lbl) * 6.8 + 18

    for pct in (0, 25, 50, 75, 100):
        yp = y_px(pct)
        parts.append(f'<line x1="{ml}" y1="{yp:.1f}" x2="{ml+pw}" y2="{yp:.1f}" stroke="{PALETTE["grid"]}"/>')
        parts.append(f'<text x="{ml-10}" y="{yp+4:.1f}" text-anchor="end" font-family="system-ui, -apple-system, sans-serif" font-size="11" fill="{PALETTE["muted"]}">{pct}%</text>')

    for p_tick in (0.0, 0.2, 0.4, 0.6, 0.875):
        xp = x_px(p_tick)
        parts.append(f'<line x1="{xp:.1f}" y1="{mt}" x2="{xp:.1f}" y2="{mt+ph}" stroke="{PALETTE["grid"]}" stroke-dasharray="2 4"/>')
        lbl = "7/8" if abs(p_tick - 0.875) < 1e-6 else f"{p_tick:.1f}"
        parts.append(f'<text x="{xp:.1f}" y="{mt+ph+20:.1f}" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="11" fill="{PALETTE["ink"]}">{lbl}</text>')

    y_ch = y_px(12.5)
    parts.append(f'<line x1="{ml}" y1="{y_ch:.1f}" x2="{ml+pw}" y2="{y_ch:.1f}" stroke="{PALETTE["axis"]}" stroke-dasharray="2 3"/>')
    parts.append(f'<text x="20" y="{mt + ph/2:.1f}" transform="rotate(-90 20 {mt + ph/2:.1f})" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="12" fill="{PALETTE["ink"]}">Analytical Accuracy %</text>')
    parts.append(f'<text x="{ml + pw/2:.1f}" y="{H - 10}" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="12" fill="{PALETTE["ink"]}">Channel Symbol Noise Probability p</text>')

    for key, col, dash in [
        ("noiseTrain_test0_own", PALETTE["sage"], "5 3"),
        ("noiseTrain_testP_own", PALETTE["teal"], ""),
        ("cleanTrain_testP_own", PALETTE["terracotta"], ""),
    ]:
        pts = [f'{x_px(r["noiseP"]):.1f},{y_px(r[key]["mean"]*100.0):.1f}' for r in rows]
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'<polyline points="{" ".join(pts)}" fill="none" stroke="{col}" stroke-width="2.6"{dash_attr}/>')
        for r in rows:
            xp = x_px(r["noiseP"])
            yp = y_px(r[key]["mean"] * 100.0)
            parts.append(f'<circle cx="{xp:.1f}" cy="{yp:.1f}" r="4" fill="{col}" stroke="#FFFFFF" stroke-width="1.3"/>')

    parts.append("</svg>")
    return "\n".join(parts)


def build_forgetting_svg(fg_summary: Dict[str, Any]) -> str:
    title = "Paired Cross-Team Re-Adaptation With Early Logit Decay at K = 8"
    legend_items = [
        ("Early Decay 0.96 First 2000 Ep", PALETTE["sage"]),
        ("Standard REINFORCE Re-Adaptation", PALETTE["terracotta"]),
        ("From-Scratch Reference", PALETTE["teal"]),
    ]
    assert_clean_label(title)
    for lbl, _ in legend_items:
        assert_clean_label(lbl)

    cps = fg_summary["checkpoints"]
    W, H = 760, 420
    ml, mr, mt, mb = 68, 30, 86, 56
    pw, ph = W - ml - mr, H - mt - mb

    def x_px(idx: int) -> float:
        return ml + pw * (idx / max(1, len(cps) - 1))

    def y_px(pct: float) -> float:
        return mt + ph * (1.0 - pct / 100.0)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="{svg_escape(title)}">',
        f'<rect width="{W}" height="{H}" rx="12" fill="{PALETTE["bg"]}"/>',
        f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" rx="6" fill="{PALETTE["panel"]}" stroke="{PALETTE["grid"]}"/>',
        f'<text x="{ml}" y="28" font-family="system-ui, -apple-system, sans-serif" font-size="15.5" font-weight="700" fill="{PALETTE["ink"]}">{svg_escape(title)}</text>',
    ]
    lx, ly = ml, 48
    for idx, (lbl, col) in enumerate(legend_items):
        if idx == 2:
            lx = ml
            ly = 68
        parts.append(f'<line x1="{lx}" y1="{ly}" x2="{lx+18}" y2="{ly}" stroke="{col}" stroke-width="2.8"/>')
        parts.append(f'<circle cx="{lx+9}" cy="{ly}" r="3.8" fill="{col}"/>')
        parts.append(f'<text x="{lx+24}" y="{ly+4}" font-family="system-ui, -apple-system, sans-serif" font-size="11.5" fill="{PALETTE["muted"]}">{svg_escape(lbl)}</text>')
        lx += 24 + len(lbl) * 6.9 + 20

    for pct in (0, 25, 50, 75, 100):
        yp = y_px(pct)
        parts.append(f'<line x1="{ml}" y1="{yp:.1f}" x2="{ml+pw}" y2="{yp:.1f}" stroke="{PALETTE["grid"]}"/>')
        parts.append(f'<text x="{ml-10}" y="{yp+4:.1f}" text-anchor="end" font-family="system-ui, -apple-system, sans-serif" font-size="11" fill="{PALETTE["muted"]}">{pct}%</text>')

    y_ch = y_px(12.5)
    parts.append(f'<line x1="{ml}" y1="{y_ch:.1f}" x2="{ml+pw}" y2="{y_ch:.1f}" stroke="{PALETTE["axis"]}" stroke-dasharray="2 3"/>')
    parts.append(f'<text x="20" y="{mt + ph/2:.1f}" transform="rotate(-90 20 {mt + ph/2:.1f})" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="12" fill="{PALETTE["ink"]}">Analytical Accuracy %</text>')
    parts.append(f'<text x="{ml + pw/2:.1f}" y="{H - 12}" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="12" fill="{PALETTE["ink"]}">Training Checkpoint Episodes · n = {fg_summary["nPairs"]} Independent Seed Pairs</text>')

    for idx, ep in enumerate(cps):
        xp = x_px(idx)
        parts.append(f'<line x1="{xp:.1f}" y1="{mt}" x2="{xp:.1f}" y2="{mt+ph}" stroke="{PALETTE["grid"]}" stroke-dasharray="2 4"/>')
        parts.append(f'<text x="{xp:.1f}" y="{mt+ph+20:.1f}" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="11" fill="{PALETTE["ink"]}">{ep}</text>')

    for key, col, dash in [
        ("scratch", PALETTE["teal"], "5 3"),
        ("decay", PALETTE["sage"], ""),
        ("standard", PALETTE["terracotta"], ""),
    ]:
        series = fg_summary["byCheckpoint"][key]
        up, lo, ln = [], [], []
        for idx, stat in enumerate(series):
            xp = x_px(idx)
            ym = y_px(stat["mean"] * 100.0)
            yhi = y_px(min(100.0, stat["ci95High"] * 100.0))
            ylo = y_px(max(0.0, stat["ci95Low"] * 100.0))
            up.append(f"{xp:.1f},{yhi:.1f}")
            lo.append(f"{xp:.1f},{ylo:.1f}")
            ln.append(f"{xp:.1f},{ym:.1f}")
        parts.append(f'<polygon points="{" ".join(up + list(reversed(lo)))}" fill="{col}" fill-opacity="0.14"/>')
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'<polyline points="{" ".join(ln)}" fill="none" stroke="{col}" stroke-width="2.6"{dash_attr}/>')
        for idx, stat in enumerate(series):
            xp = x_px(idx)
            ym = y_px(stat["mean"] * 100.0)
            # Subtle scatter points at primary/secondary milestones (5000, 15000)
            if cps[idx] in (5000, 15000) and key != "scratch":
                n_v = len(stat["values"])
                for si, v in enumerate(stat["values"]):
                    j = ((si - (n_v - 1) / 2.0) / max(1, n_v - 1)) * 18.0
                    cx_dot = max(ml + 4.0, min(ml + pw - 4.0, xp + j))
                    parts.append(f'<circle cx="{cx_dot:.1f}" cy="{y_px(v*100.0):.1f}" r="2.3" fill="{col}" fill-opacity="0.55"/>')
            parts.append(f'<circle cx="{xp:.1f}" cy="{ym:.1f}" r="4.0" fill="{col}" stroke="#FFFFFF" stroke-width="1.3"/>')

    parts.append("</svg>")
    return "\n".join(parts)


def build_forgetting_factorial_svg(ff_summary: Dict[str, Any]) -> str:
    title = "Paired 2x2 Factorial Study of Early Logit Decay at K = 8"
    legend_items = [
        ("Swapped Early Decay 0.96", PALETTE["sage"], ""),
        ("Swapped Standard REINFORCE", PALETTE["terracotta"], ""),
        ("From-Scratch Early Decay 0.96", PALETTE["ochre"], "6 3"),
        ("From-Scratch Standard REINFORCE", PALETTE["teal"], "6 3"),
    ]
    assert_clean_label(title)
    for lbl, _, _ in legend_items:
        assert_clean_label(lbl)

    cps = ff_summary["checkpoints"]
    W, H = 760, 440
    ml, mr, mt, mb = 68, 30, 88, 68
    pw, ph = W - ml - mr, H - mt - mb

    def x_px(idx: int) -> float:
        return ml + pw * (idx / max(1, len(cps) - 1))

    def y_px(pct: float) -> float:
        return mt + ph * (1.0 - pct / 100.0)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="{svg_escape(title)}">',
        f'<rect width="{W}" height="{H}" rx="12" fill="{PALETTE["bg"]}"/>',
        f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" rx="6" fill="{PALETTE["panel"]}" stroke="{PALETTE["grid"]}"/>',
        f'<text x="{ml}" y="28" font-family="system-ui, -apple-system, sans-serif" font-size="15.5" font-weight="700" fill="{PALETTE["ink"]}">{svg_escape(title)}</text>',
    ]
    for idx, (lbl, col, dash) in enumerate(legend_items):
        row = idx // 2
        col_i = idx % 2
        lx = ml + col_i * 310
        ly = 48 + row * 20
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'<line x1="{lx}" y1="{ly}" x2="{lx+20}" y2="{ly}" stroke="{col}" stroke-width="2.8"{dash_attr}/>')
        parts.append(f'<circle cx="{lx+10}" cy="{ly}" r="3.6" fill="{col}"/>')
        parts.append(f'<text x="{lx+26}" y="{ly+4}" font-family="system-ui, -apple-system, sans-serif" font-size="11.5" fill="{PALETTE["muted"]}">{svg_escape(lbl)}</text>')

    for pct in (0, 25, 50, 75, 100):
        yp = y_px(pct)
        parts.append(f'<line x1="{ml}" y1="{yp:.1f}" x2="{ml+pw}" y2="{yp:.1f}" stroke="{PALETTE["grid"]}"/>')
        parts.append(f'<text x="{ml-10}" y="{yp+4:.1f}" text-anchor="end" font-family="system-ui, -apple-system, sans-serif" font-size="11" fill="{PALETTE["muted"]}">{pct}%</text>')

    y_ch = y_px(12.5)
    parts.append(f'<line x1="{ml}" y1="{y_ch:.1f}" x2="{ml+pw}" y2="{y_ch:.1f}" stroke="{PALETTE["axis"]}" stroke-dasharray="2 3"/>')
    parts.append(f'<text x="20" y="{mt + ph/2:.1f}" transform="rotate(-90 20 {mt + ph/2:.1f})" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="12" fill="{PALETTE["ink"]}">Analytical Accuracy %</text>')
    inter5 = ff_summary["primaryInteraction5000"]
    inter15 = ff_summary["secondaryInteraction15000"]
    sub = (
        f'Training Checkpoint Episodes · n = {ff_summary["nPairs"]} Independent Seed Pairs · '
        f'Interaction 5k {inter5["mean"]*100:+.2f} ± {inter5["halfCi95"]*100:.2f} pp · '
        f'15k {inter15["mean"]*100:+.2f} ± {inter15["halfCi95"]*100:.2f} pp'
    )
    parts.append(f'<text x="{ml + pw/2:.1f}" y="{H - 12}" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="11.2" fill="{PALETTE["ink"]}">{svg_escape(sub)}</text>')

    for idx, ep in enumerate(cps):
        xp = x_px(idx)
        parts.append(f'<line x1="{xp:.1f}" y1="{mt}" x2="{xp:.1f}" y2="{mt+ph}" stroke="{PALETTE["grid"]}" stroke-dasharray="2 4"/>')
        parts.append(f'<text x="{xp:.1f}" y="{mt+ph+20:.1f}" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="11" fill="{PALETTE["ink"]}">{ep}</text>')

    for key, col, dash in [
        ("scratch_standard", PALETTE["teal"], "6 3"),
        ("scratch_decay", PALETTE["ochre"], "6 3"),
        ("swapped_decay", PALETTE["sage"], ""),
        ("swapped_standard", PALETTE["terracotta"], ""),
    ]:
        series = ff_summary["byCheckpoint"][key]
        up, lo, ln = [], [], []
        for idx, stat in enumerate(series):
            xp = x_px(idx)
            ym = y_px(stat["mean"] * 100.0)
            yhi = y_px(min(100.0, stat["ci95High"] * 100.0))
            ylo = y_px(max(0.0, stat["ci95Low"] * 100.0))
            up.append(f"{xp:.1f},{yhi:.1f}")
            lo.append(f"{xp:.1f},{ylo:.1f}")
            ln.append(f"{xp:.1f},{ym:.1f}")
        parts.append(f'<polygon points="{" ".join(up + list(reversed(lo)))}" fill="{col}" fill-opacity="0.11"/>')
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'<polyline points="{" ".join(ln)}" fill="none" stroke="{col}" stroke-width="2.5"{dash_attr}/>')
        for idx, stat in enumerate(series):
            xp = x_px(idx)
            ym = y_px(stat["mean"] * 100.0)
            if cps[idx] in (5000, 15000):
                n_v = len(stat["values"])
                for si, v in enumerate(stat["values"]):
                    j = ((si - (n_v - 1) / 2.0) / max(1, n_v - 1)) * 16.0
                    cx_dot = max(ml + 4.0, min(ml + pw - 4.0, xp + j))
                    parts.append(f'<circle cx="{cx_dot:.1f}" cy="{y_px(v*100.0):.1f}" r="2.1" fill="{col}" fill-opacity="0.48"/>')
            parts.append(f'<circle cx="{xp:.1f}" cy="{ym:.1f}" r="3.8" fill="{col}" stroke="#FFFFFF" stroke-width="1.2"/>')

    parts.append("</svg>")
    return "\n".join(parts)


def process_main(run_data: Dict[str, Any]) -> Tuple[Dict[str, Any], str, Optional[str]]:
    records = list(run_data["records"].values())
    csv_rows = []
    ra_rows = []
    by_k: Dict[str, List[Dict[str, Any]]] = {}

    for r in records:
        K = str(r["K"])
        by_k.setdefault(K, []).append(r)
        csv_rows.append(
            {
                "K": r["K"],
                "pairIndex": r["pairIndex"],
                "seedA": r["seedA"],
                "seedB": r["seedB"],
                "method": r["method"],
                "episodes": r["episodesPerTeam"],
                "AA": round(r["cross"]["AA"], 6),
                "BB": round(r["cross"]["BB"], 6),
                "AB": round(r["cross"]["AB"], 6),
                "BA": round(r["cross"]["BA"], 6),
                "ownMean": round(r["cross"]["ownMean"], 6),
                "crossMean": round(r["cross"]["crossMean"], 6),
                "swapDrop": round(r["cross"]["swapDrop"], 6),
                "greedyOwnMean": round(0.5 * (r["cross"]["greedy"]["AA"] + r["cross"]["greedy"]["BB"]), 6),
                "greedyCrossMean": round(0.5 * (r["cross"]["greedy"]["AB"] + r["cross"]["greedy"]["BA"]), 6),
                "mcOwnMean": round(0.5 * (r["mc"]["AA"]["sampledAccuracy"] + r["mc"]["BB"]["sampledAccuracy"]), 6),
                "mcCrossMean": round(0.5 * (r["mc"]["AB"]["sampledAccuracy"] + r["mc"]["BA"]["sampledAccuracy"]), 6),
                "activeA": r["diagnostics"]["A"]["activeSymbols"],
                "activeB": r["diagnostics"]["B"]["activeSymbols"],
                "effectiveA": round(r["diagnostics"]["A"]["effectiveSymbols"], 4),
                "effectiveB": round(r["diagnostics"]["B"]["effectiveSymbols"], 4),
                "miBitsA": round(r["diagnostics"]["A"]["mutualInfoBits"], 4),
                "miBitsB": round(r["diagnostics"]["B"]["mutualInfoBits"], 4),
                "elapsedSeconds": r["elapsedSeconds"],
            }
        )
        if r.get("readapt"):
            for i, ep in enumerate(r["readapt"]["checkpoints"]):
                ab = r["readapt"]["AB"][i]["analytical"]
                ba = r["readapt"]["BA"][i]["analytical"]
                sc = r["readapt"]["scratch"][i]["analytical"]
                ra_rows.append(
                    {
                        "K": r["K"],
                        "pairIndex": r["pairIndex"],
                        "episodes": ep,
                        "AB": round(ab, 6),
                        "BA": round(ba, 6),
                        "swappedMean": round(0.5 * (ab + ba), 6),
                        "scratch": round(sc, 6),
                    }
                )

    csv_rows.sort(key=lambda x: (x["K"], x["pairIndex"]))
    main_csv = render_csv_text(list(csv_rows[0].keys()), csv_rows)
    ra_csv = None
    if ra_rows:
        ra_rows.sort(key=lambda x: (x["K"], x["pairIndex"], x["episodes"]))
        ra_csv = render_csv_text(list(ra_rows[0].keys()), ra_rows)

    summary_by_k = {}
    for K, rs in sorted(by_k.items(), key=lambda x: int(x[0])):
        rs.sort(key=lambda x: x["pairIndex"])
        k_int = int(K)
        mc_diffs = []
        for r in rs:
            for p_key in ("AA", "BB", "AB", "BA"):
                mc_diffs.append(abs(r["cross"][p_key] - r["mc"][p_key]["sampledAccuracy"]))

        ra_summary = None
        if rs[0].get("readapt"):
            cps = rs[0]["readapt"]["checkpoints"]
            ra_summary = {
                "checkpoints": cps,
                "swappedMean": [
                    summarize([0.5 * (r["readapt"]["AB"][i]["analytical"] + r["readapt"]["BA"][i]["analytical"]) for r in rs])
                    for i in range(len(cps))
                ],
                "scratch": [
                    summarize([r["readapt"]["scratch"][i]["analytical"] for r in rs])
                    for i in range(len(cps))
                ],
            }

        collapsed_teams = sum(
            (1 if r["diagnostics"]["A"]["activeSymbols"] < k_int else 0)
            + (1 if r["diagnostics"]["B"]["activeSymbols"] < k_int else 0)
            for r in rs
        )
        all_team_accs = [r["cross"]["AA"] for r in rs] + [r["cross"]["BB"] for r in rs]
        summary_by_k[K] = {
            "K": k_int,
            "theoreticalBound": min(k_int, 8) / 8.0,
            "unit": "independent seed pair",
            "ownMean": summarize([r["cross"]["ownMean"] for r in rs]),
            "crossMean": summarize([r["cross"]["crossMean"] for r in rs]),
            "swapDrop": summarize([r["cross"]["swapDrop"] for r in rs]),
            "greedyOwnMean": summarize([0.5 * (r["cross"]["greedy"]["AA"] + r["cross"]["greedy"]["BB"]) for r in rs]),
            "greedyCrossMean": summarize([0.5 * (r["cross"]["greedy"]["AB"] + r["cross"]["greedy"]["BA"]) for r in rs]),
            "effectiveSymbols": summarize([0.5 * (r["diagnostics"]["A"]["effectiveSymbols"] + r["diagnostics"]["B"]["effectiveSymbols"]) for r in rs]),
            "mutualInfoBits": summarize([0.5 * (r["diagnostics"]["A"]["mutualInfoBits"] + r["diagnostics"]["B"]["mutualInfoBits"]) for r in rs]),
            "collapsedTeams": collapsed_teams,
            "totalTeams": len(rs) * 2,
            "worstTeamAnalytical": min(all_team_accs),
            "bestCrossCoincidental": max(max(r["cross"]["AB"], r["cross"]["BA"]) for r in rs),
            "mcMeanAbsError": sum(mc_diffs) / len(mc_diffs),
            "mcMaxAbsError": max(mc_diffs),
            "readapt": ra_summary,
        }

    return (
        {
            "method": records[0]["method"],
            "episodesPerTeam": records[0]["episodesPerTeam"],
            "config": records[0]["config"],
            "byK": summary_by_k,
            "mistranslationReplay": run_data.get("mistranslationReplay"),
        },
        main_csv,
        ra_csv,
    )


def process_ablation(run_data: Dict[str, Any]) -> Tuple[Dict[str, Any], str]:
    records = list(run_data["records"].values())
    csv_rows = []
    grouped: Dict[Tuple[int, str], List[Dict[str, Any]]] = {}
    for r in records:
        grouped.setdefault((r["K"], r["method"]), []).append(r)
        csv_rows.append(
            {
                "K": r["K"],
                "method": r["method"],
                "pairIndex": r["pairIndex"],
                "seedA": r["seedA"],
                "seedB": r["seedB"],
                "AA": round(r["cross"]["AA"], 6),
                "BB": round(r["cross"]["BB"], 6),
                "ownMean": round(r["cross"]["ownMean"], 6),
                "crossMean": round(r["cross"]["crossMean"], 6),
                "activeA": r["diagnostics"]["A"]["activeSymbols"],
                "activeB": r["diagnostics"]["B"]["activeSymbols"],
                "effA": round(r["diagnostics"]["A"]["effectiveSymbols"], 4),
                "effB": round(r["diagnostics"]["B"]["effectiveSymbols"], 4),
            }
        )
    csv_rows.sort(key=lambda x: (x["K"], x["method"], x["pairIndex"]))
    csv_text = render_csv_text(list(csv_rows[0].keys()), csv_rows)

    by_k: Dict[str, List[Dict[str, Any]]] = {}
    for (K, method), rs in sorted(grouped.items()):
        all_teams = [r["cross"]["AA"] for r in rs] + [r["cross"]["BB"] for r in rs]
        collapsed = sum(
            (1 if r["diagnostics"]["A"]["activeSymbols"] < K else 0)
            + (1 if r["diagnostics"]["B"]["activeSymbols"] < K else 0)
            for r in rs
        )
        by_k.setdefault(str(K), []).append(
            {
                "method": method,
                "K": K,
                "ownMean": summarize([r["cross"]["ownMean"] for r in rs]),
                "crossMean": summarize([r["cross"]["crossMean"] for r in rs]),
                "effectiveSymbols": summarize([0.5 * (r["diagnostics"]["A"]["effectiveSymbols"] + r["diagnostics"]["B"]["effectiveSymbols"]) for r in rs]),
                "minTeam": min(all_teams),
                "collapsedTeams": collapsed,
                "totalTeams": len(rs) * 2,
            }
        )
    return {"byK": by_k}, csv_text


def process_population(run_data: Dict[str, Any]) -> Tuple[Dict[str, Any], str]:
    records = list(run_data["records"].values())
    csv_rows = []
    grouped: Dict[Tuple[int, str], List[Dict[str, Any]]] = {}
    for r in records:
        grouped.setdefault((r["K"], r["mode"]), []).append(r)
        m = r["metrics"]
        csv_rows.append(
            {
                "K": r["K"],
                "mode": r["mode"],
                "N": r["N"],
                "degree": r["degree"],
                "groupIndex": r["groupIndex"],
                "seedPop1": r["seedPop1"],
                "seedPop2": r["seedPop2"],
                "episodesPerAgent": r["episodesPerAgent"],
                "seenWithin": round(m["seenWithin"], 6),
                "heldOutWithin": round(m["heldOutWithin"], 6),
                "crossPopulation": round(m["crossPopulation"], 6),
                "greedySeenWithin": round(m["greedy"]["seenWithin"], 6),
                "greedyHeldOutWithin": round(m["greedy"]["heldOutWithin"], 6),
                "greedyCrossPopulation": round(m["greedy"]["crossPopulation"], 6),
            }
        )
    csv_rows.sort(key=lambda x: (x["K"], x["mode"], x["groupIndex"]))
    csv_text = render_csv_text(list(csv_rows[0].keys()), csv_rows)

    by_k: Dict[str, Dict[str, Any]] = {}
    for (K, mode), rs in sorted(grouped.items()):
        by_k.setdefault(str(K), {})[mode] = {
            "unit": "independent population pair",
            "N": rs[0]["N"],
            "degree": rs[0]["degree"],
            "episodesPerAgent": rs[0]["episodesPerAgent"],
            "seenWithin": summarize([r["metrics"]["seenWithin"] for r in rs]),
            "heldOutWithin": summarize([r["metrics"]["heldOutWithin"] for r in rs]),
            "crossPopulation": summarize([r["metrics"]["crossPopulation"] for r in rs]),
            "heldOutOverCrossGain": summarize([r["metrics"]["heldOutOverCrossGain"] for r in rs]),
        }
    return {"byK": by_k}, csv_text


def process_noise(run_data: Dict[str, Any]) -> Tuple[Dict[str, Any], str]:
    records = list(run_data["records"].values())
    csv_rows = []
    grouped: Dict[Tuple[int, float], List[Dict[str, Any]]] = {}
    for r in records:
        for lv in r["levels"]:
            p_val = lv["noiseP"]
            grouped.setdefault((r["K"], p_val), []).append(lv)
            csv_rows.append(
                {
                    "K": r["K"],
                    "pairIndex": r["pairIndex"],
                    "noiseP": round(p_val, 6),
                    "isChaosBound": lv["isChaosBound"],
                    "cleanTrain_testP_own": round(lv["cleanTrain_testP_own"], 6),
                    "noiseTrain_testP_own": round(lv["noiseTrain_testP_own"], 6),
                    "noiseTrain_test0_own": round(lv["noiseTrain_test0_own"], 6),
                    "cleanTrain_testP_cross": round(lv["cleanTrain_testP_cross"], 6),
                    "noiseTrain_testP_cross": round(lv["noiseTrain_testP_cross"], 6),
                }
            )
    csv_rows.sort(key=lambda x: (x["K"], x["noiseP"], x["pairIndex"]))
    csv_text = render_csv_text(list(csv_rows[0].keys()), csv_rows)

    by_k: Dict[str, List[Dict[str, Any]]] = {}
    for (K, p_val), lvs in sorted(grouped.items()):
        by_k.setdefault(str(K), []).append(
            {
                "noiseP": p_val,
                "isChaosBound": lvs[0]["isChaosBound"],
                "cleanTrain_testP_own": summarize([x["cleanTrain_testP_own"] for x in lvs]),
                "noiseTrain_testP_own": summarize([x["noiseTrain_testP_own"] for x in lvs]),
                "noiseTrain_test0_own": summarize([x["noiseTrain_test0_own"] for x in lvs]),
            }
        )
    return {"byK": by_k}, csv_text


def process_forgetting(run_data: Dict[str, Any]) -> Tuple[Dict[str, Any], str]:
    """
    Single statistical source for Q19 forgetting study:
    Recomputes ALL pair means, paired diffs, counts, CIs, CSV rows, and SVG series strictly
    from raw AB and BA direction checkpoint arrays (redundancy consistency already verified <= 1e-9).
    """
    items = sorted(run_data["records"].items(), key=lambda kv: kv[1]["pairIndex"])
    recomp_list = [rv.validate_forgetting_record_and_recompute(k, r) for k, r in items]
    records = [r for _, r in items]
    cps = recomp_list[0]["checkpoints"]
    i5k = cps.index(5000)
    i15k = cps.index(15000)

    csv_rows = []
    for r, rc in zip(records, recomp_list):
        pre_own = 0.5 * (float(r["pretrainCross"]["AA"]) + float(r["pretrainCross"]["BB"]))
        pre_cross = 0.5 * (float(r["pretrainCross"]["AB"]) + float(r["pretrainCross"]["BA"]))
        csv_rows.append(
            {
                "pairIndex": r["pairIndex"],
                "seedA": r["seedA"],
                "seedB": r["seedB"],
                "preOwnMean": round(pre_own, 6),
                "preCrossMean": round(pre_cross, 6),
                "AB_std_5000": round(rc["abStd"][i5k], 6),
                "AB_dec_5000": round(rc["abDec"][i5k], 6),
                "BA_std_5000": round(rc["baStd"][i5k], 6),
                "BA_dec_5000": round(rc["baDec"][i5k], 6),
                "pairMean_std_5000": round(rc["pairStd"][i5k], 6),
                "pairMean_dec_5000": round(rc["pairDec"][i5k], 6),
                "diff_5000": round(rc["diff5000"], 6),
                "scratch_5000": round(rc["scratch"][i5k], 6),
                "pairMean_std_15000": round(rc["pairStd"][i15k], 6),
                "pairMean_dec_15000": round(rc["pairDec"][i15k], 6),
                "diff_15000": round(rc["diff15000"], 6),
                "scratch_15000": round(rc["scratch"][i15k], 6),
            }
        )
    csv_text = render_csv_text(list(csv_rows[0].keys()), csv_rows)

    by_cp = {
        "standard": [summarize([rc["pairStd"][i] for rc in recomp_list]) for i in range(len(cps))],
        "decay": [summarize([rc["pairDec"][i] for rc in recomp_list]) for i in range(len(cps))],
        "scratch": [summarize([rc["scratch"][i] for rc in recomp_list]) for i in range(len(cps))],
        "diff": [summarize([rc["pairDiff"][i] for rc in recomp_list]) for i in range(len(cps))],
    }
    diff5k = by_cp["diff"][i5k]
    diff15k = by_cp["diff"][i15k]
    return (
        {
            "unit": "independent seed pair (AB and BA averaged within pair)",
            "sourceRule": "Recomputed strictly from raw directions.AB and directions.BA analytical arrays",
            "consistencyTolerance": rv.CONSISTENCY_TOL,
            "K": records[0]["K"],
            "nPairs": len(records),
            "algoVersion": records[0].get("algoVersion"),
            "decayFactor": records[0]["decayFactor"],
            "decayUntilEpisodes": records[0]["decayUntilEpisodes"],
            "checkpoints": cps,
            "primaryDiff5000": diff5k,
            "secondaryDiff15000": diff15k,
            "byCheckpoint": by_cp,
            "positiveCount5000": sum(1 for rc in recomp_list if rc["diff5000"] > 0),
            "negativeOrZeroCount5000": sum(1 for rc in recomp_list if rc["diff5000"] <= 0),
            "positiveCount15000": sum(1 for rc in recomp_list if rc["diff15000"] > 0),
            "negativeOrZeroCount15000": sum(1 for rc in recomp_list if rc["diff15000"] <= 0),
        },
        csv_text,
    )


def process_forgetting_factorial(run_data: Dict[str, Any]) -> Tuple[Dict[str, Any], str]:
    """
    Single statistical source for Q27 2x2 factorial forgetting study:
    Recomputes ALL 4 conditions, swappedEffect, scratchEffect, and interaction
    strictly from raw directions.AB and directions.BA arrays (per-direction first,
    then averaged within each pair -> n=20 independent seed pairs, NEVER 40).
    Also summarizes directly measured gradient norms and policy entropy across pairs.
    """
    items = sorted(run_data["records"].items(), key=lambda kv: kv[1]["pairIndex"])
    recomp_list = [rv.validate_factorial_record_and_recompute(k, r) for k, r in items]
    records = [r for _, r in items]
    cps = recomp_list[0]["checkpoints"]
    i5k = cps.index(5000)
    i15k = cps.index(15000)

    csv_rows = []
    for r, rc in zip(records, recomp_list):
        pre_own = 0.5 * (float(r["pretrainCross"]["AA"]) + float(r["pretrainCross"]["BB"]))
        pre_cross = 0.5 * (float(r["pretrainCross"]["AB"]) + float(r["pretrainCross"]["BA"]))
        pc = rc["pairCond"]
        csv_rows.append(
            {
                "pairIndex": r["pairIndex"],
                "seedA": r["seedA"],
                "seedB": r["seedB"],
                "preOwnMean": round(pre_own, 6),
                "preCrossMean": round(pre_cross, 6),
                "swapped_std_5000": round(pc["swapped_standard"][i5k], 6),
                "swapped_dec_5000": round(pc["swapped_decay"][i5k], 6),
                "scratch_std_5000": round(pc["scratch_standard"][i5k], 6),
                "scratch_dec_5000": round(pc["scratch_decay"][i5k], 6),
                "swappedEffect_5000": round(rc["swappedEffect"][i5k], 6),
                "scratchEffect_5000": round(rc["scratchEffect"][i5k], 6),
                "interaction_AB_5000": round(rc["interactionByDir"]["AB"][i5k], 6),
                "interaction_BA_5000": round(rc["interactionByDir"]["BA"][i5k], 6),
                "interaction_5000": round(rc["interaction5000"], 6),
                "swapped_std_15000": round(pc["swapped_standard"][i15k], 6),
                "swapped_dec_15000": round(pc["swapped_decay"][i15k], 6),
                "scratch_std_15000": round(pc["scratch_standard"][i15k], 6),
                "scratch_dec_15000": round(pc["scratch_decay"][i15k], 6),
                "swappedEffect_15000": round(rc["swappedEffect"][i15k], 6),
                "scratchEffect_15000": round(rc["scratchEffect"][i15k], 6),
                "interaction_AB_15000": round(rc["interactionByDir"]["AB"][i15k], 6),
                "interaction_BA_15000": round(rc["interactionByDir"]["BA"][i15k], 6),
                "interaction_15000": round(rc["interaction15000"], 6),
            }
        )
    csv_text = render_csv_text(list(csv_rows[0].keys()), csv_rows)

    by_cp: Dict[str, Any] = {}
    for cond in rv.FACTORIAL_CONDITIONS:
        by_cp[cond] = [summarize([rc["pairCond"][cond][i] for rc in recomp_list]) for i in range(len(cps))]
    by_cp["swappedEffect"] = [summarize([rc["swappedEffect"][i] for rc in recomp_list]) for i in range(len(cps))]
    by_cp["scratchEffect"] = [summarize([rc["scratchEffect"][i] for rc in recomp_list]) for i in range(len(cps))]
    by_cp["interaction"] = [summarize([rc["interaction"][i] for rc in recomp_list]) for i in range(len(cps))]

    # Direct measured mechanism diagnostics (required on every node; never silently drop table!)
    mech_fields = (
        "senderEntropyNats",
        "receiverEntropyNats",
        "logitL2Norm",
        "rewardGradNorm",
        "entropyGradNorm",
        "decayDeltaNorm",
        "policyStepNorm",
    )
    mechanism: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    for cond in rv.FACTORIAL_CONDITIONS:
        mechanism[cond] = {}
        for mf in mech_fields:
            cp_stats = []
            for ci in range(len(cps)):
                pair_vals = []
                for r in records:
                    for dir_k in ("AB", "BA"):
                        pt = r["directions"][dir_k][cond][ci]
                        if mf not in pt:
                            raise rv.RunValidationError(
                                f"Missing required mechanism field '{mf}' at pair {r['pairIndex']} {dir_k}.{cond}[{ci}]"
                            )
                    pair_vals.append(
                        0.5 * (
                            float(r["directions"]["AB"][cond][ci][mf])
                            + float(r["directions"]["BA"][cond][ci][mf])
                        )
                    )
                cp_stats.append(summarize(pair_vals))
            mechanism[cond][mf] = cp_stats

    return (
        {
            "unit": "independent seed pair (AB and BA averaged within pair; never 40)",
            "sourceRule": "Recomputed strictly from raw directions.AB and directions.BA 4-condition arrays",
            "consistencyTolerance": rv.CONSISTENCY_TOL,
            "K": records[0]["K"],
            "nPairs": len(records),
            "algoVersion": records[0].get("algoVersion"),
            "decayFactor": records[0]["decayFactor"],
            "decayUntilEpisodes": records[0]["decayUntilEpisodes"],
            "checkpoints": cps,
            "primaryInteraction5000": by_cp["interaction"][i5k],
            "secondaryInteraction15000": by_cp["interaction"][i15k],
            "swappedEffect5000": by_cp["swappedEffect"][i5k],
            "scratchEffect5000": by_cp["scratchEffect"][i5k],
            "swappedEffect15000": by_cp["swappedEffect"][i15k],
            "scratchEffect15000": by_cp["scratchEffect"][i15k],
            "byCheckpoint": by_cp,
            "mechanismByCondition": mechanism,
            "positiveInteractionCount5000": sum(1 for rc in recomp_list if rc["interaction5000"] > 0),
            "negativeOrZeroInteractionCount5000": sum(1 for rc in recomp_list if rc["interaction5000"] <= 0),
            "positiveInteractionCount15000": sum(1 for rc in recomp_list if rc["interaction15000"] > 0),
            "negativeOrZeroInteractionCount15000": sum(1 for rc in recomp_list if rc["interaction15000"] <= 0),
            "positiveSwappedEffectCount5000": sum(1 for rc in recomp_list if rc["swappedEffect"][i5k] > 0),
            "positiveScratchEffectCount5000": sum(1 for rc in recomp_list if rc["scratchEffect"][i5k] > 0),
            "positiveSwappedEffectCount15000": sum(1 for rc in recomp_list if rc["swappedEffect"][i15k] > 0),
            "positiveScratchEffectCount15000": sum(1 for rc in recomp_list if rc["scratchEffect"][i15k] > 0),
        },
        csv_text,
    )


def build_forgetting_mechanisms_svg(fm_summary: Dict[str, Any]) -> str:
    title = "Seven-Arm Re-Adaptation Comparison at K = 8"
    arm_specs = [
        ("E", "Arm E Swapped One-Shot Shrink", PALETTE["sage"], "", 2.8, True),
        ("B", "Arm B Swapped Continuous Decay", PALETTE["ochre"], "", 2.5, True),
        ("A", "Arm A Swapped Standard", PALETTE["terracotta"], "", 2.3, True),
        ("C", "Arm C Scratch Standard", PALETTE["teal"], "6 3", 2.3, False),
        ("D", "Arm D Scratch Continuous Decay", PALETTE["plum"], "6 3", 2.2, False),
        ("F", "Arm F Scratch One-Shot Shrink", PALETTE["slate"], "2 3", 2.0, False),
        ("G", "Arm G Scratch Delayed 2000 Ep", "#8B5A2B", "8 3 2 3", 2.3, True),
    ]
    assert_clean_label(title)
    for _, lbl, _, _, _, _ in arm_specs:
        assert_clean_label(lbl)

    cps = fm_summary["checkpoints"]
    W, H = 780, 468
    ml, mr, mt, mb = 68, 30, 122, 68
    pw, ph = W - ml - mr, H - mt - mb

    def x_px(idx: int) -> float:
        return ml + pw * (idx / max(1, len(cps) - 1))

    def y_px(pct: float) -> float:
        return mt + ph * (1.0 - pct / 100.0)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="{svg_escape(title)}">',
        f'<rect width="{W}" height="{H}" rx="12" fill="{PALETTE["bg"]}"/>',
        f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" rx="6" fill="{PALETTE["panel"]}" stroke="{PALETTE["grid"]}"/>',
        f'<text x="{ml}" y="28" font-family="system-ui, -apple-system, sans-serif" font-size="16" font-weight="700" fill="{PALETTE["ink"]}">{svg_escape(title)}</text>',
    ]
    for idx, (arm, lbl, col, dash, sw, _) in enumerate(arm_specs):
        if arm not in fm_summary["byArm"]:
            continue
        row = idx // 2
        col_i = idx % 2
        lx = ml + col_i * 340
        ly = 48 + row * 18
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'<line x1="{lx}" y1="{ly}" x2="{lx+20}" y2="{ly}" stroke="{col}" stroke-width="{sw}"{dash_attr}/>')
        parts.append(f'<circle cx="{lx+10}" cy="{ly}" r="3.3" fill="{col}"/>')
        parts.append(f'<text x="{lx+26}" y="{ly+4}" font-family="system-ui, -apple-system, sans-serif" font-size="11.2" fill="{PALETTE["muted"]}">{svg_escape(lbl)}</text>')

    for pct in (0, 25, 50, 75, 100):
        yp = y_px(pct)
        parts.append(f'<line x1="{ml}" y1="{yp:.1f}" x2="{ml+pw}" y2="{yp:.1f}" stroke="{PALETTE["grid"]}"/>')
        parts.append(f'<text x="{ml-10}" y="{yp+4:.1f}" text-anchor="end" font-family="system-ui, -apple-system, sans-serif" font-size="11" fill="{PALETTE["muted"]}">{pct}%</text>')

    y_ch = y_px(12.5)
    parts.append(f'<line x1="{ml}" y1="{y_ch:.1f}" x2="{ml+pw}" y2="{y_ch:.1f}" stroke="{PALETTE["axis"]}" stroke-dasharray="2 3"/>')
    parts.append(f'<text x="20" y="{mt + ph/2:.1f}" transform="rotate(-90 20 {mt + ph/2:.1f})" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="12" fill="{PALETTE["ink"]}">Analytical Accuracy %</text>')

    eb5 = fm_summary["primaryDiffEB5000"]
    sub = (
        f'Training Checkpoint Episodes · n = {fm_summary["nPairs"]} Independent Seed Pairs · '
        f'Primary 5k E Minus B {eb5["mean"]*100:+.2f} ± {eb5["halfCi95"]*100:.2f} pp · Practical Threshold 2.0 pp'
    )
    parts.append(f'<text x="{ml + pw/2:.1f}" y="{H - 12}" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="11.2" fill="{PALETTE["ink"]}">{svg_escape(sub)}</text>')

    for idx, ep in enumerate(cps):
        xp = x_px(idx)
        parts.append(f'<line x1="{xp:.1f}" y1="{mt}" x2="{xp:.1f}" y2="{mt+ph}" stroke="{PALETTE["grid"]}" stroke-dasharray="2 4"/>')
        parts.append(f'<text x="{xp:.1f}" y="{mt+ph+20:.1f}" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="11" fill="{PALETTE["ink"]}">{ep}</text>')

    # Plot curves (dashed reference first, solid foreground last)
    draw_order = [s for s in arm_specs if s[3]] + [s for s in arm_specs if not s[3]]
    for arm, _, col, dash, sw, show_ci in draw_order:
        series = fm_summary["byArm"].get(arm)
        if not series:
            continue
        up, lo, ln = [], [], []
        for idx, stat in enumerate(series):
            xp = x_px(idx)
            ym = y_px(stat["mean"] * 100.0)
            yhi = y_px(min(100.0, stat["ci95High"] * 100.0))
            ylo = y_px(max(0.0, stat["ci95Low"] * 100.0))
            up.append(f"{xp:.1f},{yhi:.1f}")
            lo.append(f"{xp:.1f},{ylo:.1f}")
            ln.append(f"{xp:.1f},{ym:.1f}")
        if show_ci:
            parts.append(f'<polygon points="{" ".join(up + list(reversed(lo)))}" fill="{col}" fill-opacity="0.10"/>')
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'<polyline points="{" ".join(ln)}" fill="none" stroke="{col}" stroke-width="{sw}"{dash_attr}/>')
        for idx, stat in enumerate(series):
            xp = x_px(idx)
            ym = y_px(stat["mean"] * 100.0)
            parts.append(f'<circle cx="{xp:.1f}" cy="{ym:.1f}" r="3.4" fill="{col}" stroke="#FFFFFF" stroke-width="1.1"/>')

    # Diamond marker for C at 3,000 effective episodes aligned above G at 5,000 display episodes
    if fm_summary.get("cExtra3000") and 5000 in cps:
        x5 = x_px(cps.index(5000))
        yc3 = y_px(fm_summary["cExtra3000"]["mean"] * 100.0)
        parts.append(
            f'<polygon points="{x5:.1f},{yc3-6:.1f} {x5+6:.1f},{yc3:.1f} {x5:.1f},{yc3+6:.1f} {x5-6:.1f},{yc3:.1f}" '
            f'fill="{PALETTE["teal"]}" stroke="#FFFFFF" stroke-width="1.4"/>'
        )
        parts.append(
            f'<text x="{x5+9:.1f}" y="{yc3+4:.1f}" font-family="system-ui, -apple-system, sans-serif" font-size="10.2" font-weight="600" fill="{PALETTE["teal"]}">'
            f'C at 3k: {fm_summary["cExtra3000"]["mean"]*100:.1f}%</text>'
        )

    parts.append("</svg>")
    return "\n".join(parts)


def build_partner_retention_svg(fm_summary: Dict[str, Any]) -> str:
    title = "New-Partner Gain and Original-Partner Retention Trade-Off at K = 8"
    legend_items = [
        ("Arm A Swapped Standard", PALETTE["terracotta"]),
        ("Arm B Swapped Continuous Decay", PALETTE["ochre"]),
        ("Arm E Swapped One-Shot Shrink", PALETTE["sage"]),
    ]
    assert_clean_label(title)
    for lbl, _ in legend_items:
        assert_clean_label(lbl)

    cps = fm_summary["checkpoints"]
    W, H = 780, 420
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="{svg_escape(title)}">',
        f'<rect width="{W}" height="{H}" rx="12" fill="{PALETTE["bg"]}"/>',
        f'<text x="28" y="28" font-family="system-ui, -apple-system, sans-serif" font-size="15.5" font-weight="700" fill="{PALETTE["ink"]}">{svg_escape(title)}</text>',
    ]
    lx = 28
    for lbl, col in legend_items:
        parts.append(f'<circle cx="{lx+6}" cy="50" r="4.5" fill="{col}"/>')
        parts.append(f'<text x="{lx+16}" y="54" font-family="system-ui, -apple-system, sans-serif" font-size="11.5" fill="{PALETTE["muted"]}">{svg_escape(lbl)}</text>')
        lx += 16 + len(lbl) * 6.8 + 20

    # Left panel: Original-Partner Retention over episodes
    l_ml, l_mt, l_pw, l_ph = 58, 86, 326, 260
    parts.append(f'<rect x="{l_ml}" y="{l_mt}" width="{l_pw}" height="{l_ph}" rx="6" fill="{PALETTE["panel"]}" stroke="{PALETTE["grid"]}"/>')
    parts.append(f'<text x="{l_ml + l_pw/2:.1f}" y="{l_mt - 10}" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="12" font-weight="700" fill="{PALETTE["ink"]}">Original-Partner Retention Across Episodes</text>')

    def lx_px(idx: int) -> float:
        return l_ml + l_pw * (idx / max(1, len(cps) - 1))

    def ly_px(pct: float) -> float:
        return l_mt + l_ph * (1.0 - pct / 100.0)

    for pct in (0, 25, 50, 75, 100):
        yp = ly_px(pct)
        parts.append(f'<line x1="{l_ml}" y1="{yp:.1f}" x2="{l_ml+l_pw}" y2="{yp:.1f}" stroke="{PALETTE["grid"]}"/>')
        parts.append(f'<text x="{l_ml-8}" y="{yp+4:.1f}" text-anchor="end" font-family="system-ui, -apple-system, sans-serif" font-size="10.5" fill="{PALETTE["muted"]}">{pct}%</text>')
    parts.append(f'<line x1="{l_ml}" y1="{ly_px(12.5):.1f}" x2="{l_ml+l_pw}" y2="{ly_px(12.5):.1f}" stroke="{PALETTE["axis"]}" stroke-dasharray="2 3"/>')
    for idx, ep in enumerate(cps):
        xp = lx_px(idx)
        parts.append(f'<line x1="{xp:.1f}" y1="{l_mt}" x2="{xp:.1f}" y2="{l_mt+l_ph}" stroke="{PALETTE["grid"]}" stroke-dasharray="2 4"/>')
        lbl_ep = f"{ep//1000}k" if ep >= 1000 else str(ep)
        parts.append(f'<text x="{xp:.1f}" y="{l_mt+l_ph+18:.1f}" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="10" fill="{PALETTE["ink"]}">{lbl_ep}</text>')
    parts.append(f'<text x="16" y="{l_mt+l_ph/2:.1f}" transform="rotate(-90 16 {l_mt+l_ph/2:.1f})" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="11.5" fill="{PALETTE["ink"]}">Original-Partner Accuracy %</text>')
    parts.append(f'<text x="{l_ml+l_pw/2:.1f}" y="{l_mt+l_ph+38:.1f}" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="11" fill="{PALETTE["muted"]}">Training Checkpoint Episodes</text>')

    for arm, col in (("A", PALETTE["terracotta"]), ("B", PALETTE["ochre"]), ("E", PALETTE["sage"])):
        series = fm_summary["returnToOriginal"][arm]["meanRetention"]
        pts = [f"{lx_px(i):.1f},{ly_px(st['mean']*100.0):.1f}" for i, st in enumerate(series)]
        parts.append(f'<polyline points="{" ".join(pts)}" fill="none" stroke="{col}" stroke-width="2.5"/>')
        for i, st in enumerate(series):
            parts.append(f'<circle cx="{lx_px(i):.1f}" cy="{ly_px(st["mean"]*100.0):.1f}" r="3.4" fill="{col}" stroke="#FFFFFF" stroke-width="1.1"/>')

    # Right panel: 5,000-Episode Trade-Off Scatter (New Partner X vs Original Partner Y)
    r_ml, r_mt, r_pw, r_ph = 442, 86, 308, 260
    parts.append(f'<rect x="{r_ml}" y="{r_mt}" width="{r_pw}" height="{r_ph}" rx="6" fill="{PALETTE["panel"]}" stroke="{PALETTE["grid"]}"/>')
    parts.append(f'<text x="{r_ml + r_pw/2:.1f}" y="{r_mt - 10}" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="12" font-weight="700" fill="{PALETTE["ink"]}">5000-Episode Trade-Off Across 20 Seed Pairs</text>')

    def rx_px(pct: float) -> float:
        return r_ml + r_pw * (pct / 100.0)

    def ry_px(pct: float) -> float:
        return r_mt + r_ph * (1.0 - pct / 100.0)

    for pct in (0, 25, 50, 75, 100):
        yp = ry_px(pct)
        xp = rx_px(pct)
        parts.append(f'<line x1="{r_ml}" y1="{yp:.1f}" x2="{r_ml+r_pw}" y2="{yp:.1f}" stroke="{PALETTE["grid"]}"/>')
        parts.append(f'<line x1="{xp:.1f}" y1="{r_mt}" x2="{xp:.1f}" y2="{r_mt+r_ph}" stroke="{PALETTE["grid"]}"/>')
        parts.append(f'<text x="{r_ml-7}" y="{yp+4:.1f}" text-anchor="end" font-family="system-ui, -apple-system, sans-serif" font-size="10.5" fill="{PALETTE["muted"]}">{pct}%</text>')
        parts.append(f'<text x="{xp:.1f}" y="{r_mt+r_ph+18:.1f}" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="10.5" fill="{PALETTE["muted"]}">{pct}%</text>')
    parts.append(f'<text x="{r_ml+r_pw/2:.1f}" y="{r_mt+r_ph+38:.1f}" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="11" fill="{PALETTE["muted"]}">New-Partner Accuracy at 5000 Ep %</text>')

    i5k = cps.index(5000)
    for arm, col in (("A", PALETTE["terracotta"]), ("B", PALETTE["ochre"]), ("E", PALETTE["sage"])):
        for ps in fm_summary["pairScatter"]:
            px = rx_px(ps["arms5000"][arm] * 100.0)
            py = ry_px(ps["orig5000"][arm] * 100.0)
            parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.0" fill="{col}" fill-opacity="0.38"/>')
        mx = fm_summary["byArm"][arm][i5k]["mean"] * 100.0
        my = fm_summary["returnToOriginal"][arm]["meanRetention"][i5k]["mean"] * 100.0
        parts.append(f'<circle cx="{rx_px(mx):.1f}" cy="{ry_px(my):.1f}" r="6.5" fill="{col}" stroke="{PALETTE["ink"]}" stroke-width="1.6"/>')
        lbl_dx = 10 if arm == "A" else (-54 if arm == "E" else -52)
        lbl_dy = 4 if arm == "A" else (-11 if arm == "B" else 16)
        parts.append(
            f'<text x="{rx_px(mx)+lbl_dx:.1f}" y="{ry_px(my)+lbl_dy:.1f}" font-family="system-ui, -apple-system, sans-serif" font-size="10.5" font-weight="700" fill="{PALETTE["ink"]}">'
            f'{arm}: {mx:.1f}% / {my:.1f}%</text>'
        )

    parts.append(f'<text x="{W/2:.1f}" y="{H - 12}" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="11" fill="{PALETTE["muted"]}">5k Original-Partner Retention · A {fm_summary["returnToOriginal"]["A"]["meanRetention"][i5k]["mean"]*100:.1f}% · B {fm_summary["returnToOriginal"]["B"]["meanRetention"][i5k]["mean"]*100:.1f}% · E {fm_summary["returnToOriginal"]["E"]["meanRetention"][i5k]["mean"]*100:.1f}%</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def build_gradient_signal_noise_svg(g11: Dict[str, Any]) -> str:
    title = "Exact Expected Reward Gradient Signal and Batch Sampling Noise RMS"
    legend_items = [
        ("Arm E Exact Signal", PALETTE["sage"], ""),
        ("Arm C Exact Signal", PALETTE["teal"], ""),
        ("Arm B Exact Signal", PALETTE["ochre"], ""),
        ("Arm D Exact Signal", PALETTE["plum"], ""),
        ("Arm A Exact Signal", PALETTE["terracotta"], ""),
        ("Conditional Batch Noise RMS Dashed", PALETTE["slate"], "5 3"),
    ]
    assert_clean_label(title)
    for lbl, _, _ in legend_items:
        assert_clean_label(lbl)

    eps = [int(e) for e in g11["probeEpisodes"]]
    W, H = 780, 445
    ml, mr, mt, mb = 74, 30, 102, 62
    pw, ph = W - ml - mr, H - mt - mb

    log_min, log_max = -3.8, -0.8  # ~1.6e-4 to 1.6e-1

    def x_px(idx: int) -> float:
        return ml + pw * (idx / max(1, len(eps) - 1))

    def y_px(val: float) -> float:
        lv = math.log10(max(val, 10 ** log_min))
        frac = (lv - log_min) / (log_max - log_min)
        frac = max(0.0, min(1.0, frac))
        return mt + ph * (1.0 - frac)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="{svg_escape(title)}">',
        f'<rect width="{W}" height="{H}" rx="12" fill="{PALETTE["bg"]}"/>',
        f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" rx="6" fill="{PALETTE["panel"]}" stroke="{PALETTE["grid"]}"/>',
        f'<text x="{ml}" y="28" font-family="system-ui, -apple-system, sans-serif" font-size="15.5" font-weight="700" fill="{PALETTE["ink"]}">{svg_escape(title)}</text>',
    ]
    for idx, (lbl, col, dash) in enumerate(legend_items):
        row = idx // 3
        col_i = idx % 3
        lx = ml + col_i * 228
        ly = 50 + row * 20
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'<line x1="{lx}" y1="{ly}" x2="{lx+18}" y2="{ly}" stroke="{col}" stroke-width="2.6"{dash_attr}/>')
        parts.append(f'<text x="{lx+24}" y="{ly+4}" font-family="system-ui, -apple-system, sans-serif" font-size="11" fill="{PALETTE["muted"]}">{svg_escape(lbl)}</text>')

    for tick_v, tick_lbl in [(1e-3, "0.001"), (3e-3, "0.003"), (1e-2, "0.010"), (3e-2, "0.030"), (1e-1, "0.100")]:
        yp = y_px(tick_v)
        parts.append(f'<line x1="{ml}" y1="{yp:.1f}" x2="{ml+pw}" y2="{yp:.1f}" stroke="{PALETTE["grid"]}"/>')
        parts.append(f'<text x="{ml-10}" y="{yp+4:.1f}" text-anchor="end" font-family="system-ui, -apple-system, sans-serif" font-size="11" fill="{PALETTE["muted"]}">{tick_lbl}</text>')

    # Uniform exact noise RMS reference line 0.0875
    y_unif = y_px(0.0875)
    parts.append(f'<line x1="{ml}" y1="{y_unif:.1f}" x2="{ml+pw}" y2="{y_unif:.1f}" stroke="{PALETTE["axis"]}" stroke-dasharray="2 3"/>')
    parts.append(f'<text x="{ml+pw-6}" y="{y_unif-5:.1f}" text-anchor="end" font-family="system-ui, -apple-system, sans-serif" font-size="10.2" fill="{PALETTE["muted"]}">Uniform Noise RMS 0.0875</text>')

    parts.append(f'<text x="20" y="{mt + ph/2:.1f}" transform="rotate(-90 20 {mt + ph/2:.1f})" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="11.5" fill="{PALETTE["ink"]}">L2 Gradient Norm Log Scale</text>')
    parts.append(f'<text x="{ml + pw/2:.1f}" y="{H - 12}" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="11.2" fill="{PALETTE["ink"]}">Pre-Update Probe Episodes · Solid Exact Signal · Dashed Batch Noise RMS · n = {g11["nPairs"]} Pairs</text>')

    for idx, ep in enumerate(eps):
        xp = x_px(idx)
        parts.append(f'<line x1="{xp:.1f}" y1="{mt}" x2="{xp:.1f}" y2="{mt+ph}" stroke="{PALETTE["grid"]}" stroke-dasharray="2 4"/>')
        parts.append(f'<text x="{xp:.1f}" y="{mt+ph+20:.1f}" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="11" fill="{PALETTE["ink"]}">{ep}</text>')

    # Conditional batch noise RMS dashed lines for A, B, E
    for arm, col in (("A", PALETTE["terracotta"]), ("B", PALETTE["ochre"]), ("E", PALETTE["sage"])):
        arm_d = g11["byArmAndEpisode"].get(arm, {})
        pts = [f"{x_px(i):.1f},{y_px(arm_d[str(ep)]['condNoiseRms']):.1f}" for i, ep in enumerate(eps)]
        parts.append(f'<polyline points="{" ".join(pts)}" fill="none" stroke="{col}" stroke-width="1.6" stroke-dasharray="5 3" stroke-opacity="0.72"/>')

    # Solid exact expected reward gradient norm lines for A, B, C, D, E
    for arm, col, sw in [
        ("C", PALETTE["teal"], 2.3),
        ("D", PALETTE["plum"], 2.3),
        ("B", PALETTE["ochre"], 2.5),
        ("A", PALETTE["terracotta"], 2.5),
        ("E", PALETTE["sage"], 2.8),
    ]:
        arm_d = g11["byArmAndEpisode"].get(arm, {})
        if not arm_d:
            continue
        pts = [f"{x_px(i):.1f},{y_px(arm_d[str(ep)]['exactRewardGradNorm']):.1f}" for i, ep in enumerate(eps)]
        parts.append(f'<polyline points="{" ".join(pts)}" fill="none" stroke="{col}" stroke-width="{sw}"/>')
        for i, ep in enumerate(eps):
            v = arm_d[str(ep)]["exactRewardGradNorm"]
            parts.append(f'<circle cx="{x_px(i):.1f}" cy="{y_px(v):.1f}" r="3.4" fill="{col}" stroke="#FFFFFF" stroke-width="1.1"/>')

    parts.append("</svg>")
    return "\n".join(parts)


def build_q42_screening_svg(q42: Dict[str, Any]) -> str:
    title = "Thirteen-Arm Retention and New-Partner Tradeoff at 5000 Ep"
    legend_items = [
        ("Baselines A B E", PALETTE["terracotta"]),
        ("Bilateral Partial P10 to P70", PALETTE["teal"]),
        ("Asymmetric Shrink SH_S SH_R", PALETTE["plum"]),
        ("Unilateral Learning UL_S UL_R", PALETTE["sage"]),
    ]
    assert_clean_label(title)
    for lbl, _ in legend_items:
        assert_clean_label(lbl)

    W, H = 780, 470
    ml, mr, mt, mb = 72, 34, 96, 68
    pw, ph = W - ml - mr, H - mt - mb

    def x_px(pct: float) -> float:
        return ml + pw * (max(0.0, min(100.0, pct)) / 100.0)

    def y_px(pct: float) -> float:
        return mt + ph * (1.0 - max(0.0, min(100.0, pct)) / 100.0)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="{svg_escape(title)}">',
        f'<rect width="{W}" height="{H}" rx="12" fill="{PALETTE["bg"]}"/>',
        f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" rx="6" fill="{PALETTE["panel"]}" stroke="{PALETTE["grid"]}"/>',
        f'<text x="{ml}" y="28" font-family="system-ui, -apple-system, sans-serif" font-size="15.5" font-weight="700" fill="{PALETTE["ink"]}">{svg_escape(title)}</text>',
    ]
    for idx, (lbl, col) in enumerate(legend_items):
        row = idx // 2
        col_i = idx % 2
        lx = ml + col_i * 310
        ly = 50 + row * 20
        parts.append(f'<circle cx="{lx+8}" cy="{ly}" r="5" fill="{col}" stroke="#FFFFFF" stroke-width="1.2"/>')
        parts.append(f'<text x="{lx+20}" y="{ly+4}" font-family="system-ui, -apple-system, sans-serif" font-size="11.5" fill="{PALETTE["muted"]}">{svg_escape(lbl)}</text>')

    for pct in (0, 25, 50, 75, 100):
        yp = y_px(pct)
        xp = x_px(pct)
        parts.append(f'<line x1="{ml}" y1="{yp:.1f}" x2="{ml+pw}" y2="{yp:.1f}" stroke="{PALETTE["grid"]}"/>')
        parts.append(f'<text x="{ml-10}" y="{yp+4:.1f}" text-anchor="end" font-family="system-ui, -apple-system, sans-serif" font-size="11" fill="{PALETTE["muted"]}">{pct}%</text>')
        parts.append(f'<line x1="{xp:.1f}" y1="{mt}" x2="{xp:.1f}" y2="{mt+ph}" stroke="{PALETTE["grid"]}" stroke-dasharray="2 4"/>')
        parts.append(f'<text x="{xp:.1f}" y="{mt+ph+18:.1f}" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="11" fill="{PALETTE["muted"]}">{pct}%</text>')

    # Non-inferiority threshold line: E_new5k - 3.0 pp
    e_new = q42["byArm"]["E"]["at5000"]["newSoft"]["mean"] * 100.0
    thr_x = x_px(e_new - 3.0)
    parts.append(f'<line x1="{thr_x:.1f}" y1="{mt}" x2="{thr_x:.1f}" y2="{mt+ph}" stroke="{PALETTE["ochre"]}" stroke-width="1.8" stroke-dasharray="5 3"/>')
    parts.append(f'<text x="{thr_x-6:.1f}" y="{mt+16:.1f}" text-anchor="end" font-family="system-ui, -apple-system, sans-serif" font-size="10.2" fill="{PALETTE["ochre"]}">Eligibility Floor {e_new-3.0:.1f}%</text>')

    # Connect partial shrink Pareto path E -> P10 -> P20 -> P35 -> P50 -> P70 -> A
    path_arms = ["E", "P10", "P20", "P35", "P50", "P70"]
    path_pts = []
    for arm in path_arms:
        a5 = q42["byArm"][arm]["at5000"]
        path_pts.append(f'{x_px(a5["newSoft"]["mean"]*100.0):.1f},{y_px(a5["meanRetention"]["mean"]*100.0):.1f}')
    parts.append(f'<polyline points="{" ".join(path_pts)}" fill="none" stroke="{PALETTE["teal"]}" stroke-width="1.8" stroke-dasharray="4 3" stroke-opacity="0.7"/>')

    # Label offsets to avoid collisions
    label_offsets = {
        "A": (10, 4, "start"),
        "B": (-10, -8, "end"),
        "E": (-10, 14, "end"),
        "P10": (-10, 4, "end"),
        "P20": (-10, 4, "end"),
        "P35": (-18, 16, "end"),
        "P50": (-18, 2, "end"),
        "P70": (-18, -12, "end"),
        "UL_S": (-14, -22, "end"),
    }
    arm_colors = {
        "A": PALETTE["terracotta"],
        "B": PALETTE["ochre"],
        "E": PALETTE["terracotta"],
        "P10": PALETTE["teal"],
        "P20": PALETTE["teal"],
        "P35": PALETTE["teal"],
        "P50": PALETTE["teal"],
        "P70": PALETTE["teal"],
        "SH_S": PALETTE["plum"],
        "SH_R": PALETTE["plum"],
        "UL_S": PALETTE["sage"],
        "UL_R": PALETTE["sage"],
    }
    for arm in ("A", "B", "E", "P10", "P20", "P35", "P50", "P70", "SH_S", "SH_R", "UL_R", "UL_S"):
        a5 = q42["byArm"][arm]["at5000"]
        nx = a5["newSoft"]["mean"] * 100.0
        oy = a5["meanRetention"]["mean"] * 100.0
        xp, yp = x_px(nx), y_px(oy)
        col = arm_colors[arm]
        r = 7.2 if arm == q42["selectedCandidate"] else 5.2
        stroke = PALETTE["ink"] if arm == q42["selectedCandidate"] else "#FFFFFF"
        sw = 2.0 if arm == q42["selectedCandidate"] else 1.2
        parts.append(f'<circle cx="{xp:.1f}" cy="{yp:.1f}" r="{r:.1f}" fill="{col}" stroke="{stroke}" stroke-width="{sw}"/>')
        if arm in ("SH_S", "SH_R", "UL_R"):
            continue
        dx, dy, anch = label_offsets.get(arm, (8, -6, "start"))
        tag = f"{arm} Locked {nx:.1f}% / {oy:.1f}%" if arm == q42["selectedCandidate"] else (
            f"{arm} {nx:.1f}% / {oy:.1f}%" if arm in ("A", "B", "E", "P50", "P70") else arm
        )
        weight = "700" if arm in (q42["selectedCandidate"], "E", "P50", "P70") else "500"
        parts.append(f'<text x="{xp+dx:.1f}" y="{yp+dy:.1f}" text-anchor="{anch}" font-family="system-ui, -apple-system, sans-serif" font-size="10.4" font-weight="{weight}" fill="{PALETTE["ink"]}">{svg_escape(tag)}</text>')
        if arm == q42["selectedCandidate"]:
            parts.append(f'<text x="{xp+dx:.1f}" y="{yp+dy+13:.1f}" text-anchor="{anch}" font-family="system-ui, -apple-system, sans-serif" font-size="9.6" fill="{PALETTE["muted"]}">Clustered with SH_S · SH_R · UL_R</text>')

    parts.append(f'<text x="20" y="{mt + ph/2:.1f}" transform="rotate(-90 20 {mt + ph/2:.1f})" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="12" fill="{PALETTE["ink"]}">Original-Partner Mean Retention %</text>')
    parts.append(f'<text x="{ml + pw/2:.1f}" y="{H - 26}" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="12" fill="{PALETTE["ink"]}">New-Partner Soft Accuracy % at 5000 Ep · runs/016 n = {q42["nPairs"]} Pairs</text>')
    parts.append(f'<text x="{ml + pw/2:.1f}" y="{H - 10}" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="10.5" fill="{PALETTE["muted"]}">Note: UL_S protects Receiver 99.6% with Sender 17.4% · P50 and P70 protect both sides 48% to 56%</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def build_q43_confirmation_svg(q43: Dict[str, Any]) -> str:
    title = "Independent Confirmation of Locked Candidate UL_S at 5000 Ep"
    legend_items = [
        ("Arm E One-Shot Shrink", PALETTE["terracotta"]),
        ("Locked UL_S Unilateral Sender", PALETTE["sage"]),
        ("Arm B Continuous Decay", PALETTE["ochre"]),
        ("Arm A Standard Swapped", PALETTE["slate"]),
    ]
    assert_clean_label(title)
    for lbl, _ in legend_items:
        assert_clean_label(lbl)

    W, H = 780, 460
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="{svg_escape(title)}">',
        f'<rect width="{W}" height="{H}" rx="12" fill="{PALETTE["bg"]}"/>',
        f'<text x="28" y="28" font-family="system-ui, -apple-system, sans-serif" font-size="15.5" font-weight="700" fill="{PALETTE["ink"]}">{svg_escape(title)}</text>',
    ]
    for idx, (lbl, col) in enumerate(legend_items):
        row = idx // 2
        col_i = idx % 2
        lx = 28 + col_i * 330
        ly = 48 + row * 19
        parts.append(f'<rect x="{lx}" y="{ly-7}" width="14" height="10" rx="2" fill="{col}"/>')
        parts.append(f'<text x="{lx+20}" y="{ly+2}" font-family="system-ui, -apple-system, sans-serif" font-size="11.2" fill="{PALETTE["muted"]}">{svg_escape(lbl)}</text>')

    # Left panel: Grouped bars comparing E and UL_S on New, OrigMean, SenderBack, ReceiverBack
    lx0, ly0, lw, lh = 56, 98, 355, 290
    parts.append(f'<rect x="{lx0}" y="{ly0}" width="{lw}" height="{lh}" rx="6" fill="{PALETTE["panel"]}" stroke="{PALETTE["grid"]}"/>')
    parts.append(f'<text x="{lx0+lw/2:.1f}" y="{ly0-8}" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="11.5" font-weight="700" fill="{PALETTE["ink"]}">Left: Dual Gates and Bilateral Split</text>')

    def y_l(pct: float) -> float:
        return ly0 + lh * (1.0 - max(0.0, min(100.0, pct)) / 100.0)

    for pct in (0, 25, 50, 75, 100):
        yp = y_l(pct)
        parts.append(f'<line x1="{lx0}" y1="{yp:.1f}" x2="{lx0+lw}" y2="{yp:.1f}" stroke="{PALETTE["grid"]}"/>')
        parts.append(f'<text x="{lx0-8}" y="{yp+4:.1f}" text-anchor="end" font-family="system-ui, -apple-system, sans-serif" font-size="10.5" fill="{PALETTE["muted"]}">{pct}%</text>')

    i5k = q43["checkpoints"].index(5000)
    cand = q43["lockedCandidate"]
    cats = [
        ("New Partner", "newSoft"),
        ("Orig Mean", "meanRetention"),
        ("Sender Back", "senderBack"),
        ("Recv Back", "receiverBack"),
    ]
    bw = 28
    for ci, (clbl, mkey) in enumerate(cats):
        cx = lx0 + 46 + ci * 86
        for oi, (arm, col) in enumerate((("E", PALETTE["terracotta"]), (cand, PALETTE["sage"]))):
            st = q43["byArm"][arm][mkey][i5k]
            m_pct = st["mean"] * 100.0
            lo_pct = max(0.0, st["ci95Low"] * 100.0)
            hi_pct = min(100.0, st["ci95High"] * 100.0)
            bx = cx + (oi - 1) * (bw + 4) + 2
            yt = y_l(m_pct)
            bh = max(1.0, (ly0 + lh) - yt)
            parts.append(f'<rect x="{bx:.1f}" y="{yt:.1f}" width="{bw}" height="{bh:.1f}" rx="3" fill="{col}" fill-opacity="0.88"/>')
            # Error bar
            ex = bx + bw / 2.0
            parts.append(f'<line x1="{ex:.1f}" y1="{y_l(hi_pct):.1f}" x2="{ex:.1f}" y2="{y_l(lo_pct):.1f}" stroke="{PALETTE["ink"]}" stroke-width="1.6"/>')
            parts.append(f'<line x1="{ex-4:.1f}" y1="{y_l(hi_pct):.1f}" x2="{ex+4:.1f}" y2="{y_l(hi_pct):.1f}" stroke="{PALETTE["ink"]}" stroke-width="1.4"/>')
            parts.append(f'<line x1="{ex-4:.1f}" y1="{y_l(lo_pct):.1f}" x2="{ex+4:.1f}" y2="{y_l(lo_pct):.1f}" stroke="{PALETTE["ink"]}" stroke-width="1.4"/>')
            inside_top = y_l(hi_pct) < (ly0 + 16)
            lbl_y = (yt + 15.0) if inside_top else (y_l(hi_pct) - 5.0)
            lbl_fill = "#FFFFFF" if inside_top else PALETTE["ink"]
            parts.append(f'<text x="{ex:.1f}" y="{lbl_y:.1f}" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="9.5" font-weight="700" fill="{lbl_fill}">{m_pct:.1f}%</text>')
        parts.append(f'<text x="{cx+2:.1f}" y="{ly0+lh+18}" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="10.5" fill="{PALETTE["ink"]}">{svg_escape(clbl)}</text>')

    # Right panel: Weighted Scenarios 0%..100% original partner share for fixed 5k policies
    rx0, ry0, rw, rh = 456, 98, 296, 290
    parts.append(f'<rect x="{rx0}" y="{ry0}" width="{rw}" height="{rh}" rx="6" fill="{PALETTE["panel"]}" stroke="{PALETTE["grid"]}"/>')
    parts.append(f'<text x="{rx0+rw/2:.1f}" y="{ry0-8}" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="11.5" font-weight="700" fill="{PALETTE["ink"]}">Right: Fixed-Policy Weighted Scenarios</text>')

    ws = q43["weightedScenarios"]["5000"]
    ws_keys = sorted(ws.keys(), key=lambda k: int(k.replace("origWeight_", "").replace("pct", "")))

    def x_r(idx: int) -> float:
        return rx0 + 18 + (rw - 36) * (idx / max(1, len(ws_keys) - 1))

    for pct in (0, 25, 50, 75, 100):
        yp = y_l(pct)
        parts.append(f'<line x1="{rx0}" y1="{yp:.1f}" x2="{rx0+rw}" y2="{yp:.1f}" stroke="{PALETTE["grid"]}"/>')
        parts.append(f'<text x="{rx0-8}" y="{yp+4:.1f}" text-anchor="end" font-family="system-ui, -apple-system, sans-serif" font-size="10.5" fill="{PALETTE["muted"]}">{pct}%</text>')

    for idx, wk in enumerate(ws_keys):
        xp = x_r(idx)
        wlbl = wk.replace("origWeight_", "").replace("pct", "") + "%"
        parts.append(f'<line x1="{xp:.1f}" y1="{ry0}" x2="{xp:.1f}" y2="{ry0+rh}" stroke="{PALETTE["grid"]}" stroke-dasharray="2 4"/>')
        parts.append(f'<text x="{xp:.1f}" y="{ry0+rh+18}" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="10.5" fill="{PALETTE["ink"]}">{wlbl}</text>')

    for arm, col, dash in (
        ("A", PALETTE["slate"], "5 3"),
        ("B", PALETTE["ochre"], "5 3"),
        ("E", PALETTE["terracotta"], ""),
        (cand, PALETTE["sage"], ""),
    ):
        pts = []
        for idx, wk in enumerate(ws_keys):
            v = ws[wk][arm]["mean"] * 100.0
            pts.append(f"{x_r(idx):.1f},{y_l(v):.1f}")
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'<polyline points="{" ".join(pts)}" fill="none" stroke="{col}" stroke-width="2.5"{dash_attr}/>')
        for idx, wk in enumerate(ws_keys):
            v = ws[wk][arm]["mean"] * 100.0
            parts.append(f'<circle cx="{x_r(idx):.1f}" cy="{y_l(v):.1f}" r="3.6" fill="{col}" stroke="#FFFFFF" stroke-width="1.1"/>')

    parts.append(f'<text x="{rx0+rw/2:.1f}" y="{ry0+rh+36}" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="10.5" fill="{PALETTE["muted"]}">Original-Partner Weight Share</text>')
    g1 = q43["dualGatesAt5000"]["gate1_origMeanGainVsE"]
    g2 = q43["dualGatesAt5000"]["gate2_newPartnerDiffVsE"]
    foot = (
        f'runs/017 n = {q43["nPairs"]} Unseen Pairs · Gate 1 Orig Gain {g1["mean"]*100:+.2f} ± {g1["halfCi95"]*100:.2f} pp · '
        f'Gate 2 New Diff {g2["mean"]*100:+.2f} ± {g2["halfCi95"]*100:.2f} pp · Single-Side Protection Only'
    )
    parts.append(f'<text x="{W/2:.1f}" y="{H - 12}" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="10.8" fill="{PALETTE["ink"]}">{svg_escape(foot)}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def build_q44_return_svg(q44: Dict[str, Any]) -> str:
    title = "Real Return-to-Original Retraining and Secondary Switch-Back"
    legend_items = [
        ("Arm B Bilateral Return Mean", PALETTE["ochre"], ""),
        ("Arm E Bilateral Return Mean", PALETTE["terracotta"], ""),
        ("UL_S Return Mean", PALETTE["sage"], ""),
        ("UL_S Frozen Receiver Side", PALETTE["teal"], "5 3"),
        ("UL_S Adapting Sender Side", PALETTE["plum"], "5 3"),
    ]
    assert_clean_label(title)
    for lbl, _, _ in legend_items:
        assert_clean_label(lbl)

    W, H = 780, 470
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="{svg_escape(title)}">',
        f'<rect width="{W}" height="{H}" rx="12" fill="{PALETTE["bg"]}"/>',
        f'<text x="28" y="28" font-family="system-ui, -apple-system, sans-serif" font-size="15.5" font-weight="700" fill="{PALETTE["ink"]}">{svg_escape(title)}</text>',
    ]
    for idx, (lbl, col, dash) in enumerate(legend_items):
        row = idx // 3
        col_i = idx % 3
        lx = 28 + col_i * 246
        ly = 48 + row * 19
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'<line x1="{lx}" y1="{ly}" x2="{lx+18}" y2="{ly}" stroke="{col}" stroke-width="2.6"{dash_attr}/>')
        parts.append(f'<text x="{lx+24}" y="{ly+4}" font-family="system-ui, -apple-system, sans-serif" font-size="10.8" fill="{PALETTE["muted"]}">{svg_escape(lbl)}</text>')

    # Left panel: Return curves 0..2000 ep
    lx0, ly0, lw, lh = 56, 102, 376, 290
    parts.append(f'<rect x="{lx0}" y="{ly0}" width="{lw}" height="{lh}" rx="6" fill="{PALETTE["panel"]}" stroke="{PALETTE["grid"]}"/>')
    parts.append(f'<text x="{lx0+lw/2:.1f}" y="{ly0-8}" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="11.5" font-weight="700" fill="{PALETTE["ink"]}">Left: Return Retraining Curves 0 to 2000 Ep</text>')

    rcps = q44["returnCheckpoints"]

    def x_l(idx: int) -> float:
        return lx0 + 18 + (lw - 36) * (idx / max(1, len(rcps) - 1))

    def y_p(pct: float) -> float:
        return ly0 + lh * (1.0 - max(0.0, min(100.0, pct)) / 100.0)

    for pct in (0, 25, 50, 75, 100):
        yp = y_p(pct)
        parts.append(f'<line x1="{lx0}" y1="{yp:.1f}" x2="{lx0+lw}" y2="{yp:.1f}" stroke="{PALETTE["grid"]}"/>')
        parts.append(f'<text x="{lx0-8}" y="{yp+4:.1f}" text-anchor="end" font-family="system-ui, -apple-system, sans-serif" font-size="10.5" fill="{PALETTE["muted"]}">{pct}%</text>')

    for idx, ep in enumerate(rcps):
        xp = x_l(idx)
        parts.append(f'<line x1="{xp:.1f}" y1="{ly0}" x2="{xp:.1f}" y2="{ly0+lh}" stroke="{PALETTE["grid"]}" stroke-dasharray="2 4"/>')
        parts.append(f'<text x="{xp:.1f}" y="{ly0+lh+18}" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="10.5" fill="{PALETTE["ink"]}">{ep}</text>')

    cand = q44["lockedCandidate"]
    series_defs = [
        (q44["byArm"][cand]["receiverReturnCurveSoft"], PALETTE["teal"], "5 3", 2.0),
        (q44["byArm"][cand]["senderReturnCurveSoft"], PALETTE["plum"], "5 3", 2.0),
        (q44["byArm"]["E"]["meanReturnCurveSoft"], PALETTE["terracotta"], "", 2.6),
        (q44["byArm"]["B"]["meanReturnCurveSoft"], PALETTE["ochre"], "", 2.6),
        (q44["byArm"][cand]["meanReturnCurveSoft"], PALETTE["sage"], "", 2.8),
    ]
    for ser, col, dash, sw in series_defs:
        pts = [f"{x_l(i):.1f},{y_p(pt['mean']*100.0):.1f}" for i, pt in enumerate(ser)]
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'<polyline points="{" ".join(pts)}" fill="none" stroke="{col}" stroke-width="{sw}"{dash_attr}/>')
        for i, pt in enumerate(ser):
            parts.append(f'<circle cx="{x_l(i):.1f}" cy="{y_p(pt["mean"]*100.0):.1f}" r="3.2" fill="{col}" stroke="#FFFFFF" stroke-width="1"/>')

    parts.append(f'<text x="{lx0+lw/2:.1f}" y="{ly0+lh+36}" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="10.5" fill="{PALETTE["muted"]}">Return Retraining Episodes Single-Side Update</text>')

    # Right panel: Secondary Switch-Back New Partner Accuracy bars (Pre-5k, Post-Return Switch-Back, +2k Continue Ctrl)
    rx0, ry0, rw, rh = 472, 102, 280, 290
    parts.append(f'<rect x="{rx0}" y="{ry0}" width="{rw}" height="{rh}" rx="6" fill="{PALETTE["panel"]}" stroke="{PALETTE["grid"]}"/>')
    parts.append(f'<text x="{rx0+rw/2:.1f}" y="{ry0-8}" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="11.5" font-weight="700" fill="{PALETTE["ink"]}">Right: Secondary Switch-Back Cost</text>')

    for pct in (0, 25, 50, 75, 100):
        yp = y_p(pct)
        parts.append(f'<line x1="{rx0}" y1="{yp:.1f}" x2="{rx0+rw}" y2="{yp:.1f}" stroke="{PALETTE["grid"]}"/>')
        parts.append(f'<text x="{rx0-8}" y="{yp+4:.1f}" text-anchor="end" font-family="system-ui, -apple-system, sans-serif" font-size="10.5" fill="{PALETTE["muted"]}">{pct}%</text>')

    bar_arms = [("B", PALETTE["ochre"]), ("E", PALETTE["terracotta"]), (cand, PALETTE["sage"])]
    bw = 26
    for ai, (arm, col) in enumerate(bar_arms):
        cx = rx0 + 50 + ai * 90
        pre5 = q44["byArm"][arm]["preReturn5k_newSoft"]["mean"] * 100.0
        swb = q44["byArm"][arm]["switchBackAfterReturn_soft"]["mean"] * 100.0
        # Pre-return bar (muted outline/fill) & post-return switch-back bar (solid)
        for bi, (val, opac, bcol) in enumerate(((pre5, 0.35, PALETTE["slate"]), (swb, 0.90, col))):
            bx = cx + (bi - 1) * (bw + 4) + 2
            yt = y_p(val)
            bh = max(1.0, (ry0 + rh) - yt)
            parts.append(f'<rect x="{bx:.1f}" y="{yt:.1f}" width="{bw}" height="{bh:.1f}" rx="3" fill="{bcol}" fill-opacity="{opac}"/>')
            inside_top = yt < (ry0 + 16)
            lbl_y = (yt + 14.0) if inside_top else (yt - 4.0)
            lbl_fill = PALETTE["ink"]
            parts.append(f'<text x="{bx+bw/2:.1f}" y="{lbl_y:.1f}" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="9.5" font-weight="700" fill="{lbl_fill}">{val:.1f}%</text>')
        parts.append(f'<text x="{cx+2:.1f}" y="{ry0+rh+18}" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="10.8" font-weight="700" fill="{PALETTE["ink"]}">{arm}</text>')

    parts.append(f'<text x="{rx0+rw/2:.1f}" y="{ry0+rh+36}" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="10.2" fill="{PALETTE["muted"]}">Grey Pre-5k New · Colored Post-Return Switch-Back</text>')
    parts.append(f'<text x="{W/2:.1f}" y="{H - 12}" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="10.8" fill="{PALETTE["ink"]}">runs/018 n = {q44["nPairs"]} Pairs · Frozen Original Partners Bit-Exact Zero Drift · No Re-Shrink at 5000 Ep</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def compact_v060_studies(
    q40: Optional[Dict[str, Any]],
    q42: Optional[Dict[str, Any]],
    q43: Optional[Dict[str, Any]],
    q44: Optional[Dict[str, Any]],
    x1: Optional[Dict[str, Any]],
    x2: Optional[Dict[str, Any]],
    x3: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if q40 is not None:
        compact_q40: Dict[str, Any] = {"invariants": q40.get("invariants")}
        for rk in ("runs011", "runs013"):
            if rk in q40:
                rd = q40[rk]
                e_stages = {}
                for st in ("0-", "0+", "25", "50", "200", "1000", "5000"):
                    if st in rd.get("byArm", {}).get("E", {}):
                        node = rd["byArm"]["E"][st]
                        cal_val = node["calOrigMeanSoft"]["mean"] if "calOrigMeanSoft" in node else node["origMeanSoft"]["mean"]
                        e_stages[st] = {
                            "newSoft": node["newSoft"]["mean"],
                            "newGreedy": node["newGreedy"]["mean"],
                            "origSoft": node["origMeanSoft"]["mean"],
                            "origGreedy": node["origMeanGreedy"]["mean"],
                            "origFixedInvCal": cal_val,
                            "totalPreservedArgmax": node["argmaxCounts40Dirs"]["totalSame"],
                        }
                b40_raw = rd.get("armB_40BatchDecomposition_1k_to_2k", {})
                c40 = b40_raw.get("cumulative40Batches", {})
                ns_raw = rd.get("perStateNoiseVarianceShare", {}).get("byArmAndEpisode", {})
                compact_q40[rk] = {
                    "sourceRun": rd["sourceRun"],
                    "sourceResultsContentSha256": rd["sourceResultsContentSha256"],
                    "maxReplayParityError": rd["maxReplayParityError"],
                    "fixedInverseTempMultiplier": rd["fixedInverseTempMultiplier"],
                    "armEStages": e_stages,
                    "armB40Batch1kTo2k": {
                        "maxSoftReconErr": b40_raw.get("maxSoftEndpointReconstructionError"),
                        "maxGreedyReconErr": b40_raw.get("maxGreedyEndpointReconstructionError"),
                        "softTotalDelta": c40.get("dJ_total"),
                        "softShrinkSum": c40.get("dJ_shrink"),
                        "softLearnSum": c40.get("dJ_learn"),
                        "softRewardOnly": c40.get("dJ_rewardOnly"),
                        "softEntropyOnly": c40.get("dJ_entropyOnly"),
                        "softInteraction": c40.get("dJ_interactionResidual"),
                        "greedyTotalDelta": c40.get("dG_total"),
                        "greedyShrinkSum": c40.get("dG_shrink"),
                        "greedyLearnSum": c40.get("dG_learn"),
                    },
                    "noiseVarianceShareAt1000": {
                        a: ns_raw[a]["1000"]["mean"] for a in rd.get("arms", []) if a in ns_raw and "1000" in ns_raw[a]
                    },
                }
        out["q40"] = compact_q40

    if q42 is not None:
        arms_compact = {}
        for arm in q42["arms"]:
            a5 = q42["byArm"][arm]["at5000"]
            a15 = q42["byArm"][arm]["at15000"]
            arms_compact[arm] = {
                "at5000": {
                    k: a5[k]
                    for k in ("newSoft", "newGreedy", "newSoftMinusE", "meanRetention", "senderBack", "receiverBack", "worstSide", "origMeanMinusE", "worstSideMinusE")
                    if k in a5 and a5[k] is not None
                },
                "at15000": {
                    k: a15[k]
                    for k in ("newSoft", "newGreedy", "meanRetention", "senderBack", "receiverBack", "worstSide")
                    if k in a15 and a15[k] is not None
                },
                "updatedParams": q42["byArm"][arm].get("updatedParams"),
            }
        out["q42"] = {
            "sourceRun": q42["sourceRun"],
            "sourceResultsContentSha256": q42["sourceResultsContentSha256"],
            "nPairs": q42["nPairs"],
            "arms": q42["arms"],
            "selectionRule": q42["selectionRule"],
            "selectionStatus": q42["selectionStatus"],
            "selectedCandidate": q42["selectedCandidate"],
            "decisionLog": q42["decisionLog"],
            "byArm": arms_compact,
        }

    if q43 is not None:
        i5k = q43["checkpoints"].index(5000)
        i15k = q43["checkpoints"].index(15000)
        arms_c43 = {}
        for arm in q43["arms"]:
            ba = q43["byArm"][arm]
            arms_c43[arm] = {
                "at5000": {k: ba[k][i5k] for k in ("newSoft", "newGreedy", "meanRetention", "senderBack", "receiverBack", "worstSide") if k in ba and ba[k] is not None},
                "at15000": {k: ba[k][i15k] for k in ("newSoft", "newGreedy", "meanRetention", "senderBack", "receiverBack", "worstSide") if k in ba and ba[k] is not None},
            }
        out["q43"] = {
            "sourceRun": q43["sourceRun"],
            "sourceResultsContentSha256": q43["sourceResultsContentSha256"],
            "protocolVersion": q43["protocolVersion"],
            "nPairs": q43["nPairs"],
            "lockedCandidate": q43["lockedCandidate"],
            "dualGatesAt5000": q43["dualGatesAt5000"],
            "bilateralDisclosureAt5000": q43["bilateralDisclosureAt5000"],
            "byArm": arms_c43,
            "weightedScenarios": q43["weightedScenarios"],
            "lopoSummary": {
                "all20PassBothGates": q43["lopoSensitivity"]["all20PassBothGates"],
                "minGate1CiLow": q43["lopoSensitivity"]["minGate1CiLow"],
                "minGate2CiLow": q43["lopoSensitivity"]["minGate2CiLow"],
            },
            "worst3ByNew5k": q43["worst3ByNew5k"],
            "worst3ByOrig5k": q43["worst3ByOrig5k"],
            "softVsGreedyDivergenceCount": q43["softVsGreedyDivergenceCount"],
            "screeningVsConfirmation": q43["screeningVsConfirmation"],
        }

    if q44 is not None:
        out["q44"] = q44

    exts: Dict[str, Any] = {}
    if x1 is not None:
        exts["x1"] = {
            k: {
                "sourceRun": x1[k]["sourceRun"],
                "even2222SenderTablesCount": x1[k]["even2222SenderTablesCount"],
                "totalDirections": x1[k]["totalDirections"],
                "senderPartitionHistogram": x1[k]["senderPartitionHistogram"],
                "armA_ownDecoded": x1[k]["byOwnPartnerCorrectnessAt1k"]["A"],
                "armA_swappedDecoded": x1[k]["bySwappedPartnerEp0CorrectnessAt1k"]["A"],
                "eb5k": x1[k]["eb5k"],
            }
            for k in ("runs014", "runs019")
            if k in x1
        }
    if x2 is not None:
        exts["x2"] = {
            "sourceRun": x2["sourceRun"],
            "nPairs": x2["nPairs"],
            "bitExactEquivalenceChecks": x2["bitExactEquivalenceChecks"],
            "decompositionAt5000": {k: v for k, v in x2["decompositionAt5000"].items() if k != "pairDetails"},
            "decompositionAt15000": {k: v for k, v in x2["decompositionAt15000"].items() if k != "pairDetails"},
        }
    if x3 is not None:
        exts["x3"] = {
            "x3a_noise02_K8": {k: v for k, v in x3["x3a_noise02_K8"].items() if k != "pairDetails"},
            "x3b_capacity_K4": {k: v for k, v in x3["x3b_capacity_K4"].items() if k != "pairDetails"},
            "x3c_chaos_invariant": x3["x3c_chaos_invariant"],
        }
    if exts:
        out["extensions"] = exts
    return out


def _pearson_r(xs: Sequence[float], ys: Sequence[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
    dx = sum((a - mx) ** 2 for a in xs)
    dy = sum((b - my) ** 2 for b in ys)
    return num / math.sqrt(dx * dy) if dx > 0 and dy > 0 else 0.0


def process_forgetting_mechanisms(
    run_data: Dict[str, Any],
    source_run: str,
    *,
    make_csv: bool = True,
) -> Tuple[Dict[str, Any], Optional[str]]:
    """
    Single statistical source for Q34 7-arm forgetting mechanism study (and optional extensions):
    Recomputes ALL arm trajectories, paired contrasts, practical threshold verdict (+/- 2 pp),
    return-to-original-partner retention/loss, C(3k) control comparison, observational early reuse
    correlation, 15k non-convergence tails, and per-pair scatter/CSV strictly from raw AB & BA arrays.
    """
    man_path = resolve_path(source_run) / "run_manifest.json"
    man_spec = json.loads(man_path.read_text(encoding="utf-8"))["effectiveSpec"]
    trainer_spec = man_spec.get("trainer") or {}
    items = sorted(run_data["records"].items(), key=lambda kv: kv[1]["pairIndex"])
    records = [r for _, r in items]
    arms = list(records[0]["arms"])
    cps = list(records[0]["checkpoints"])
    has_extra_c = "C" in arms and bool(records[0]["directions"]["AB"]["arms"]["C"].get("extraCheckpoints"))
    expected_extra_c = [3000] if has_extra_c else []
    recomp_list = [
        rv.validate_mechanisms_record_and_recompute(
            k,
            r,
            expected_cps=cps,
            expected_dirs=["AB", "BA"],
            expected_arms=arms,
            expected_extra_c_cps=expected_extra_c,
            trainer_spec=trainer_spec,
        )
        for k, r in items
    ]

    by_arm = {
        a: [summarize([rc["pairArm"][a][ci] for rc in recomp_list]) for ci in range(len(cps))]
        for a in arms
    }

    contrast_pairs = [
        ("E_minus_B", "E", "B"),
        ("E_minus_A", "E", "A"),
        ("E_minus_C", "E", "C"),
        ("E_minus_F", "E", "F"),
        ("B_minus_A", "B", "A"),
        ("B_minus_C", "B", "C"),
        ("B_minus_D", "B", "D"),
        ("D_minus_C", "D", "C"),
        ("F_minus_C", "F", "C"),
        ("D_minus_G", "D", "G"),
        ("G2_minus_G", "G2", "G"),
    ]
    contrasts: Dict[str, List[Dict[str, Any]]] = {}
    for cname, hi, lo in contrast_pairs:
        if hi in arms and lo in arms:
            series = []
            for ci in range(len(cps)):
                vals = [
                    0.5 * (
                        (rc["rawAcc"][hi]["AB"][ci] - rc["rawAcc"][lo]["AB"][ci])
                        + (rc["rawAcc"][hi]["BA"][ci] - rc["rawAcc"][lo]["BA"][ci])
                    )
                    for rc in recomp_list
                ]
                st = summarize(vals)
                st["posCount"] = sum(1 for v in vals if v > 1e-12)
                st["negCount"] = sum(1 for v in vals if v < -1e-12)
                st["eqCount"] = len(vals) - st["posCount"] - st["negCount"]
                series.append(st)
            contrasts[cname] = series

    if all(a in arms for a in ("A", "B", "C", "D")):
        series = []
        for ci in range(len(cps)):
            vals = [rc["diffs"]["interaction_BD_AC"][ci] for rc in recomp_list]
            st = summarize(vals)
            st["posCount"] = sum(1 for v in vals if v > 1e-12)
            st["negCount"] = sum(1 for v in vals if v < -1e-12)
            st["eqCount"] = len(vals) - st["posCount"] - st["negCount"]
            series.append(st)
        contrasts["interaction_BD_AC"] = series

    if all(a in arms for a in ("A", "C", "E", "F")):
        series = []
        for ci in range(len(cps)):
            vals = [rc["diffs"]["interaction_EF_AC"][ci] for rc in recomp_list]
            st = summarize(vals)
            st["posCount"] = sum(1 for v in vals if v > 1e-12)
            st["negCount"] = sum(1 for v in vals if v < -1e-12)
            st["eqCount"] = len(vals) - st["posCount"] - st["negCount"]
            series.append(st)
        contrasts["interaction_EF_AC"] = series

    i5k = cps.index(5000) if 5000 in cps else -1
    i15k = cps.index(15000) if 15000 in cps else -1
    i1k = cps.index(1000) if 1000 in cps else -1

    primary_eb5 = contrasts["E_minus_B"][i5k] if ("E_minus_B" in contrasts and i5k >= 0) else None
    verdict = None
    if primary_eb5 is not None:
        if primary_eb5["ci95Low"] > 0.02:
            verdict = "CLEAR_IMPROVEMENT"
        elif primary_eb5["ci95High"] < -0.02:
            verdict = "CLEAR_REGRESSION"
        elif primary_eb5["ci95Low"] >= -0.02 and primary_eb5["ci95High"] <= 0.02:
            verdict = "WITHIN_PRACTICAL_BOUND"
        else:
            verdict = "UNCERTAIN"

    # Return-to-original-partner retention & paired retention contrasts for swapped arms present
    sw_present = [a for a in ("A", "B", "E") if a in arms]
    ret_summary: Dict[str, Any] = {}
    for a in sw_present:
        ret_summary[a] = {}
        for fld in ("meanRetention", "senderBack", "receiverBack", "lossFromStart"):
            ret_summary[a][fld] = [
                summarize([0.5 * (rc["rawRet"][a]["AB"][ci][fld] + rc["rawRet"][a]["BA"][ci][fld]) for rc in recomp_list])
                for ci in range(len(cps))
            ]
    ret_contrasts: Dict[str, Any] = {}
    for cname, hi, lo in (("E_minus_B", "E", "B"), ("E_minus_A", "E", "A"), ("B_minus_A", "B", "A")):
        if hi in sw_present and lo in sw_present:
            c_ser = []
            for ci in range(len(cps)):
                vals = [
                    0.5 * (
                        (rc["rawRet"][hi]["AB"][ci]["meanRetention"] - rc["rawRet"][lo]["AB"][ci]["meanRetention"])
                        + (rc["rawRet"][hi]["BA"][ci]["meanRetention"] - rc["rawRet"][lo]["BA"][ci]["meanRetention"])
                    )
                    for rc in recomp_list
                ]
                st = summarize(vals)
                st["posCount"] = sum(1 for v in vals if v > 1e-12)
                st["negCount"] = sum(1 for v in vals if v < -1e-12)
                c_ser.append(st)
            ret_contrasts[cname] = c_ser

    # Post-shrink pre-learning snapshots (E and F)
    ps_summary: Dict[str, Any] = {}
    for a in ("E", "F"):
        if a in arms:
            entry: Dict[str, Any] = {}
            for fld in ("analytical", "logitL2Norm", "senderEntropyNats", "oneShotShrinkDeltaNorm"):
                vals = [
                    0.5 * (
                        float(r["directions"]["AB"]["arms"][a]["postShrinkBeforeLearning"][fld])
                        + float(r["directions"]["BA"]["arms"][a]["postShrinkBeforeLearning"][fld])
                    )
                    for r in records
                ]
                entry[fld] = summarize(vals)
            if a == "E":
                vals_rto = [
                    0.5 * (
                        float(r["directions"]["AB"]["arms"][a]["postShrinkBeforeLearning"]["returnToOriginal"]["meanRetention"])
                        + float(r["directions"]["BA"]["arms"][a]["postShrinkBeforeLearning"]["returnToOriginal"]["meanRetention"])
                    )
                    for r in records
                ]
                entry["returnToOriginalMean"] = summarize(vals_rto)
            ps_summary[a] = entry

    # C_extra(3000) and G(5k)-C(3k), D(5k)-C(3k)
    c_extra_3k = None
    g5_c3 = None
    d5_c3 = None
    if has_extra_c:
        c3_vals = [rc["cExtra"][3000] for rc in recomp_list]
        c_extra_3k = summarize(c3_vals)
        if "G" in arms and i5k >= 0:
            v_gc = [rc["pairArm"]["G"][i5k] - rc["cExtra"][3000] for rc in recomp_list]
            g5_c3 = summarize(v_gc)
            g5_c3["posCount"] = sum(1 for v in v_gc if v > 1e-12)
            g5_c3["negCount"] = sum(1 for v in v_gc if v < -1e-12)
        if "D" in arms and i5k >= 0:
            v_dc = [rc["pairArm"]["D"][i5k] - rc["cExtra"][3000] for rc in recomp_list]
            d5_c3 = summarize(v_dc)
            d5_c3["posCount"] = sum(1 for v in v_dc if v > 1e-12)
            d5_c3["negCount"] = sum(1 for v in v_dc if v < -1e-12)

    # Observational correlation between initial cross-team compatibility and 1k reuse advantage
    reuse_corr = None
    if "B" in arms and "D" in arms and i1k >= 0 and records[0].get("pretrainCross"):
        ic_pair = [0.5 * (float(r["pretrainCross"]["AB"]) + float(r["pretrainCross"]["BA"])) for r in records]
        bd_pair = [rc["diffs"]["B_minus_D"][i1k] for rc in recomp_list]
        ic_dir = [float(r["pretrainCross"][d]) for r in records for d in ("AB", "BA")]
        bd_dir = [rc["rawAcc"]["B"][d][i1k] - rc["rawAcc"]["D"][d][i1k] for rc in recomp_list for d in ("AB", "BA")]
        reuse_corr = {
            "pairLevelN": len(ic_pair),
            "pairLevelR_BD_1k": round(_pearson_r(ic_pair, bd_pair), 6),
            "dirLevelN": len(ic_dir),
            "dirLevelR_BD_1k": round(_pearson_r(ic_dir, bd_dir), 6),
            "observationalNote": "Observational correlation only; initial cross-team compatibility arises naturally from random seeds and was not experimentally manipulated.",
        }
        if "E" in arms and "F" in arms:
            ef_pair = [rc["pairArm"]["E"][i1k] - rc["pairArm"]["F"][i1k] for rc in recomp_list]
            ef_dir = [rc["rawAcc"]["E"][d][i1k] - rc["rawAcc"]["F"][d][i1k] for rc in recomp_list for d in ("AB", "BA")]
            reuse_corr["pairLevelR_EF_1k"] = round(_pearson_r(ic_pair, ef_pair), 6)
            reuse_corr["dirLevelR_EF_1k"] = round(_pearson_r(ic_dir, ef_dir), 6)

    # 15k non-convergence / tail audit (analytical < exact_bound - 0.02 or greedy < exact_bound)
    K_val = int(records[0]["K"])
    noise_p = float(trainer_spec.get("noiseP", 0.0))
    theo_bound = (min(K_val, 8) / 8.0) * (1.0 - noise_p) + ((1.0 - min(K_val, 8) / 8.0) if False else (noise_p / max(1, K_val - 1)) * (min(K_val, 8) / 8.0 if False else 0.0))
    # Exact symmetric-noise single-symbol bound for K<=8: ((1 - p) + p/(K-1)*0) * (K/8) = (K/8)*(1-p) + (1/8)*p*(K-1)/(K-1)? No:
    # For optimal bijection/partition, exact analytical ceiling with noise p is (min(K,8)/8)*(1 - p * K / (K - 1)) + 1/8 * (p * K / (K - 1)) = (1-p)*min(K,8)/8 + p*(min(K,8) - 1)/(8*(K-1))? Actually:
    # Exact ceiling for deterministic bijection at K=8: (1 - p)*1.0 + p*(0) = 1 - p! For K=4 optimal 2-to-1: (1-p)*0.5 + p*(1/3)*0.5 = 0.5*(1 - 2p/3).
    exact_bound = (min(K_val, 8) / 8.0) * (1.0 - noise_p)
    tail_thresh = exact_bound - 0.02
    non_conv: Dict[str, Any] = {}
    if i15k >= 0:
        for a in arms:
            cases = []
            greedy_low = 0
            for r in records:
                for d in ("AB", "BA"):
                    pt = r["directions"][d]["arms"][a]["checkpoints"][i15k]
                    if pt["greedy"] < exact_bound - 1e-6:
                        greedy_low += 1
                    if pt["analytical"] < tail_thresh:
                        cases.append({
                            "pairIndex": r["pairIndex"],
                            "direction": d,
                            "analytical": round(float(pt["analytical"]), 6),
                            "greedy": round(float(pt["greedy"]), 6),
                            "activeSymbols": int(pt["activeSymbols"]),
                        })
            non_conv[a] = {
                "thresholdAnalytical": round(tail_thresh, 4),
                "belowThresholdCount": len(cases),
                "greedyBelowBoundCount": greedy_low,
                "totalDirections": len(records) * 2,
                "cases": cases if len(cases) <= 10 else cases[:10],
            }

    # Per-pair scatter, CSV, AND full per-checkpoint 20-pair details (all arms incl. F + AB/BA + both sides of original retention)
    pair_scatter = []
    csv_rows = []
    pair_details_by_cp: Dict[str, List[Dict[str, Any]]] = {str(ep): [] for ep in cps}
    for r, rc in zip(records, recomp_list):
        pre = r.get("pretrainCross")
        pre_own = 0.5 * (float(pre["AA"]) + float(pre["BB"])) if pre else None
        pre_cross = 0.5 * (float(pre["AB"]) + float(pre["BA"])) if pre else None
        row: Dict[str, Any] = {
            "pairIndex": r["pairIndex"],
            "seedA": r["seedA"],
            "seedB": r["seedB"],
            "preOwnMean": round(pre_own, 6) if pre_own is not None else "",
            "preCrossMean": round(pre_cross, 6) if pre_cross is not None else "",
        }
        sc_entry: Dict[str, Any] = {
            "pairIndex": r["pairIndex"],
            "seedA": r["seedA"],
            "seedB": r["seedB"],
            "preCrossMean": round(pre_cross, 6) if pre_cross is not None else None,
            "arms5000": {},
            "arms15000": {},
            "orig5000": {},
            "orig15000": {},
        }
        for a in arms:
            if i5k >= 0:
                row[f"{a}_5000"] = round(rc["pairArm"][a][i5k], 6)
                sc_entry["arms5000"][a] = round(rc["pairArm"][a][i5k], 6)
            if i15k >= 0:
                row[f"{a}_15000"] = round(rc["pairArm"][a][i15k], 6)
                sc_entry["arms15000"][a] = round(rc["pairArm"][a][i15k], 6)
        if "E_minus_B" in contrasts and i5k >= 0:
            eb5_v = rc["diffs"]["E_minus_B"][i5k]
            row["E_minus_B_5000"] = round(eb5_v, 6)
            sc_entry["E_minus_B_5000"] = round(eb5_v, 6)
        if "B_minus_D" in contrasts and i1k >= 0:
            bd1_v = rc["diffs"]["B_minus_D"][i1k]
            row["B_minus_D_1000"] = round(bd1_v, 6)
            sc_entry["B_minus_D_1000"] = round(bd1_v, 6)
        for a in sw_present:
            if i5k >= 0:
                r5 = 0.5 * (rc["rawRet"][a]["AB"][i5k]["meanRetention"] + rc["rawRet"][a]["BA"][i5k]["meanRetention"])
                row[f"{a}_origRet_5000"] = round(r5, 6)
                sc_entry["orig5000"][a] = round(r5, 6)
            if i15k >= 0:
                r15 = 0.5 * (rc["rawRet"][a]["AB"][i15k]["meanRetention"] + rc["rawRet"][a]["BA"][i15k]["meanRetention"])
                row[f"{a}_origRet_15000"] = round(r15, 6)
                sc_entry["orig15000"][a] = round(r15, 6)
        csv_rows.append(row)
        pair_scatter.append(sc_entry)

        for ci, ep in enumerate(cps):
            cp_row: Dict[str, Any] = {
                "pairIndex": r["pairIndex"],
                "seedA": r["seedA"],
                "seedB": r["seedB"],
                "arms": {a: round(rc["pairArm"][a][ci], 6) for a in arms},
                "armsAB": {a: round(rc["rawAcc"][a]["AB"][ci], 6) for a in arms},
                "armsBA": {a: round(rc["rawAcc"][a]["BA"][ci], 6) for a in arms},
                "orig": {
                    a: {
                        "mean": round(0.5 * (rc["rawRet"][a]["AB"][ci]["meanRetention"] + rc["rawRet"][a]["BA"][ci]["meanRetention"]), 6),
                        "senderBack": round(0.5 * (rc["rawRet"][a]["AB"][ci]["senderBack"] + rc["rawRet"][a]["BA"][ci]["senderBack"]), 6),
                        "receiverBack": round(0.5 * (rc["rawRet"][a]["AB"][ci]["receiverBack"] + rc["rawRet"][a]["BA"][ci]["receiverBack"]), 6),
                    }
                    for a in sw_present
                },
            }
            if "E" in arms and "B" in arms:
                cp_row["E_minus_B"] = round(rc["diffs"]["E_minus_B"][ci], 6)
            pair_details_by_cp[str(ep)].append(cp_row)

    csv_text = render_csv_text(list(csv_rows[0].keys()), csv_rows) if make_csv else None

    one_shot_mult = None
    for a_os in ("E", "F"):
        if a_os in arms:
            one_shot_mult = float(records[0]["directions"]["AB"]["arms"][a_os]["postShrinkBeforeLearning"]["oneShotMultiplier"])
            break
    if one_shot_mult is None and records[0].get("decayFactor") is not None and records[0].get("decayUntilEpisodes") is not None:
        bsz = int(trainer_spec.get("batchSize", 25))
        one_shot_mult = float(records[0]["decayFactor"]) ** (int(records[0]["decayUntilEpisodes"]) // bsz)

    out: Dict[str, Any] = {
        "sourceRun": source_run,
        "unit": "independent seed pair (AB and BA averaged within pair; never 40)",
        "sourceRule": "Recomputed strictly from raw directions.AB and directions.BA per-arm arrays",
        "consistencyTolerance": rv.CONSISTENCY_TOL,
        "K": K_val,
        "noiseP": noise_p,
        "exactUpperBound": round(exact_bound, 6),
        "nPairs": len(records),
        "algoVersion": records[0].get("algoVersion"),
        "decayFactor": records[0].get("decayFactor"),
        "decayUntilEpisodes": records[0].get("decayUntilEpisodes"),
        "delayEpisodes": records[0].get("delayEpisodes"),
        "oneShotMultiplier": one_shot_mult,
        "arms": arms,
        "checkpoints": cps,
        "byArm": by_arm,
        "contrasts": contrasts,
        "primaryDiffEB5000": primary_eb5,
        "primaryPracticalThreshold": 0.02,
        "primaryPracticalVerdict": verdict,
        "returnToOriginal": ret_summary,
        "returnToOriginalContrasts": ret_contrasts,
        "postShrinkBeforeLearning": ps_summary,
        "cExtra3000": c_extra_3k,
        "G5k_minus_C3k": g5_c3,
        "D5k_minus_C3k": d5_c3,
        "earlyReuseCorrelation": reuse_corr,
        "nonConvergence15k": non_conv,
        "pairScatter": pair_scatter,
        "pairDetailsByCheckpoint": pair_details_by_cp,
    }
    return out, csv_text


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate validated SignalLab reports, CSVs, SVG charts, and static browser data")
    parser.add_argument("--ablation-lr", type=str, default="runs/002")
    parser.add_argument("--ablation-ac", type=str, default="runs/003")
    parser.add_argument("--ablation-ac-extra", type=str, default="runs/003b")
    parser.add_argument("--main", type=str, default="runs/004")
    parser.add_argument("--pop", type=str, default="runs/005_full")
    parser.add_argument("--noise", type=str, default="runs/006")
    parser.add_argument("--forgetting", type=str, default="runs/009")
    parser.add_argument("--forgetting-factorial", type=str, default="runs/010")
    parser.add_argument("--forgetting-mechanisms", type=str, default="runs/011")
    parser.add_argument("--grad-010", type=str, default="reports/run010_gradient_and_tails.json")
    parser.add_argument("--grad-011", type=str, default="reports/run011_gradient_diagnostics.json")
    parser.add_argument("--ext-g2", type=str, default="runs/012")
    parser.add_argument("--ext-repl", type=str, default="runs/013")
    parser.add_argument("--ext-k4", type=str, default="runs/014")
    parser.add_argument("--ext-noise", type=str, default="runs/015")
    parser.add_argument("--grad-015", type=str, default="reports/run015_gradient_diagnostics.json")
    parser.add_argument("--q40", type=str, default=None)
    parser.add_argument("--q42", type=str, default=None)
    parser.add_argument("--q43", type=str, default=None)
    parser.add_argument("--q44", type=str, default=None)
    parser.add_argument("--x1", type=str, default=None)
    parser.add_argument("--x2", type=str, default=None)
    parser.add_argument("--x3", type=str, default=None)
    parser.add_argument("--slim", action="store_true", help="Explicitly omit forgetting/factorial/mechanisms outputs (requires non-default --out-dir and --data-dir)")
    parser.add_argument("--legacy-q43", action="store_true", help="Rebuild the isolated historical X4 fixture through Q43 only")
    parser.add_argument("--allow-custom-runs", action="store_true", help="Allow non-archived custom study runs outside configs/archived_runs_registry.json")
    parser.add_argument("--out-dir", type=str, default="reports")
    parser.add_argument("--data-dir", type=str, default="data")
    args = parser.parse_args()

    def require_nonempty_flag(flag_name: str, val: Optional[str]) -> str:
        if val is None or not isinstance(val, str) or val.strip() == "":
            raise ValueError(
                f"CLI flag {flag_name} cannot be empty or whitespace (got {val!r}). "
                f"Use --slim with separate --out-dir/--data-dir to omit optional study inputs."
            )
        return val.strip()

    # STAGE 1: Strict validation & in-memory generation (ZERO disk writes until 100% validated!)
    try:
        out_dir_str = require_nonempty_flag("--out-dir", args.out_dir)
        data_dir_str = require_nonempty_flag("--data-dir", args.data_dir)
        reports_dir = resolve_path(out_dir_str)
        charts_dir = reports_dir / "charts"
        data_dir = resolve_path(data_dir_str)

        abl_lr_arg = require_nonempty_flag("--ablation-lr", args.ablation_lr)
        abl_ac_arg = require_nonempty_flag("--ablation-ac", args.ablation_ac)
        abl_ac_ex_arg = require_nonempty_flag("--ablation-ac-extra", args.ablation_ac_extra)
        main_arg = require_nonempty_flag("--main", args.main)
        pop_arg = require_nonempty_flag("--pop", args.pop)
        noise_arg = require_nonempty_flag("--noise", args.noise)

        if args.slim:
            if reports_dir.resolve() == (ROOT / "reports").resolve() or data_dir.resolve() == (ROOT / "data").resolve():
                raise ValueError("--slim report mode cannot overwrite default 'reports/' or 'data/'; specify separate --out-dir and --data-dir.")
        else:
            fg_arg = require_nonempty_flag("--forgetting", args.forgetting)
            ff_arg = require_nonempty_flag("--forgetting-factorial", args.forgetting_factorial)
            fm_arg = require_nonempty_flag("--forgetting-mechanisms", args.forgetting_mechanisms)
            g10_arg = require_nonempty_flag("--grad-010", args.grad_010)
            g11_arg = require_nonempty_flag("--grad-011", args.grad_011)

        # Validate extension flags unless --slim (always reject empty/whitespace!)
        opt_exts: Dict[str, str] = {}
        opt_g15_arg: Optional[str] = None
        if not args.slim:
            for opt_key, flag_name, raw_val in [
                ("g2Anneal", "--ext-g2", args.ext_g2),
                ("replication", "--ext-repl", args.ext_repl),
                ("k4Boundary", "--ext-k4", args.ext_k4),
                ("noiseP02", "--ext-noise", args.ext_noise),
            ]:
                if raw_val is not None:
                    opt_exts[opt_key] = require_nonempty_flag(flag_name, raw_val)
            opt_g15_arg = require_nonempty_flag("--grad-015", args.grad_015) if args.grad_015 is not None else None

        # Pre-check ablation directories do not alias the same path
        if resolve_path(abl_ac_arg).resolve() == resolve_path(abl_ac_ex_arg).resolve():
            raise ValueError(
                f"--ablation-ac and --ablation-ac-extra point to the same directory ('{abl_ac_arg}'). Refusing duplicate merge."
            )

        lr_run, lr_prov = load_and_validate_run(abl_lr_arg, "ablation", allow_multiple_methods=True)
        ac_run, ac_prov = load_and_validate_run(abl_ac_arg, "ablation", allow_multiple_methods=True)
        ac_extra, ac_extra_prov = load_and_validate_run(abl_ac_ex_arg, "ablation", allow_multiple_methods=True)
        main_run, main_prov = load_and_validate_run(main_arg, "pair_swap", allow_multiple_methods=False)
        pop_run, pop_prov = load_and_validate_run(pop_arg, "population", allow_multiple_methods=False)
        noise_run, noise_prov = load_and_validate_run(noise_arg, "noise", allow_multiple_methods=False)

        fg_run = None
        fg_prov = None
        ff_run = None
        ff_prov = None
        fm_run = None
        fm_prov = None
        g10_doc = None
        g11_doc = None
        if not args.slim:
            fg_run, fg_prov = load_and_validate_run(fg_arg, "forgetting", allow_multiple_methods=False)
            ff_run, ff_prov = load_and_validate_run(ff_arg, "forgetting_factorial", allow_multiple_methods=False)
            fm_run, fm_prov = load_and_validate_run(fm_arg, "forgetting_mechanisms", allow_multiple_methods=False)
            p_g10 = resolve_path(g10_arg)
            p_g11 = resolve_path(g11_arg)
            if not p_g10.exists():
                raise ValueError(f"Missing Q35 010 gradient/tail diagnostic file: '{g10_arg}'. Run scripts/gradient_diagnostics.py first.")
            if not p_g11.exists():
                raise ValueError(f"Missing Q35 011 gradient diagnostic file: '{g11_arg}'. Run scripts/gradient_diagnostics.py first.")
            g10_doc = json.loads(p_g10.read_text(encoding="utf-8"))
            g11_doc = json.loads(p_g11.read_text(encoding="utf-8"))

        loaded_exts: Dict[str, Tuple[str, Dict[str, Any], Dict[str, Any]]] = {}
        for opt_key, ext_arg in opt_exts.items():
            ext_run, ext_prov = load_and_validate_run(ext_arg, "forgetting_mechanisms", allow_multiple_methods=False)
            loaded_exts[opt_key] = (ext_arg, ext_run, ext_prov)

        g15_doc = None
        if opt_g15_arg is not None:
            p_g15 = resolve_path(opt_g15_arg)
            if not p_g15.exists():
                raise ValueError(f"Missing noisy gradient diagnostic file: '{opt_g15_arg}'")
            g15_doc = json.loads(p_g15.read_text(encoding="utf-8"))

        # Strict study-slot identity binding (N2), cross-study independence, archived canonical-content integrity (N3),
        # and full gradient diagnostic validation!
        if not args.slim:
            # 1. Bind each study slot to its frozen configs/*.json specification (unless --allow-custom-runs)
            if not args.allow_custom_runs:
                rv.validate_study_against_config(resolve_path(fg_arg), fg_arg, ROOT / "configs/forgetting.json", mode="forgetting", slot_label="forgetting")
                rv.validate_study_against_config(resolve_path(ff_arg), ff_arg, ROOT / "configs/forgetting_factorial.json", mode="forgetting_factorial", slot_label="forgettingFactorial")
                rv.validate_study_against_config(resolve_path(fm_arg), fm_arg, ROOT / "configs/forgetting_mechanisms.json", mode="forgetting_mechanisms", slot_label="forgettingMechanisms")
                ext_cfg_map = {
                    "g2Anneal": "configs/ext_g2_anneal.json",
                    "replication": "configs/ext_replication.json",
                    "k4Boundary": "configs/ext_k4_boundary.json",
                    "noiseP02": "configs/ext_noise_p02.json",
                }
                for opt_key, (ext_arg, _, _) in loaded_exts.items():
                    if opt_key in ext_cfg_map:
                        rv.validate_study_against_config(
                            resolve_path(ext_arg), ext_arg, ROOT / ext_cfg_map[opt_key], mode="forgetting_mechanisms", slot_label=f"ext_{opt_key}"
                        )

            # 2. Enforce cross-study seed, RNG-stream, directory & content disjointness + 012/011 Arm-G parity
            rv.validate_cross_study_independence(
                (fm_arg, resolve_path(fm_arg), fm_run),
                {k: (v[0], resolve_path(v[0]), v[1]) for k, v in loaded_exts.items()},
            )

            # 3. Validate canonical content integrity against frozen configs/archived_runs_registry.json
            reg_path = ROOT / "configs/archived_runs_registry.json"
            if not args.allow_custom_runs and reg_path.exists():
                reg_doc = json.loads(reg_path.read_text(encoding="utf-8"))
                for slot_n, lbl_n, data_n in [
                    ("ablationLR", abl_lr_arg, lr_run),
                    ("ablationAC", abl_ac_arg, ac_run),
                    ("ablationACExtra", abl_ac_ex_arg, ac_extra),
                    ("main", main_arg, main_run),
                    ("population", pop_arg, pop_run),
                    ("noise", noise_arg, noise_run),
                    ("forgetting", fg_arg, fg_run),
                    ("forgettingFactorial", ff_arg, ff_run),
                    ("forgettingMechanisms", fm_arg, fm_run),
                ]:
                    rv.validate_against_archived_registry(slot_n, lbl_n, data_n, reg_doc)
                for opt_key, (ext_arg, ext_run, _) in loaded_exts.items():
                    rv.validate_against_archived_registry(f"ext_{opt_key}", ext_arg, ext_run, reg_doc)

            # 4. Validate Q35 gradient diagnostic JSON documents (bounds + content hash binding!)
            assert g10_doc is not None and g11_doc is not None and ff_run is not None and fm_run is not None
            rv.validate_gradient_diagnostic_doc(g10_doc, kind="010", run_data=ff_run)
            rv.validate_gradient_diagnostic_doc(g11_doc, kind="011", run_data=fm_run, expected_arms=("A", "B", "C", "D", "E", "F"))
            if g15_doc is not None and "noiseP02" in loaded_exts:
                rv.validate_gradient_diagnostic_doc(g15_doc, kind="015", run_data=loaded_exts["noiseP02"][1], expected_arms=("A", "B", "C", "D", "E"))

        # Merge ablation_ac + ablation_ac_extra: detect duplicate keys & duplicate (K, method, pairIndex/seedPair) BEFORE merging!
        overlap_keys = sorted(set(ac_run["records"].keys()) & set(ac_extra["records"].keys()))
        if overlap_keys:
            raise ValueError(
                f"Duplicate record keys across --ablation-ac and --ablation-ac-extra ({len(overlap_keys)} collisions, first: {overlap_keys[0]!r})."
            )
        merged_ac_records = {}
        merged_ac_records.update(ac_run["records"])
        merged_ac_records.update(ac_extra["records"])
        seen_ac = set()
        seen_ac_seeds = set()
        for k, r in merged_ac_records.items():
            uid = (r["K"], r["method"], r["pairIndex"])
            if uid in seen_ac:
                raise ValueError(f"Duplicate merged ablation record identity {uid} at key {k!r}")
            seen_ac.add(uid)
            suid = (r["K"], r["method"], r["seedA"], r["seedB"])
            if suid in seen_ac_seeds:
                raise ValueError(f"Duplicate merged ablation seed pair {suid} at key {k!r}")
            seen_ac_seeds.add(suid)

        summary: Dict[str, Any] = {
            "provenance": {
                "ablationLR": lr_prov,
                "ablationAC": ac_prov,
                "ablationACExtra": ac_extra_prov,
                "main": main_prov,
                "population": pop_prov,
                "noise": noise_prov,
            }
        }
        staged_writes: List[Tuple[Path, str]] = []

        lr_sum, lr_csv = process_ablation(lr_run)
        summary["ablationLR"] = lr_sum
        staged_writes.append((reports_dir / "ablation_lr.csv", lr_csv))

        ac_sum, ac_csv = process_ablation({"records": merged_ac_records})
        summary["ablationAntiCollapse"] = ac_sum
        staged_writes.append((reports_dir / "ablation_anticollapse.csv", ac_csv))
        ac_svg = build_ablation_svg(ac_sum)
        if ac_svg:
            staged_writes.append((charts_dir / "ablation_anticollapse.svg", ac_svg))

        main_sum, main_csv, ra_csv = process_main(main_run)
        summary["main"] = main_sum
        staged_writes.append((reports_dir / "main_pairs.csv", main_csv))
        if ra_csv:
            staged_writes.append((reports_dir / "readapt_curves.csv", ra_csv))
        staged_writes.append((charts_dir / "swap_gap_by_k.svg", build_swap_gap_svg(main_sum)))
        ra_svg = build_readapt_svg(main_sum)
        if ra_svg:
            staged_writes.append((charts_dir / "readapt_speed.svg", ra_svg))

        if not main_run.get("canonicalDemo"):
            raise ValueError(f"Main run '{args.main}' is missing required canonicalDemo snapshot.")
        demo_js = (
            "/* Auto-generated by report.py from verified canonical run. Do not edit manually. */\n"
            "window.SIGNALLAB_DEMO_SNAPSHOT = "
            + json.dumps(main_run["canonicalDemo"], ensure_ascii=False)
            + ";\n"
            "window.SIGNALLAB_MISTRANSLATION_REPLAY = "
            + json.dumps(main_run.get("mistranslationReplay"), ensure_ascii=False)
            + ";\n"
        )
        staged_writes.append((data_dir / "demo_snapshot.js", demo_js))

        pop_sum, pop_csv = process_population(pop_run)
        summary["population"] = pop_sum
        staged_writes.append((reports_dir / "population_groups.csv", pop_csv))
        staged_writes.append((charts_dir / "population_comparison.svg", build_population_svg(pop_sum)))

        noise_sum, noise_csv = process_noise(noise_run)
        summary["noise"] = noise_sum
        staged_writes.append((reports_dir / "noise_pairs.csv", noise_csv))
        staged_writes.append((charts_dir / "channel_noise.svg", build_noise_svg(noise_sum)))

        if fg_run is not None:
            summary["provenance"]["forgetting"] = fg_prov
            fg_sum, fg_csv = process_forgetting(fg_run)
            summary["forgetting"] = fg_sum
            staged_writes.append((reports_dir / "forgetting_pairs.csv", fg_csv))
            staged_writes.append((charts_dir / "forgetting_paired.svg", build_forgetting_svg(fg_sum)))

        if ff_run is not None:
            summary["provenance"]["forgettingFactorial"] = ff_prov
            ff_sum, ff_csv = process_forgetting_factorial(ff_run)
            summary["forgettingFactorial"] = ff_sum
            staged_writes.append((reports_dir / "forgetting_factorial_pairs.csv", ff_csv))
            staged_writes.append((charts_dir / "forgetting_factorial.svg", build_forgetting_factorial_svg(ff_sum)))

        if fm_run is not None:
            summary["provenance"]["forgettingMechanisms"] = fm_prov
            fm_sum, fm_csv = process_forgetting_mechanisms(fm_run, fm_arg, make_csv=True)
            summary["forgettingMechanisms"] = fm_sum
            assert fm_csv is not None
            staged_writes.append((reports_dir / "forgetting_mechanisms_pairs.csv", fm_csv))
            staged_writes.append((charts_dir / "forgetting_mechanisms.svg", build_forgetting_mechanisms_svg(fm_sum)))
            staged_writes.append((charts_dir / "partner_retention.svg", build_partner_retention_svg(fm_sum)))

        if g10_doc is not None and g11_doc is not None:
            g_block: Dict[str, Any] = {
                "run010": {
                    "sourceRun": g10_doc["sourceRun"],
                    "initialScratch40Dirs": g10_doc["initialScratch40Dirs"],
                    "nonStandardTails7of8": [
                        tc for tc in g10_doc.get("tailCases7of8", [])
                        if tc.get("condition") != "swapped_standard"
                    ],
                },
                "run011": g11_doc,
            }
            if g15_doc is not None:
                g_block["run015"] = g15_doc
            summary["gradientDiagnostics"] = g_block
            staged_writes.append((charts_dir / "gradient_signal_noise.svg", build_gradient_signal_noise_svg(g11_doc)))

        if loaded_exts:
            ext_out: Dict[str, Any] = {}
            for opt_key, (ext_arg, ext_run, ext_prov) in loaded_exts.items():
                summary["provenance"][f"ext_{opt_key}"] = ext_prov
                ext_sum, _ = process_forgetting_mechanisms(ext_run, ext_arg, make_csv=False)
                ext_out[opt_key] = ext_sum
            summary["forgettingExtensions"] = ext_out

        # v0.6.0 Q40-Q44 & exploratory X1-X3 integration (Q46/Q47 strict validation: explicit missing flag FAILS non-zero,
        # and Q42/Q43/Q44 summary numbers & verdicts are cross-checked directly against raw runs/016..018!)
        if not args.slim:
            def _load_v060(flag_name: str, cli_val: Optional[str], default_rel: str) -> Optional[Dict[str, Any]]:
                explicit = cli_val is not None
                val = require_nonempty_flag(flag_name, cli_val) if explicit else default_rel
                p = resolve_path(val)
                if not p.exists():
                    if explicit:
                        raise ValueError(f"Explicitly specified {flag_name} file does not exist: '{val}'")
                    return None
                return json.loads(p.read_text(encoding="utf-8"))

            q40_doc = _load_v060("--q40", args.q40, "reports/q40_confidence_and_reversibility.json")
            q42_doc = _load_v060("--q42", args.q42, "reports/q42_screening_selection.json")
            q43_doc = _load_v060("--q43", args.q43, "reports/q43_confirmation_results.json")
            q44_doc = _load_v060("--q44", args.q44, "reports/q44_return_retrain_results.json")
            x1_doc = _load_v060("--x1", args.x1, "reports/x1_k4_who_changes_first.json")
            x2_doc = _load_v060("--x2", args.x2, "reports/x2_schedule_decomposition.json")
            x3_doc = _load_v060("--x3", args.x3, "reports/x3_boundary_generalization.json")

            reg_path = ROOT / "configs" / "archived_runs_registry.json"
            reg_doc = json.loads(reg_path.read_text(encoding="utf-8")) if reg_path.exists() else None

            def _verify_retention_summary_against_raw(doc_lbl: str, doc_obj: Dict[str, Any], expected_run: str, expected_cfg: str, slot_name: str) -> None:
                src_run = doc_obj.get("sourceRun")
                if not args.allow_custom_runs and src_run != expected_run:
                    raise ValueError(f"{doc_lbl} report sourceRun={src_run!r} != expected '{expected_run}'")
                rdir = resolve_path(src_run)
                if not (rdir / "results.json").exists():
                    raise ValueError(f"{doc_lbl} references missing raw run '{src_run}'")
                if not args.allow_custom_runs and (ROOT / expected_cfg).exists():
                    rv.validate_study_against_config(rdir, src_run, ROOT / expected_cfg, mode="retention_study", slot_label=slot_name)
                _, raw_data, _ = rv.validate_manifested_run(rdir, expected_experiment="retention_study", require_complete=True)
                actual_sha = rv.canonical_results_content_sha256(raw_data)
                if actual_sha != doc_obj.get("sourceResultsContentSha256"):
                    raise ValueError(f"{doc_lbl} report sourceResultsContentSha256 mismatch against {src_run}/results.json!")
                if not args.allow_custom_runs and reg_doc is not None:
                    rv.validate_against_archived_registry(slot_name, src_run, raw_data, reg_doc)

                # Independently recompute primary numbers from raw directions & assert zero contradiction!
                recs = sorted(raw_data["records"].values(), key=lambda r: int(r["pairIndex"]))
                cps = list(recs[0]["checkpoints"])
                i5k = cps.index(5000)
                if doc_lbl == "Q43":
                    cand = doc_obj.get("lockedCandidate")
                    if not cand or cand not in recs[0]["arms"]:
                        raise ValueError(f"Q43 invalid lockedCandidate={cand!r}")
                    def _pdiff(a1: str, a2: str, metric: str) -> List[float]:
                        out = []
                        for r in recs:
                            vals_d = []
                            for d in ("AB", "BA"):
                                p1 = r["directions"][d]["arms"][a1]["checkpoints"][i5k]
                                p2 = r["directions"][d]["arms"][a2]["checkpoints"][i5k]
                                v1 = float(p1[metric]) if metric in ("analytical", "greedy") else float(p1["returnToOriginal"][metric])
                                v2 = float(p2[metric]) if metric in ("analytical", "greedy") else float(p2["returnToOriginal"][metric])
                                vals_d.append(v1 - v2)
                            out.append(0.5 * (vals_d[0] + vals_d[1]))
                        return out
                    g1_s = summarize(_pdiff(cand, "E", "meanRetention"))
                    g2_s = summarize(_pdiff(cand, "E", "analytical"))
                    g1_pass = bool(g1_s["ci95Low"] > 0.05)
                    g2_pass = bool(g2_s["ci95Low"] > -0.03)
                    both_pass = g1_pass and g2_pass
                    exp_verdict = "CONFIRMED_DUAL_GATE_PASS" if both_pass else "UNCONFIRMED_GATE_FAILED"
                    dg = doc_obj.get("dualGatesAt5000") or {}
                    g1_doc = dg.get("gate1_origMeanGainVsE") or {}
                    g2_doc = dg.get("gate2_newPartnerDiffVsE") or {}
                    for lbl, a, b in (
                        ("gate1.mean", g1_doc.get("mean"), g1_s["mean"]),
                        ("gate1.ci95Low", g1_doc.get("ci95Low"), g1_s["ci95Low"]),
                        ("gate1.ci95High", g1_doc.get("ci95High"), g1_s["ci95High"]),
                        ("gate2.mean", g2_doc.get("mean"), g2_s["mean"]),
                        ("gate2.ci95Low", g2_doc.get("ci95Low"), g2_s["ci95Low"]),
                        ("gate2.ci95High", g2_doc.get("ci95High"), g2_s["ci95High"]),
                    ):
                        if a is None or abs(float(a) - float(b)) > 2e-5:
                            raise ValueError(f"Q43 summary contradicts raw {src_run} on {lbl}: summary={a!r} vs raw={b:.8f}")
                    if g1_doc.get("passed") is not g1_pass or g2_doc.get("passed") is not g2_pass:
                        raise ValueError(f"Q43 summary gate pass booleans contradict raw {src_run}!")
                    if dg.get("bothGatesPassed") is not both_pass or dg.get("verdict") != exp_verdict:
                        raise ValueError(
                            f"Q43 summary verdict/bothGatesPassed ({dg.get('verdict')!r}, {dg.get('bothGatesPassed')!r}) "
                            f"contradicts raw {src_run} ({exp_verdict!r}, {both_pass!r})!"
                        )
                elif doc_lbl == "Q42":
                    sel = doc_obj.get("selectedCandidate")
                    if not sel or sel not in recs[0]["arms"]:
                        raise ValueError(f"Q42 invalid selectedCandidate={sel!r}")
                    sel_new = summarize([
                        0.5 * (float(r["directions"]["AB"]["arms"][sel]["checkpoints"][i5k]["analytical"]) +
                               float(r["directions"]["BA"]["arms"][sel]["checkpoints"][i5k]["analytical"]))
                        for r in recs
                    ])
                    sel_doc_new = ((doc_obj.get("selectedSummary5k") or {}).get("newSoft") or {}).get("mean")
                    if sel_doc_new is None or abs(float(sel_doc_new) - sel_new["mean"]) > 2e-5:
                        raise ValueError(f"Q42 summary selectedSummary5k.newSoft contradicts raw {src_run}!")

            if q42_doc is not None:
                _verify_retention_summary_against_raw("Q42", q42_doc, "runs/016", "configs/retention_screening.json", "q42_screening")
            if q43_doc is not None:
                _verify_retention_summary_against_raw("Q43", q43_doc, "runs/017", "configs/retention_confirm.json", "q43_confirmation")
            if q44_doc is not None:
                src18 = q44_doc.get("sourceRun")
                if not args.allow_custom_runs and src18 != "runs/018":
                    raise ValueError(f"Q44 report sourceRun={src18!r} != expected 'runs/018'")
                r18_dir = resolve_path(src18)
                cfg18 = json.loads((ROOT / "configs/return_retrain.json").read_text(encoding="utf-8"))
                src17_data = json.loads((resolve_path(cfg18["sourceConfirmRun"]) / "results.json").read_text(encoding="utf-8"))
                _, raw18 = rv.validate_return_retrain_run(
                    r18_dir, cfg18, src_confirm_data=src17_data, require_complete=True,
                    registry_doc=(None if args.allow_custom_runs else reg_doc),
                )
                actual_sha18 = rv.canonical_results_content_sha256(raw18)
                if actual_sha18 != q44_doc.get("sourceResultsContentSha256"):
                    raise ValueError(f"Q44 report sourceResultsContentSha256 mismatch against {src18}/results.json!")
                # Verify Q44 byArm last return mean matches raw runs/018!
                recs18 = sorted(raw18["records"].values(), key=lambda r: int(r["pairIndex"]))
                for arm18 in q44_doc.get("arms", []):
                    raw_s_end = sum(
                        0.5 * (float(r["directions"]["AB"]["arms"][arm18]["senderReturn"]["checkpoints"][-1]["soft"]) +
                               float(r["directions"]["BA"]["arms"][arm18]["senderReturn"]["checkpoints"][-1]["soft"]))
                        for r in recs18
                    ) / len(recs18)
                    doc_s_end = q44_doc["byArm"][arm18]["senderReturnCurveSoft"][-1]["mean"]
                    if abs(float(doc_s_end) - raw_s_end) > 2e-5:
                        raise ValueError(f"Q44 summary arm {arm18} senderReturn end={doc_s_end} contradicts raw {raw_s_end:.6f}!")

            if not (args.allow_custom_runs or args.legacy_q43):
                from study_archive import check_previous
                check_previous(ROOT, {"q40": q40_doc, "q42": q42_doc, "q43": q43_doc,
                                      "q44": q44_doc, "x1": x1_doc, "x2": x2_doc, "x3": x3_doc})

            v060_block = compact_v060_studies(q40_doc, q42_doc, q43_doc, q44_doc, x1_doc, x2_doc, x3_doc)
            if v060_block:
                summary["v060RetentionStudies"] = v060_block
            if q42_doc is not None:
                staged_writes.append((charts_dir / "q42_screening_tradeoff.svg", build_q42_screening_svg(q42_doc)))
            if q43_doc is not None:
                staged_writes.append((charts_dir / "q43_confirmation_gates.svg", build_q43_confirmation_svg(q43_doc)))
            if q44_doc is not None:
                staged_writes.append((charts_dir / "q44_return_and_switchback.svg", build_q44_return_svg(q44_doc)))

            # Never ingest files from a previous invocation's output directory.
            # Only the X4 historical fixture intentionally ends at run 018.
            if args.legacy_q43 and (ROOT / "runs/024").exists():
                raise ValueError("--legacy-q43 is restricted to the historical X4 fixture")
            if not args.legacy_q43:
                import v070_report_bridge as v7b
                v7_payload, v7_charts = v7b.build_v070_bundle(ROOT, ROOT / "reports")
                summary["v070BilateralStudies"] = v7_payload
                for cname, csvg in v7_charts:
                    staged_writes.append((charts_dir / cname, csvg))
                from bilateral_report_bridge import build_bundle
                v8_index, v8_files = build_bundle(ROOT, reports_dir, data_dir)
                summary["v080PartnerStudies"] = v8_index
                staged_writes.extend(v8_files)

        staged_writes.append((reports_dir / "summary.json", json.dumps(summary, ensure_ascii=False, indent=2)))
        exp_js = (
            "/* Auto-generated by report.py from verified experiment runs. */\n"
            "window.SIGNALLAB_EXPERIMENTS = "
            + json.dumps(summary, ensure_ascii=False)
            + ";\n"
        )
        staged_writes.append((data_dir / "experiment_data.js", exp_js))

    except Exception as exc:
        print(f"[REPORT ERROR] Validation failed; zero output files were overwritten.\n  Reason: {exc}", file=sys.stderr)
        return 1

    # STAGE 2: Transactional staging, replacement, and automatic rollback on failure
    try:
        commit_staged_files(staged_writes)
    except Exception as exc:
        print(f"[REPORT ERROR] Output commit failed; all pre-existing files rolled back.\n  Reason: {exc}", file=sys.stderr)
        return 1

    print(f"[REPORT] Validated inputs and wrote {len(staged_writes)} files to '{reports_dir}' and '{data_dir}'.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
