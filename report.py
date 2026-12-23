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
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from scipy import stats

ROOT = Path(__file__).resolve().parent


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        f.write(text)
    os.replace(tmp, path)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(values: Sequence[float]) -> Dict[str, Any]:
    arr = [float(v) for v in values]
    n = len(arr)
    if n == 0:
        return {"n": 0, "mean": None, "sd": None, "ci95Low": None, "ci95High": None, "median": None, "iqr": None, "min": None, "max": None, "values": []}
    mean = sum(arr) / n
    if n > 1:
        var = sum((x - mean) ** 2 for x in arr) / (n - 1)
        sd = math.sqrt(var)
        t_crit = float(stats.t.ppf(0.975, df=n - 1))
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
    res_path = run_dir / "results.json"
    if not res_path.exists():
        raise ValueError(f"Missing results.json in required run directory: {run_arg}")
    data = json.loads(res_path.read_text(encoding="utf-8"))
    records = data.get("records")
    if not isinstance(records, dict) or len(records) == 0:
        raise ValueError(f"Run directory '{run_arg}' has empty or invalid records.")

    rec_list = list(records.values())
    # Validate experiment type homogeneity
    bad_types = sorted({str(r.get("experiment")) for r in rec_list if r.get("experiment") != expected_experiment})
    if bad_types:
        raise ValueError(f"Run '{run_arg}' contains mismatched experiment types {bad_types}; expected '{expected_experiment}'.")

    # Validate algoVersion homogeneity (legacy runs without field default to codeVersion)
    top_algo = data.get("algoVersion") or data.get("codeVersion") or "legacy"
    algos = sorted({str(r.get("algoVersion") or top_algo) for r in rec_list})
    if len(algos) > 1:
        raise ValueError(f"Run '{run_arg}' mixes multiple algoVersions: {algos}")

    if not allow_multiple_methods:
        methods = sorted({str(r.get("method", "default")) for r in rec_list})
        if len(methods) > 1:
            raise ValueError(f"Formal run '{run_arg}' mixes multiple methods: {methods}")

    # Validate uniqueness per experiment type
    seen_ids = set()
    for r in rec_list:
        if expected_experiment == "pair_swap":
            uid = (r["K"], r["pairIndex"])
        elif expected_experiment == "ablation":
            uid = (r["K"], r["method"], r["pairIndex"])
        elif expected_experiment == "population":
            uid = (r["K"], r["mode"], r["groupIndex"])
        elif expected_experiment == "noise":
            uid = (r["K"], r["pairIndex"])
        elif expected_experiment == "forgetting":
            uid = (r["K"], r["pairIndex"])
        else:
            uid = None
        if uid is not None:
            if uid in seen_ids:
                raise ValueError(f"Run '{run_arg}' contains duplicate record identity {uid}.")
            seen_ids.add(uid)

    # Validate completeness against run_manifest.json or config_used.json when present
    manifest_path = run_dir / "run_manifest.json"
    cfg_path = run_dir / "config_used.json"
    expected_count = None
    if manifest_path.exists():
        man = json.loads(manifest_path.read_text(encoding="utf-8"))
        expected_count = man.get("expectedRecordCount")
    elif cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        if expected_experiment in ("pair_swap", "noise") and "KList" in cfg and "numSeedPairs" in cfg:
            expected_count = len(cfg["KList"]) * int(cfg["numSeedPairs"])
        elif expected_experiment == "ablation" and "variants" in cfg and "KList" in cfg and "numSeedPairs" in cfg:
            expected_count = len(cfg["variants"]) * len(cfg["KList"]) * int(cfg["numSeedPairs"])
        elif expected_experiment == "population" and "KList" in cfg and "numGroups" in cfg:
            expected_count = len(cfg["KList"]) * len(cfg.get("modes", ["fixed", "rotating"])) * int(cfg["numGroups"])
        elif expected_experiment == "forgetting" and "numSeedPairs" in cfg:
            expected_count = int(cfg["numSeedPairs"])

    if expected_count is not None and len(rec_list) != expected_count:
        raise ValueError(
            f"Run '{run_arg}' is incomplete or has extra records: found {len(rec_list)}, expected {expected_count}."
        )

    provenance = {
        "runDir": run_arg,
        "recordCount": len(rec_list),
        "algoVersion": algos[0],
        "planHash": data.get("planHash"),
        "resultsSha256": sha256_file(res_path),
    }
    return data, provenance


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
    records = sorted(run_data["records"].values(), key=lambda x: x["pairIndex"])
    cps = records[0]["checkpoints"]
    i5k = cps.index(5000)
    i15k = cps.index(15000)

    csv_rows = []
    for r in records:
        ab_std = r["directions"]["AB"]["standard"]
        ab_dec = r["directions"]["AB"]["decay"]
        ba_std = r["directions"]["BA"]["standard"]
        ba_dec = r["directions"]["BA"]["decay"]
        p_std = r["pairMean"]["standard"]
        p_dec = r["pairMean"]["decay"]
        sc = r["scratch"]
        csv_rows.append(
            {
                "pairIndex": r["pairIndex"],
                "seedA": r["seedA"],
                "seedB": r["seedB"],
                "preOwnMean": round(r["pretrainCross"]["ownMean"], 6),
                "preCrossMean": round(r["pretrainCross"]["crossMean"], 6),
                "AB_std_5000": round(ab_std[i5k]["analytical"], 6),
                "AB_dec_5000": round(ab_dec[i5k]["analytical"], 6),
                "BA_std_5000": round(ba_std[i5k]["analytical"], 6),
                "BA_dec_5000": round(ba_dec[i5k]["analytical"], 6),
                "pairMean_std_5000": round(p_std[i5k]["analytical"], 6),
                "pairMean_dec_5000": round(p_dec[i5k]["analytical"], 6),
                "diff_5000": round(r["diff5000"], 6),
                "scratch_5000": round(sc[i5k]["analytical"], 6),
                "pairMean_std_15000": round(p_std[i15k]["analytical"], 6),
                "pairMean_dec_15000": round(p_dec[i15k]["analytical"], 6),
                "diff_15000": round(r["diff15000"], 6),
                "scratch_15000": round(sc[i15k]["analytical"], 6),
            }
        )
    csv_text = render_csv_text(list(csv_rows[0].keys()), csv_rows)

    by_cp = {
        "standard": [summarize([r["pairMean"]["standard"][i]["analytical"] for r in records]) for i in range(len(cps))],
        "decay": [summarize([r["pairMean"]["decay"][i]["analytical"] for r in records]) for i in range(len(cps))],
        "scratch": [summarize([r["scratch"][i]["analytical"] for r in records]) for i in range(len(cps))],
        "diff": [summarize([r["pairMean"]["decay"][i]["analytical"] - r["pairMean"]["standard"][i]["analytical"] for r in records]) for i in range(len(cps))],
    }
    diff5k = summarize([r["diff5000"] for r in records])
    diff15k = summarize([r["diff15000"] for r in records])
    return (
        {
            "unit": "independent seed pair (AB and BA averaged within pair)",
            "K": records[0]["K"],
            "nPairs": len(records),
            "algoVersion": records[0].get("algoVersion"),
            "decayFactor": records[0]["decayFactor"],
            "decayUntilEpisodes": records[0]["decayUntilEpisodes"],
            "checkpoints": cps,
            "primaryDiff5000": diff5k,
            "secondaryDiff15000": diff15k,
            "byCheckpoint": by_cp,
            "positiveCount5000": sum(1 for r in records if r["diff5000"] > 0),
            "negativeOrZeroCount5000": sum(1 for r in records if r["diff5000"] <= 0),
            "positiveCount15000": sum(1 for r in records if r["diff15000"] > 0),
            "negativeOrZeroCount15000": sum(1 for r in records if r["diff15000"] <= 0),
        },
        csv_text,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate validated SignalLab reports, CSVs, SVG charts, and static browser data")
    parser.add_argument("--ablation-lr", type=str, default="runs/002")
    parser.add_argument("--ablation-ac", type=str, default="runs/003")
    parser.add_argument("--ablation-ac-extra", type=str, default="runs/003b")
    parser.add_argument("--main", type=str, default="runs/004")
    parser.add_argument("--pop", type=str, default="runs/005_full")
    parser.add_argument("--noise", type=str, default="runs/006")
    parser.add_argument("--forgetting", type=str, default=None)
    parser.add_argument("--out-dir", type=str, default="reports")
    parser.add_argument("--data-dir", type=str, default="data")
    args = parser.parse_args()

    reports_dir = resolve_path(args.out_dir)
    charts_dir = reports_dir / "charts"
    data_dir = resolve_path(args.data_dir)

    # STAGE 1: Strict validation & in-memory generation (ZERO disk writes until 100% validated!)
    try:
        lr_run, lr_prov = load_and_validate_run(args.ablation_lr, "ablation", allow_multiple_methods=True)
        ac_run, ac_prov = load_and_validate_run(args.ablation_ac, "ablation", allow_multiple_methods=True)
        ac_extra, ac_extra_prov = load_and_validate_run(args.ablation_ac_extra, "ablation", allow_multiple_methods=True)
        main_run, main_prov = load_and_validate_run(args.main, "pair_swap", allow_multiple_methods=False)
        pop_run, pop_prov = load_and_validate_run(args.pop, "population", allow_multiple_methods=False)
        noise_run, noise_prov = load_and_validate_run(args.noise, "noise", allow_multiple_methods=False)

        fg_run = None
        fg_prov = None
        if args.forgetting:
            fg_run, fg_prov = load_and_validate_run(args.forgetting, "forgetting", allow_multiple_methods=False)

        # Merge ablation_ac + ablation_ac_extra and verify uniqueness across merged set
        merged_ac_records = {}
        merged_ac_records.update(ac_run["records"])
        merged_ac_records.update(ac_extra["records"])
        seen_ac = set()
        for r in merged_ac_records.values():
            uid = (r["K"], r["method"], r["pairIndex"])
            if uid in seen_ac:
                raise ValueError(f"Duplicate merged ablation record: {uid}")
            seen_ac.add(uid)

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

    # STAGE 2: Atomic commit of all validated outputs
    for path, content in staged_writes:
        atomic_write_text(path, content)

    print(f"[REPORT] Validated inputs and wrote {len(staged_writes)} files to '{reports_dir}' and '{data_dir}'.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
