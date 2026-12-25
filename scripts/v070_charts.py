"""
SignalLab v0.7.0 Warm-Editorial SVG Chart Generators (Q50-Q53 + Y1).

Strict visual rules:
- Pure stdlib string generation (offline-safe, deterministic, crisp typography).
- Warm editorial palette (#FDFBF7 canvas, #18212B ink, #D65A31 vermilion, #1B7A78 teal, #C58B2B ochre, #2A7F62 sage, #6C5B7B plum).
- ZERO parentheses `()` or `vs` inside chart titles and legend labels; generous padding & zero text clipping/overlap.
"""

from __future__ import annotations

from html import escape
from typing import Any, Dict, List


def _svg_open(w: int, h: int, title: str) -> List[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-label="{escape(title)}">',
        "<style>",
        "text{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;fill:#18212B}",
        ".title{font-size:15px;font-weight:700}",
        ".sub{font-size:11px;fill:#556270}",
        ".lbl{font-size:11px;font-weight:600}",
        ".tick{font-size:10.5px;fill:#556270}",
        ".small{font-size:10px;fill:#556270}",
        "</style>",
        f'<rect width="{w}" height="{h}" rx="12" fill="#FDFBF7" stroke="#E2DCD0"/>',
        f'<text x="24" y="28" class="title">{escape(title)}</text>',
    ]


def build_q50_block1_svg(q50: Dict[str, Any]) -> str:
    w, h = 920, 400
    out = _svg_open(w, h, "Block I Confirmatory Tradeoff and Dual Gates at 5000 Episodes")
    g1 = q50["dualGatesAt5000"]["gate1_N_P50_minus_UL_S"]
    g2 = q50["dualGatesAt5000"]["gate2_W_P50_minus_UL_S"]
    rk = q50["lowScoreRiskCheckAt5000"]
    sub = (
        f"Fresh n=20 pairs 37001/38001 | P50 minus UL_S: N {g1['mean']*100:+.2f} pp, "
        f"W {g2['mean']*100:+.2f} pp | {q50['verdict']} | {q50['riskCheckBadge']}"
    )
    out.append(f'<text x="24" y="46" class="sub">{escape(sub)}</text>')

    # Left panel: Full 0..100% scale on BOTH axes so A (W=97.6%) is plotted accurately without clipping!
    lx, ly, lw, lh = 64, 72, 390, 266
    out.append(f'<rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" fill="#FFFFFF" stroke="#E6E0D5" rx="6"/>')
    for gx in (0, 25, 50, 75, 100):
        px = lx + lw * (gx / 100.0)
        out.append(f'<line x1="{px:.1f}" y1="{ly}" x2="{px:.1f}" y2="{ly+lh}" stroke="#F0ECE3"/>')
        out.append(f'<text x="{px:.1f}" y="{ly+lh+16}" text-anchor="middle" class="tick">{gx}%</text>')
    for gy in (0, 12.5, 25, 50, 75, 100):
        py = ly + lh * (1.0 - gy / 100.0)
        col = "#D65A31" if abs(gy - 12.5) < 0.1 else "#F0ECE3"
        dash = ' stroke-dasharray="4 3"' if abs(gy - 12.5) < 0.1 else ""
        out.append(f'<line x1="{lx}" y1="{py:.1f}" x2="{lx+lw}" y2="{py:.1f}" stroke="{col}"{dash}/>')
        out.append(f'<text x="{lx-8}" y="{py+3:.1f}" text-anchor="end" class="tick">{gy:g}%</text>')

    out.append(f'<text x="{lx+lw/2:.1f}" y="{ly+lh+36}" text-anchor="middle" class="lbl">New-Partner Soft Accuracy N</text>')
    out.append(f'<text x="20" y="{ly+lh/2:.1f}" text-anchor="middle" transform="rotate(-90 20 {ly+lh/2:.1f})" class="lbl">Worst-Side Retention W</text>')

    colors = {"A": "#6E7B88", "E": "#C0392B", "UL_S": "#1B7A78", "SH_S": "#4B8BBE", "P35": "#C58B2B", "P50": "#2A7F62", "P70": "#6C5B7B"}
    # Carefully spaced (dx, dy, anchor) so zero labels touch or clip
    label_pos = {
        "A": (10, 4, "start"),
        "P50": (-10, -14, "end"),
        "P70": (-34, -2, "end"),
        "P35": (-10, 15, "end"),
        "UL_S": (-10, -12, "end"),
        "SH_S": (2, 18, "end"),
        "E": (-28, 12, "end"),
    }
    for arm, st_a in q50["byArmAt5000"].items():
        nx = st_a["N"]["mean"] * 100.0
        wy = st_a["W"]["mean"] * 100.0
        px = lx + lw * (nx / 100.0)
        py = ly + lh * (1.0 - wy / 100.0)
        c = colors.get(arm, "#18212B")
        r = 6.2 if arm in ("P50", "UL_S") else 4.6
        hx = lw * st_a["N"]["halfCi95"]
        hy = lh * st_a["W"]["halfCi95"]
        out.append(f'<line x1="{max(lx,px-hx):.1f}" y1="{py:.1f}" x2="{min(lx+lw,px+hx):.1f}" y2="{py:.1f}" stroke="{c}" stroke-width="1.4" opacity="0.65"/>')
        out.append(f'<line x1="{px:.1f}" y1="{max(ly,py-hy):.1f}" x2="{px:.1f}" y2="{min(ly+lh,py+hy):.1f}" stroke="{c}" stroke-width="1.4" opacity="0.65"/>')
        out.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{r}" fill="{c}" stroke="#FDFBF7" stroke-width="1.5"/>')
        dx, dy, anc = label_pos.get(arm, (8, -6, "start"))
        out.append(f'<text x="{px+dx:.1f}" y="{py+dy:.1f}" text-anchor="{anc}" class="lbl" fill="{c}">{escape(arm)}</text>')

    # Right panel: Dual Gates forest bars
    rx, ry, rw, rh = 492, 72, 404, 266
    out.append(f'<rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" fill="#FFFFFF" stroke="#E6E0D5" rx="6"/>')
    out.append(f'<text x="{rx+14}" y="{ry+22}" class="lbl">Paired Confirmatory Gates: P50 minus UL_S</text>')

    vmin, vmax = -10.0, 30.0
    def sx(pp: float) -> float:
        return rx + 26 + (rw - 72) * ((max(vmin, min(vmax, pp)) - vmin) / (vmax - vmin))

    for tick in (-10, -3, 0, 5, 15, 25, 30):
        tx = sx(tick)
        col = "#D65A31" if tick in (-3, 5) else ("#9AA3AD" if tick == 0 else "#F0ECE3")
        dash = ' stroke-dasharray="4 3"' if tick in (-3, 5) else ""
        out.append(f'<line x1="{tx:.1f}" y1="{ry+36}" x2="{tx:.1f}" y2="{ry+rh-72}" stroke="{col}"{dash}/>')
        out.append(f'<text x="{tx:.1f}" y="{ry+rh-56}" text-anchor="middle" class="tick">{tick:+d}</text>')
    out.append(f'<text x="{rx+(rw-20)/2:.1f}" y="{ry+rh-40}" text-anchor="middle" class="small">Paired Difference in Percentage Points</text>')

    gate_rows = [
        ("Gate 1 New N > -3 pp", g1, ry + 78, "#1B7A78", q50["dualGatesAt5000"]["gate1Passed"]),
        ("Gate 2 Worst W > +5 pp", g2, ry + 138, "#2A7F62", q50["dualGatesAt5000"]["gate2Passed"]),
    ]
    for label, st_g, cy, col, passed in gate_rows:
        m_pp = st_g["mean"] * 100.0
        lo_pp = st_g["ci95Low"] * 100.0
        hi_pp = st_g["ci95High"] * 100.0
        out.append(f'<text x="{rx+14}" y="{cy-14}" class="lbl">{escape(label)}  |  {m_pp:+.2f} pp [{lo_pp:+.2f}, {hi_pp:+.2f}]</text>')
        out.append(f'<line x1="{sx(lo_pp):.1f}" y1="{cy}" x2="{sx(hi_pp):.1f}" y2="{cy}" stroke="{col}" stroke-width="4" stroke-linecap="round"/>')
        out.append(f'<circle cx="{sx(m_pp):.1f}" cy="{cy}" r="5.5" fill="{col}" stroke="#FDFBF7" stroke-width="1.5"/>')
        tag = "PASS" if passed else "FAIL"
        out.append(f'<text x="{rx+rw-14}" y="{cy+4}" text-anchor="end" class="lbl" fill="{col if passed else "#C0392B"}">{tag}</text>')

    risk_line1 = (
        f"Low-Score Risk W<=12.5%: P50 pair-mean {rk['P50_pairMeanWLeChanceOf20']}/20, "
        f"P50 any-dir {rk['P50_anyDirWLeChanceOf20']}/20"
    )
    risk_line2 = (
        f"UL_S any-dir {rk['UL_S_anyDirWLeChanceOf20']}/20 | "
        f"LOPO both-gates pass: {q50['lopoSensitivity']['subsetsPassingBothGatesOf20']}/20 subsets"
    )
    out.append(f'<text x="{rx+14}" y="{ry+rh-22}" class="small">{escape(risk_line1)}</text>')
    out.append(f'<text x="{rx+14}" y="{ry+rh-8}" class="small">{escape(risk_line2)}</text>')
    out.append("</svg>")
    return "\n".join(out)


def build_q51_screen_confirm_svg(q51_b2: Dict[str, Any], q51_b3: Dict[str, Any]) -> str:
    w, h = 920, 400
    out = _svg_open(w, h, "Block II Eleven-Arm Bilateral Exploration and Block III Confirmation")
    mode_lbl = q51_b3["block3Mode"]
    sub = (
        f"Block II 39001/40001 locked={q51_b2['lockedChallenger'] or 'NONE'} | "
        f"Block III 41001/42001 mode={mode_lbl} | Verdict={q51_b3['verdict']}"
    )
    out.append(f'<text x="24" y="46" class="sub">{escape(sub)}</text>')

    lx, ly, lw, lh = 104, 74, 384, 286
    out.append(f'<rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" fill="#FFFFFF" stroke="#E6E0D5" rx="6"/>')
    out.append(f'<text x="{lx+8}" y="{ly-6}" class="lbl">Block II Screening Worst-Side W and New N at 5000 Ep</text>')
    rows = q51_b2["fullRankingAt5000"]
    step = (lh - 12) / max(1, len(rows))
    bar_max = lw - 124
    for i, row in enumerate(rows):
        cy = ly + 6 + (i + 0.5) * step
        arm = row["arm"]
        w_pct = row["W_mean"] * 100.0
        n_pct = row["N_mean"] * 100.0
        col = "#2A7F62" if row["qualified"] else ("#1B7A78" if arm == "P50" else ("#C58B2B" if arm == "UL_S" else "#6C7A89"))
        out.append(f'<text x="{lx-8}" y="{cy+4:.1f}" text-anchor="end" class="lbl" fill="{col}">{escape(arm)}</text>')
        bw = bar_max * (w_pct / 50.0)
        bw = min(bar_max, bw)
        out.append(f'<rect x="{lx+4}" y="{cy-6:.1f}" width="{bw:.1f}" height="12" rx="3" fill="{col}" opacity="0.85"/>')
        out.append(f'<text x="{lx+lw-8}" y="{cy+3.5:.1f}" text-anchor="end" class="small">W {w_pct:.1f}% | N {n_pct:.1f}%</text>')

    rx, ry, rw, rh = 524, 74, 372, 286
    out.append(f'<rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" fill="#FFFFFF" stroke="#E6E0D5" rx="6"/>')
    out.append(f'<text x="{rx+8}" y="{ry-6}" class="lbl">Block III Independent Confirmation at 5000 Ep</text>')
    arms3 = list(q51_b3["byArmAt5000"].keys())
    bw_grp = rw / max(1, len(arms3))
    base_y = ry + rh - 32
    max_bar_h = rh - 68
    for i, a in enumerate(arms3):
        st_a = q51_b3["byArmAt5000"][a]
        cx = rx + (i + 0.5) * bw_grp
        n_h = max_bar_h * st_a["N"]["mean"]
        w_h = max_bar_h * st_a["W"]["mean"]
        out.append(f'<rect x="{cx-25:.1f}" y="{base_y-n_h:.1f}" width="22" height="{n_h:.1f}" rx="3" fill="#1B7A78"/>')
        out.append(f'<rect x="{cx+3:.1f}" y="{base_y-w_h:.1f}" width="22" height="{w_h:.1f}" rx="3" fill="#2A7F62"/>')
        out.append(f'<text x="{cx-14:.1f}" y="{base_y-n_h-4:.1f}" text-anchor="middle" class="small">{st_a["N"]["mean"]*100:.1f}%</text>')
        out.append(f'<text x="{cx+14:.1f}" y="{base_y-w_h-4:.1f}" text-anchor="middle" class="small">{st_a["W"]["mean"]*100:.1f}%</text>')
        out.append(f'<text x="{cx:.1f}" y="{base_y+18}" text-anchor="middle" class="lbl">{escape(a)}</text>')
    out.append(f'<rect x="{rx+14}" y="{ry+10}" width="10" height="10" rx="2" fill="#1B7A78"/><text x="{rx+28}" y="{ry+19}" class="small">New N</text>')
    out.append(f'<rect x="{rx+84}" y="{ry+10}" width="10" height="10" rx="2" fill="#2A7F62"/><text x="{rx+98}" y="{ry+19}" class="small">Worst-Side W</text>')
    out.append("</svg>")
    return "\n".join(out)


def build_q52_return_3cycle_svg(q52: Dict[str, Any]) -> str:
    w, h = 920, 400
    out = _svg_open(w, h, "Block IV Paired Return Mechanism and Three-Cycle Repeated Switching")
    c_uls = q52["part1_returnProbe"]["UL_S"]["streamA"]["contrasts"]
    sub = (
        f"UL_S Stream A reshrink minus fresh: AUC500 {c_uls['reshrink_minus_fresh_auc500']['mean']*100:+.2f} pp, "
        f"2000 ep {c_uls['reshrink_minus_fresh_ep2000']['mean']*100:+.2f} pp | Faster relearning, not memory recovery"
    )
    out.append(f'<text x="24" y="46" class="sub">{escape(sub)}</text>')

    lx, ly, lw, lh = 64, 76, 386, 260
    out.append(f'<rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" fill="#FFFFFF" stroke="#E6E0D5" rx="6"/>')
    out.append(f'<text x="{lx+8}" y="{ly-6}" class="lbl">UL_S Returning Sender Curve 0 to 2000 Ep</text>')
    eps = [0, 50, 200, 500, 1000, 2000]
    ekeys = ["postIntervention0pOldSoft", "ep50", "ep200", "ep500", "ep1000", "ep2000"]
    for gy in (0, 25, 50, 75, 100):
        py = ly + lh * (1.0 - gy / 100.0)
        out.append(f'<line x1="{lx}" y1="{py:.1f}" x2="{lx+lw}" y2="{py:.1f}" stroke="#F0ECE3"/>')
        out.append(f'<text x="{lx-8}" y="{py+3:.1f}" text-anchor="end" class="tick">{gy}%</text>')
    for gx in (0, 500, 1000, 1500, 2000):
        px = lx + lw * (gx / 2000.0)
        out.append(f'<text x="{px:.1f}" y="{ly+lh+16}" text-anchor="middle" class="tick">{gx}</text>')
    out.append(f'<text x="{lx+lw/2:.1f}" y="{ly+lh+34}" text-anchor="middle" class="lbl">Return Episodes with Frozen Original Partner</text>')

    bm = q52["part1_returnProbe"]["UL_S"]["streamA"]["byMode"]
    m_styles = [
        ("backup", "#6C5B7B", ' stroke-dasharray="5 3"', "Backup Snapshot +64 floats"),
        ("reshrink", "#2A7F62", "", "Reshrink"),
        ("fresh", "#D65A31", ' stroke-dasharray="3 2"', "Fresh Random"),
        ("continue", "#8C96A0", "", "Continue Direct"),
    ]
    for m_idx, (m, col, dash, lbl) in enumerate(m_styles):
        pts = []
        for ep, ek in zip(eps, ekeys):
            px = lx + lw * (ep / 2000.0)
            py = ly + lh * (1.0 - bm[m][ek]["mean"])
            pts.append(f"{px:.1f},{py:.1f}")
        out.append(f'<polyline fill="none" stroke="{col}" stroke-width="2.4"{dash} points="{" ".join(pts)}"/>')
        lg_y = ly + 116 + m_idx * 16
        out.append(f'<line x1="{lx+194}" y1="{lg_y-3}" x2="{lx+216}" y2="{lg_y-3}" stroke="{col}" stroke-width="2.4"{dash}/>')
        out.append(f'<text x="{lx+222}" y="{lg_y}" class="small">{escape(lbl)}</text>')

    rx, ry, rw, rh = 492, 76, 404, 260
    out.append(f'<rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" fill="#FFFFFF" stroke="#E6E0D5" rx="6"/>')
    out.append(f'<text x="{rx+8}" y="{ry-6}" class="lbl">Three-Cycle Mean End N, End Old W, Switch-Back Instant</text>')
    p3 = q52.get("part3_threeCycleSwitch")
    if p3 and p3.get("byArm"):
        arms_p3 = list(p3["byArm"].keys())
        step = (rh - 42) / max(1, len(arms_p3))
        bx0 = rx + 102
        bw_max = rw - 196
        for i, a in enumerate(arms_p3):
            st_a = p3["byArm"][a]
            cy = ry + 38 + i * step
            n_m = st_a["meanCycleEndNewN"]["mean"] * 100.0
            w_m = st_a["meanCycleEndOldW"]["mean"] * 100.0
            sw_m = st_a["meanSwitchBackInstantBoth"]["mean"] * 100.0
            out.append(f'<text x="{rx+8}" y="{cy+3:.1f}" class="small" font-weight="600">{escape(a)}</text>')
            out.append(f'<rect x="{bx0}" y="{cy-9:.1f}" width="{bw_max*(n_m/100):.1f}" height="5.5" rx="2" fill="#1B7A78"/>')
            out.append(f'<rect x="{bx0}" y="{cy-2:.1f}" width="{bw_max*(w_m/100):.1f}" height="5.5" rx="2" fill="#2A7F62"/>')
            out.append(f'<rect x="{bx0}" y="{cy+5:.1f}" width="{bw_max*(sw_m/100):.1f}" height="5.5" rx="2" fill="#C58B2B"/>')
            out.append(f'<text x="{rx+rw-8}" y="{cy+3:.1f}" text-anchor="end" class="small">{n_m:.0f}/{w_m:.0f}/{sw_m:.0f}%</text>')
        out.append(f'<rect x="{rx+102}" y="{ry+10}" width="8" height="8" fill="#1B7A78"/><text x="{rx+114}" y="{ry+18}" class="small">End N</text>')
        out.append(f'<rect x="{rx+162}" y="{ry+10}" width="8" height="8" fill="#2A7F62"/><text x="{rx+174}" y="{ry+18}" class="small">Old W</text>')
        out.append(f'<rect x="{rx+222}" y="{ry+10}" width="8" height="8" fill="#C58B2B"/><text x="{rx+234}" y="{ry+18}" class="small">Switch Instant</text>')

    out.append("</svg>")
    return "\n".join(out)


def build_q53_boundaries_frontier_svg(q53: Dict[str, Any], y1: Dict[str, Any]) -> str:
    w, h = 920, 400
    out = _svg_open(w, h, "Capacity and Noise Boundaries Alongside Informed Eight-Factorial Frontier")
    sub = "Left: Relative-to-Ceiling N and W on Block V K=4 and Block VI p=0.2 | Right: Block I Greedy W against Offline DP Bound"
    out.append(f'<text x="24" y="46" class="sub">{escape(sub)}</text>')

    lx, ly, lw, lh = 56, 78, 412, 266
    out.append(f'<rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" fill="#FFFFFF" stroke="#E6E0D5" rx="6"/>')
    out.append(f'<text x="{lx+8}" y="{ly-6}" class="lbl">Relative to Theoretical Ceiling Percent</text>')
    b5 = q53["block5_k4_p0"]["byArmAt5000"]
    b6 = q53["block6_k8_p02"]["byArmAt5000"]
    groups = [("K=4 E", b5["E"]), ("K=4 UL_S", b5["UL_S"]), ("K=4 P50", b5["P50"]), ("p=.2 E", b6["E"]), ("p=.2 UL_S", b6["UL_S"]), ("p=.2 P50", b6["P50"])]
    gw = lw / len(groups)
    base_y = ly + lh - 30
    max_bh = lh - 68
    for i, (lbl, st_a) in enumerate(groups):
        cx = lx + (i + 0.5) * gw
        nh = max_bh * min(1.0, st_a["N_relToCeiling"])
        wh = max_bh * min(1.0, st_a["W_relToCeiling"])
        out.append(f'<rect x="{cx-19:.1f}" y="{base_y-nh:.1f}" width="17" height="{nh:.1f}" rx="2" fill="#1B7A78"/>')
        out.append(f'<rect x="{cx+2:.1f}" y="{base_y-wh:.1f}" width="17" height="{wh:.1f}" rx="2" fill="#2A7F62"/>')
        out.append(f'<text x="{cx:.1f}" y="{base_y+16}" text-anchor="middle" class="small">{escape(lbl)}</text>')
        out.append(f'<text x="{cx-10.5:.1f}" y="{base_y-nh-4:.1f}" text-anchor="middle" class="small">{st_a["N_relToCeiling"]*100:.0f}</text>')
        out.append(f'<text x="{cx+10.5:.1f}" y="{base_y-wh-4:.1f}" text-anchor="middle" class="small">{st_a["W_relToCeiling"]*100:.0f}</text>')
    out.append(f'<rect x="{lx+12}" y="{ly+10}" width="10" height="10" rx="2" fill="#1B7A78"/><text x="{lx+26}" y="{ly+19}" class="small">New N % ceiling</text>')
    out.append(f'<rect x="{lx+128}" y="{ly+10}" width="10" height="10" rx="2" fill="#2A7F62"/><text x="{lx+142}" y="{ly+19}" class="small">Worst W % ceiling</text>')

    rx, ry, rw, rh = 502, 78, 394, 266
    out.append(f'<rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" fill="#FFFFFF" stroke="#E6E0D5" rx="6"/>')
    out.append(f'<text x="{rx+8}" y="{ry-6}" class="lbl">Block I Greedy Retention Against Offline 8! DP Frontier</text>')
    fr = y1["informedOfflineBijectionFrontierK8"]
    y1_items = [("DP Bound", fr["maxW"]["mean"] * 100, fr["maxM"]["mean"] * 100, "#6C5B7B")]
    for a, col in (("UL_S", "#C58B2B"), ("SH_S", "#4B8BBE"), ("P50", "#2A7F62"), ("P70", "#1B7A78")):
        if a in y1["byArmAt5000"]:
            av = y1["byArmAt5000"][a]["actualVsFrontier"]
            y1_items.append((a, av["W_greedy"]["mean"] * 100, av["M_greedy"]["mean"] * 100, col))
    step = (rh - 46) / len(y1_items)
    bx = rx + 82
    bwm = rw - 208
    for i, (lbl, wg, mg, col) in enumerate(y1_items):
        cy = ry + 42 + i * step
        out.append(f'<text x="{rx+10}" y="{cy+4:.1f}" class="lbl" fill="{col}">{escape(lbl)}</text>')
        out.append(f'<rect x="{bx}" y="{cy-8:.1f}" width="{bwm*(wg/70.0):.1f}" height="8" rx="2" fill="{col}"/>')
        out.append(f'<rect x="{bx}" y="{cy+2:.1f}" width="{bwm*(mg/70.0):.1f}" height="8" rx="2" fill="{col}" opacity="0.45"/>')
        out.append(f'<text x="{rx+rw-8}" y="{cy+4:.1f}" text-anchor="end" class="small">W {wg:.1f} / M {mg:.1f}%</text>')
    out.append(f'<rect x="{rx+82}" y="{ry+10}" width="10" height="8" rx="2" fill="#2A7F62"/><text x="{rx+96}" y="{ry+18}" class="small">Solid = W greedy</text>')
    out.append(f'<rect x="{rx+206}" y="{ry+10}" width="10" height="8" rx="2" fill="#2A7F62" opacity="0.45"/><text x="{rx+220}" y="{ry+18}" class="small">Light = M greedy</text>')
    out.append("</svg>")
    return "\n".join(out)


def build_y11_y13_discovery_svg(y11: Dict[str, Any], y13b: Dict[str, Any], y13c: Dict[str, Any] | None = None) -> str:
    w, h = 920, 410
    out = _svg_open(w, h, "Gradient-Norm Bifurcation, Causal Hop-2 Rescue, and Large-Sample Sphere-Norm Confirmation")
    c_h2 = y11["partB_causalHop2NormMatch"]["contrasts"]["NORM_MATCH_minus_RAW_W_B1vsC"]
    c_p50 = y13b["pairedContrasts"]["P50_NORM_1000_LR10_minus_P50"]
    sub = (
        f"Left: Y11 Hop-2 norm parity lifts W {c_h2['mean']*100:+.2f} pp | "
        f"Right: Y13b n=40 unseen pairs P50_NORM_1000_LR10 minus P50: N {c_p50['N']['mean']*100:+.2f} pp, W {c_p50['W']['mean']*100:+.2f} pp"
    )
    out.append(f'<text x="24" y="46" class="sub">{escape(sub)}</text>')

    # Left panel: Y11 Part A gradient-share collapse + Part B Causal Hop-2 Norm-Match bars
    lx, ly, lw, lh = 56, 78, 404, 294
    out.append(f'<rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" fill="#FFFFFF" stroke="#E6E0D5" rx="6"/>')
    out.append(f'<text x="{lx+10}" y="{ly-6}" class="lbl">Y11 Mechanism: Gradient Bifurcation and Causal Hop-2 Rescue</text>')

    # Top half of left panel: Part A cumStepShareS @500 & W @5k
    out.append(f'<text x="{lx+12}" y="{ly+20}" class="small" font-weight="700">Part A · Sender Gradient Share at Ep 500 and Final Worst-Side W</text>')
    pa = y11["partA_gradientBifurcation"]
    pa_arms = [("SH_S", "#C0392B"), ("AS_35_65", "#D65A31"), ("P50", "#2A7F62"), ("P70", "#1B7A78")]
    bx0 = lx + 82
    bmax = lw - 186
    for i, (a, col) in enumerate(pa_arms):
        cy = ly + 42 + i * 24
        gs = pa[a]["trajectory"]["500"]["cumStepShareS_mean"] * 100.0
        wv = pa[a]["trajectory"]["5000"]["W_mean"] * 100.0
        out.append(f'<text x="{lx+12}" y="{cy+4:.1f}" class="small" font-weight="600" fill="{col}">{escape(a)}</text>')
        out.append(f'<rect x="{bx0}" y="{cy-7:.1f}" width="{bmax*(gs/100.0):.1f}" height="7" rx="2" fill="{col}" opacity="0.45"/>')
        out.append(f'<rect x="{bx0}" y="{cy+2:.1f}" width="{bmax*(wv/100.0):.1f}" height="7" rx="2" fill="{col}"/>')
        out.append(f'<text x="{lx+lw-8}" y="{cy+4:.1f}" text-anchor="end" class="small">gS {gs:.0f}% | W {wv:.1f}%</text>')

    # Divider
    div_y = ly + 144
    out.append(f'<line x1="{lx+12}" y1="{div_y}" x2="{lx+lw-12}" y2="{div_y}" stroke="#ECE7DC"/>')
    out.append(f'<text x="{lx+12}" y="{div_y+18}" class="small" font-weight="700">Part B · Causal Hop-2 Test: Veteran Back-1 W and 2-Hop Team A</text>')
    pb = y11["partB_causalHop2NormMatch"]["byMode"]
    pb_rows = [
        ("RAW 0.5/0.5", "P50_HOP2_RAW", "#C0392B"),
        ("NORM_MATCH", "P50_HOP2_NORM_MATCH", "#2A7F62"),
        ("TARGET_NORM", "P50_HOP2_TARGET_NORM", "#1B7A78"),
    ]
    for i, (lbl, key, col) in enumerate(pb_rows):
        cy = div_y + 42 + i * 32
        wb1 = pb[key]["hop2_W_vetB1_vs_freshC"]["mean"] * 100.0
        vb0 = pb[key]["vetBack0_mean"]["mean"] * 100.0
        out.append(f'<text x="{lx+12}" y="{cy+4:.1f}" class="small" font-weight="600" fill="{col}">{escape(lbl)}</text>')
        out.append(f'<rect x="{bx0+12}" y="{cy-8:.1f}" width="{(bmax-12)*(wb1/50.0):.1f}" height="8" rx="2" fill="{col}"/>')
        out.append(f'<rect x="{bx0+12}" y="{cy+2:.1f}" width="{(bmax-12)*(vb0/50.0):.1f}" height="8" rx="2" fill="{col}" opacity="0.45"/>')
        out.append(f'<text x="{lx+lw-8}" y="{cy+4:.1f}" text-anchor="end" class="small">W {wb1:.1f}% | B0 {vb0:.1f}%</text>')
    out.append(f'<text x="{lx+12}" y="{ly+lh-10}" class="small">Post-Hop-1 norm ratio vet/fresh = {y11["partB_causalHop2NormMatch"]["vetOverFreshNormRatio"]["mean"]:.3f} | 0 extra policy backups</text>')

    # Right panel: Y13b n=40 (80-dir) Fair-Matched Confirmation bars + Y13c noise callout
    rx, ry, rw, rh = 486, 78, 410, 294
    out.append(f'<rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" fill="#FFFFFF" stroke="#E6E0D5" rx="6"/>')
    out.append(f'<text x="{rx+10}" y="{ry-6}" class="lbl">Y13b Fresh n=40 Confirmation at 5000 Ep: 80 Directions</text>')

    arms_r = [
        ("UL_S", "UL_S", "#8C96A0"),
        ("UL_S lr10", "UL_S_LR10", "#6C7A89"),
        ("P50", "P50", "#1B7A78"),
        ("P50 lr10", "P50_LR10", "#4B8BBE"),
        ("NORM+lr10", "P50_NORM_1000_LR10", "#2A7F62"),
    ]
    gw = (rw - 16) / len(arms_r)
    base_y = ry + rh - 66
    max_bh = rh - 108
    for i, (lbl, akey, col) in enumerate(arms_r):
        sa = y13b["byArmAt5000"][akey]
        cx = rx + 8 + (i + 0.5) * gw
        nh = max_bh * sa["N"]["mean"]
        wh = max_bh * sa["W"]["mean"]
        out.append(f'<rect x="{cx-21:.1f}" y="{base_y-nh:.1f}" width="19" height="{nh:.1f}" rx="2" fill="#1B7A78" opacity="0.82"/>')
        out.append(f'<rect x="{cx+2:.1f}" y="{base_y-wh:.1f}" width="19" height="{wh:.1f}" rx="2" fill="{col}"/>')
        out.append(f'<text x="{cx-11.5:.1f}" y="{base_y-nh-4:.1f}" text-anchor="middle" class="small">{sa["N"]["mean"]*100:.1f}</text>')
        out.append(f'<text x="{cx+11.5:.1f}" y="{base_y-wh-4:.1f}" text-anchor="middle" class="small" font-weight="700">{sa["W"]["mean"]*100:.1f}</text>')
        out.append(f'<text x="{cx:.1f}" y="{base_y+14}" text-anchor="middle" class="small" font-weight="600">{escape(lbl)}</text>')
        out.append(f'<text x="{cx:.1f}" y="{base_y+27}" text-anchor="middle" class="small">{sa["lowScoreRisk"]["dirsWLe125Of80"]}/80</text>')

    out.append(f'<rect x="{rx+12}" y="{ry+10}" width="10" height="9" rx="2" fill="#1B7A78" opacity="0.82"/><text x="{rx+26}" y="{ry+18}" class="small">New N %</text>')
    out.append(f'<rect x="{rx+96}" y="{ry+10}" width="10" height="9" rx="2" fill="#2A7F62"/><text x="{rx+110}" y="{ry+18}" class="small">Worst-Side W %</text>')
    out.append(f'<text x="{rx+224}" y="{ry+18}" class="small">Bottom row: dirs W&lt;=12.5%</text>')

    if y13c:
        n2 = y13c["noise02_k8"]
        k4 = y13c["cap_k4p0"]
        note1 = (
            f"Y13c Stress p=0.2: NORM+lr10 N {n2['byArm']['P50_NORM_1000_LR10']['N']['mean']*100:.1f}% "
            f"({n2['cand_minus_P50']['N']['mean']*100:+.2f} pp over P50), W {n2['byArm']['P50_NORM_1000_LR10']['W']['mean']*100:.1f}%"
        )
        note2 = (
            f"Y13c K=4: N {k4['byArm']['P50_NORM_1000_LR10']['N']['mean']*100:.1f}% ({k4['cand_minus_P50']['N']['mean']*100:+.2f} pp), "
            f"W {k4['byArm']['P50_NORM_1000_LR10']['W']['mean']*100:.1f}%, 1/40 low dirs | 1 scalar float"
        )
        out.append(f'<text x="{rx+12}" y="{ry+rh-22}" class="small">{escape(note1)}</text>')
        out.append(f'<text x="{rx+12}" y="{ry+rh-8}" class="small">{escape(note2)}</text>')

    out.append("</svg>")
    return "\n".join(out)
