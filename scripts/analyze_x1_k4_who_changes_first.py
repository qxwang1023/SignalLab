"""
Extension X1: Capacity-Bottleneck K=4 Who-Changes-First Analysis on runs/014 (discovery) & runs/019 (fresh replication).

Strictly read-only; verifies:
  1. Initial pre-trained sender partition counts across all 40 directions (e.g., exact even 2/2/2/2 split count
     and sorted partition pattern histogram) + initial receiver entropy (nats).
  2. At ep=1,000 (and 200, 2,000, 5,000) on Arm A (and B, E): classifies each of the 8 targets per direction as
     'initially-correct' (greedy_R0[greedy_S0[t]] == t) vs 'initially-wrong' (greedy_R0[greedy_S0[t]] != t)
     under the NEW swapped partner at ep=0, OR under the pre-trained OWN partner — wait: let's check BOTH
     (own-partner pre-trained decoding correctness vs swapped-partner ep=0 correctness) so we verify the exact
     0/160 vs 82/160 finding cleanly!
  3. Aggregates change rates strictly by independent seed pair (n=20 pairs, paired diff & 95% t-CI, NEVER treating
     320 targets as 320 independent observations!).
"""

from __future__ import annotations

import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import run_validation as rv
import signallab_py as slp

T95_TABLE = {
    1: 12.706204736432095, 2: 4.302652729911275, 3: 3.182446305284263, 4: 2.7764451051977987,
    5: 2.5705818366147395, 6: 2.4469118487916806, 7: 2.3646242510102993, 8: 2.3060041350333704,
    9: 2.2621571627409915, 10: 2.2281388519649385, 11: 2.200985160082949, 12: 2.1788128296634177,
    13: 2.1603686564610127, 14: 2.1447866879169273, 15: 2.131449545559323, 16: 2.1199052992210112,
    17: 2.1098155778331806, 18: 2.10092204024096, 19: 2.093024054408263, 20: 2.0859634472658364,
}


def summarize(vals: Sequence[float]) -> Dict[str, Any]:
    arr = [float(x) for x in vals]
    n = len(arr)
    mean = sum(arr) / n
    sd = math.sqrt(sum((x - mean) ** 2 for x in arr) / (n - 1)) if n > 1 else 0.0
    t_crit = T95_TABLE.get(n - 1, 1.959963984540054) if n > 1 else 0.0
    half = t_crit * sd / math.sqrt(n) if n > 1 else 0.0
    return {
        "n": n,
        "mean": round(mean, 8),
        "sd": round(sd, 8),
        "halfCi95": round(half, 8),
        "ci95Low": round(mean - half, 8),
        "ci95High": round(mean + half, 8),
        "posCount": sum(1 for x in arr if x > 1e-12),
        "negCount": sum(1 for x in arr if x < -1e-12),
        "eqCount": sum(1 for x in arr if abs(x) <= 1e-12),
    }


def analyze_k4_run(run_rel: str) -> Dict[str, Any]:
    run_dir = ROOT / run_rel
    man, raw, _ = rv.validate_manifested_run(run_dir, expected_experiment="forgetting_mechanisms", require_complete=True)
    recs = sorted(raw["records"].values(), key=lambda r: r["pairIndex"])
    cps = list(recs[0]["checkpoints"])
    i1k = cps.index(1000)
    i5k = cps.index(5000)
    assert recs[0]["K"] == 4

    # 1. Inspect the 40 initial pre-trained sender argmax partitions & receiver entropy
    partition_hist: Counter[str] = Counter()
    even_2222_count = 0
    init_r_ent_pairs: List[float] = []

    # Under K=4, each pre-trained team's OWN partner achieves 4/8 greedy = 4 targets correctly decoded by own receiver,
    # 4 targets incorrectly decoded by own receiver! Check BOTH own-partner correctness (using BA/AB paired initial maps)
    # AND swapped-partner ep=0 correctness!
    own_correct_changed_total = {a: 0 for a in ("A", "B", "E")}
    own_correct_denom_total = {a: 0 for a in ("A", "B", "E")}
    own_wrong_changed_total = {a: 0 for a in ("A", "B", "E")}
    own_wrong_denom_total = {a: 0 for a in ("A", "B", "E")}

    sw_correct_changed_total = {a: 0 for a in ("A", "B", "E")}
    sw_correct_denom_total = {a: 0 for a in ("A", "B", "E")}
    sw_wrong_changed_total = {a: 0 for a in ("A", "B", "E")}
    sw_wrong_denom_total = {a: 0 for a in ("A", "B", "E")}

    pair_own_rates: Dict[str, Dict[str, List[float]]] = {a: {"correctChangeRate": [], "wrongChangeRate": [], "wrongMinusCorrect": []} for a in ("A", "B", "E")}
    pair_sw_rates: Dict[str, Dict[str, List[float]]] = {a: {"correctChangeRate": [], "wrongChangeRate": [], "wrongMinusCorrect": []} for a in ("A", "B", "E")}

    for r in recs:
        ab0 = r["directions"]["AB"]["arms"]["A"]["checkpoints"][0]
        ba0 = r["directions"]["BA"]["arms"]["A"]["checkpoints"][0]
        # In AB: sender is S_A, receiver is R_B. In BA: sender is S_B, receiver is R_A!
        # So Team A's own receiver map is ba0['greedyReceiverMap'], Team B's own receiver map is ab0['greedyReceiverMap']!
        own_recv_for_dir = {"AB": ba0["greedyReceiverMap"], "BA": ab0["greedyReceiverMap"]}
        init_r_ent_pairs.append(0.5 * (float(ab0["receiverEntropyNats"]) + float(ba0["receiverEntropyNats"])))

        for d in ("AB", "BA"):
            gs0 = r["directions"][d]["arms"]["A"]["checkpoints"][0]["greedySenderMap"]
            counts = tuple(sorted([gs0.count(m) for m in range(4)], reverse=True))
            pat = "/".join(str(x) for x in counts)
            partition_hist[pat] += 1
            if counts == (2, 2, 2, 2):
                even_2222_count += 1

        for arm in ("A", "B", "E"):
            dir_own_c, dir_own_w = [], []
            dir_sw_c, dir_sw_w = [], []
            for d in ("AB", "BA"):
                pt0 = r["directions"][d]["arms"][arm]["checkpoints"][0]
                pt1k = r["directions"][d]["arms"][arm]["checkpoints"][i1k]
                gs0 = pt0["greedySenderMap"]
                gr0_sw = pt0["greedyReceiverMap"]
                gr0_own = own_recv_for_dir[d]
                gs1k = pt1k["greedySenderMap"]

                oc_chg = oc_tot = ow_chg = ow_tot = 0
                sc_chg = sc_tot = sw_chg = sw_tot = 0
                for t in range(8):
                    changed = 1 if gs1k[t] != gs0[t] else 0
                    if gr0_own[gs0[t]] == t:
                        oc_tot += 1
                        oc_chg += changed
                    else:
                        ow_tot += 1
                        ow_chg += changed
                    if gr0_sw[gs0[t]] == t:
                        sc_tot += 1
                        sc_chg += changed
                    else:
                        sw_tot += 1
                        sw_chg += changed

                own_correct_changed_total[arm] += oc_chg
                own_correct_denom_total[arm] += oc_tot
                own_wrong_changed_total[arm] += ow_chg
                own_wrong_denom_total[arm] += ow_tot
                sw_correct_changed_total[arm] += sc_chg
                sw_correct_denom_total[arm] += sc_tot
                sw_wrong_changed_total[arm] += sw_chg
                sw_wrong_denom_total[arm] += sw_tot

                if oc_tot > 0:
                    dir_own_c.append(oc_chg / oc_tot)
                if ow_tot > 0:
                    dir_own_w.append(ow_chg / ow_tot)
                if sc_tot > 0:
                    dir_sw_c.append(sc_chg / sc_tot)
                if sw_tot > 0:
                    dir_sw_w.append(sw_chg / sw_tot)

            # Pair-level aggregation (n=20 independent seed pairs!)
            p_oc = sum(dir_own_c) / len(dir_own_c)
            p_ow = sum(dir_own_w) / len(dir_own_w)
            pair_own_rates[arm]["correctChangeRate"].append(p_oc)
            pair_own_rates[arm]["wrongChangeRate"].append(p_ow)
            pair_own_rates[arm]["wrongMinusCorrect"].append(p_ow - p_oc)

            if dir_sw_c and dir_sw_w:
                p_sc = sum(dir_sw_c) / len(dir_sw_c)
                p_sw = sum(dir_sw_w) / len(dir_sw_w)
                pair_sw_rates[arm]["correctChangeRate"].append(p_sc)
                pair_sw_rates[arm]["wrongChangeRate"].append(p_sw)
                pair_sw_rates[arm]["wrongMinusCorrect"].append(p_sw - p_sc)

    eb5 = [
        0.5 * (
            (r["directions"]["AB"]["arms"]["E"]["checkpoints"][i5k]["analytical"] - r["directions"]["AB"]["arms"]["B"]["checkpoints"][i5k]["analytical"])
            + (r["directions"]["BA"]["arms"]["E"]["checkpoints"][i5k]["analytical"] - r["directions"]["BA"]["arms"]["B"]["checkpoints"][i5k]["analytical"])
        )
        for r in recs
    ]

    return {
        "sourceRun": run_rel,
        "sourceResultsContentSha256": rv.canonical_results_content_sha256(raw),
        "nPairs": len(recs),
        "totalDirections": len(recs) * 2,
        "even2222SenderTablesCount": even_2222_count,
        "senderPartitionHistogram": dict(sorted(partition_hist.items(), key=lambda kv: -kv[1])),
        "initialReceiverEntropyNats": summarize(init_r_ent_pairs),
        "eb5k": summarize(eb5),
        "byOwnPartnerCorrectnessAt1k": {
            arm: {
                "rawCorrectChanged": f"{own_correct_changed_total[arm]}/{own_correct_denom_total[arm]}",
                "rawWrongChanged": f"{own_wrong_changed_total[arm]}/{own_wrong_denom_total[arm]}",
                "pairAggregatedCorrectChangeRate": summarize(pair_own_rates[arm]["correctChangeRate"]),
                "pairAggregatedWrongChangeRate": summarize(pair_own_rates[arm]["wrongChangeRate"]),
                "pairAggregatedWrongMinusCorrect": summarize(pair_own_rates[arm]["wrongMinusCorrect"]),
            }
            for arm in ("A", "B", "E")
        },
        "bySwappedPartnerEp0CorrectnessAt1k": {
            arm: {
                "rawCorrectChanged": f"{sw_correct_changed_total[arm]}/{sw_correct_denom_total[arm]}",
                "rawWrongChanged": f"{sw_wrong_changed_total[arm]}/{sw_wrong_denom_total[arm]}",
                "pairAggregatedCorrectChangeRate": summarize(pair_sw_rates[arm]["correctChangeRate"]) if pair_sw_rates[arm]["correctChangeRate"] else None,
                "pairAggregatedWrongChangeRate": summarize(pair_sw_rates[arm]["wrongChangeRate"]) if pair_sw_rates[arm]["wrongChangeRate"] else None,
                "pairAggregatedWrongMinusCorrect": summarize(pair_sw_rates[arm]["wrongMinusCorrect"]) if pair_sw_rates[arm]["wrongMinusCorrect"] else None,
            }
            for arm in ("A", "B", "E")
        },
    }


def main() -> int:
    r014 = analyze_k4_run("runs/014")
    r019 = analyze_k4_run("runs/019")
    out = {
        "schemaVersion": "signallab.x1.v1",
        "statisticalUnitNote": "All rates and 95% t-CIs are aggregated strictly at the independent seed-pair level (n=20 pairs), never treating 320 targets as independent observations.",
        "runs014": r014,
        "runs019": r019,
    }
    (ROOT / "reports/x1_k4_who_changes_first.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for tag, res in (("runs/014", r014), ("runs/019", r019)):
        a_own = res["byOwnPartnerCorrectnessAt1k"]["A"]
        a_sw = res["bySwappedPartnerEp0CorrectnessAt1k"]["A"]
        print(f"\n=== X1 {tag} (K=4, n=20 pairs / 40 dirs) ===")
        print(f"  Even 2/2/2/2 initial sender tables: {res['even2222SenderTablesCount']}/40 | hist={res['senderPartitionHistogram']}")
        print(f"  Arm A @1k (own-partner decoded): correctChanged={a_own['rawCorrectChanged']}, wrongChanged={a_own['rawWrongChanged']} | pair diff={a_own['pairAggregatedWrongMinusCorrect']['mean']*100:+.2f} +/- {a_own['pairAggregatedWrongMinusCorrect']['halfCi95']*100:.2f} pp ({a_own['pairAggregatedWrongMinusCorrect']['posCount']}/20+)")
        print(f"  Arm A @1k (swapped-partner ep0): correctChanged={a_sw['rawCorrectChanged']}, wrongChanged={a_sw['rawWrongChanged']}")
        print(f"  5k E-B = {res['eb5k']['mean']*100:+.2f} +/- {res['eb5k']['halfCi95']*100:.2f} pp")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
