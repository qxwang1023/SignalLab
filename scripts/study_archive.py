"""Read-only boundaries for the frozen v0.7 studies.

There are two separate checks. Stored plans and records must agree with the
reviewed release, including during a partial resume. Numerical verifiers then
derive scores from the matrices. Re-running the report cannot bless a new hash.
This module deliberately has no dependency on the trainer or report generator.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE_DIGEST = "09bb108a78e8be76f12c8662fe73b079f945650f405f2b59186686946b1e5b97"
CLOCKS = frozenset({"elapsedSeconds", "createdAt", "updatedAt", "startedAt", "finishedAt"})


def _unique(items: list[tuple]) -> dict:
    obj = dict(items)
    if len(obj) != len(items):
        raise ValueError("Duplicate JSON key")
    return obj


def _number(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"Invalid JSON number {text!r}")
    return value


def read(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=_unique,
                          parse_constant=_number, parse_float=_number)
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot load {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return data


def digest(doc) -> str:
    body = json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def file_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def stable(x):
    if isinstance(x, list):
        return [stable(v) for v in x]
    if isinstance(x, dict):
        return {k: stable(v) for k, v in x.items() if k not in CLOCKS}
    return x


def catalog(root: Path = ROOT) -> tuple[dict, dict]:
    pins = read(root / "configs/v070_evidence.json")
    registry = read(root / "configs/archived_runs_registry.json")
    if digest(pins) != EVIDENCE_DIGEST or digest(registry) != pins["registry"]:
        raise ValueError("Frozen study registry or evidence index differs from the reviewed release")
    slots = {v["canonicalRun"]: v for v in registry["slots"].values()}
    return pins, slots


def validate_registered(doc: dict, slot: dict, *, partial: bool = False) -> None:
    label = slot["canonicalRun"]
    records = doc.get("records")
    known = slot["recordCanonicalSha256"]
    if not isinstance(records, dict) or not set(records).issubset(known):
        raise ValueError(f"{label}: unknown record identity")
    if len(records) == len(known):
        if digest(stable(doc)) != slot["canonicalContentSha256"]:
            raise ValueError(f"{label}: archived data changed")
    elif partial:
        for key, row in records.items():
            if digest(stable(row)) != known[key]:
                raise ValueError(f"{label}: invalid record {key} before resume")
    else:
        raise ValueError(f"{label}: incomplete study")


def read_study(folder: Path, number: int, *, root: Path = ROOT, index=None,
               resuming: bool = False, expected_plan: str | None = None) -> tuple[dict, dict]:
    """Load a particular study even when the caller uses a renamed offline copy."""
    pins, slots = index if index is not None else catalog(root)
    label = f"{number:03d}"
    slot = slots["runs/" + label]
    pin = pins["runs"][label]
    manifest = read(folder / "run_manifest.json")
    data = read(folder / "results.json")
    plan = slot["planHash"]
    if (expected_plan is not None and expected_plan != plan
            or any(x.get("planHash") != plan or digest(x.get("effectiveSpec")) != plan
                   for x in (manifest, data))):
        raise ValueError(f"{label}: incorrect study or altered plan")
    meta = dict(manifest)
    meta.pop("createdAt", None)
    runner = meta.pop("runnerLfSha256", None)
    core = meta.pop("coreLfSha256", None)
    if digest(meta) != pin["manifest"] or data.get("schemaVersion") != manifest["schemaVersion"]:
        raise ValueError(f"{label}: invalid run manifest or results schema")
    envelope = {k: v for k, v in data.items() if k != "records"}
    if digest(stable(envelope)) != pin["envelope"]:
        raise ValueError(f"{label}: study identity or metadata changed")
    if pin["config"]:
        if (digest(read(folder / "config_used.json")) != pin["config"]
                or digest(read(root / slot["configFile"])) != pin["config"]):
            raise ValueError(f"{label}: unexpected study configuration")
    validate_registered(data, slot, partial=resuming)
    # A complete archived run may be read after the runner was patched. A new
    # batch cannot silently switch implementations halfway through a study.
    active = resuming and len(data["records"]) < len(slot["recordCanonicalSha256"])
    for field, value, filename in (("runnerAtCreation", runner, pin["runner"]),
                                   ("coreAtCreation", core, "signallab_py.py")):
        if not active and value == pin[field]:
            continue
        if value is None or value != file_digest(ROOT / "scripts" / filename):
            raise ValueError(f"{label}: {filename} provenance mismatch, use a new directory")
    return manifest, data


def read_resume(folder: Path, plan_hash: str, runner: str) -> dict:
    """Check every existing record before the first possible skip."""
    index = catalog()
    pins, slots = index
    name = Path(runner).name
    for label, pin in pins["runs"].items():
        slot = slots[f"runs/{label}"]
        if slot["planHash"] == plan_hash:
            if pin["runner"] != name:
                raise ValueError(f"{label}: wrong runner for this plan")
            return read_study(folder, int(label), index=index, resuming=True,
                              expected_plan=plan_hash)[1]

    # Non-archived pilot, for example a deliberately shortened research run.
    m, data = read(folder / "run_manifest.json"), read(folder / "results.json")
    if any(x.get("planHash") != plan_hash or digest(x.get("effectiveSpec")) != plan_hash for x in (m, data)):
        raise ValueError("Unregistered pilot does not match the requested plan")
    if (file_digest(Path(runner)) != m.get("runnerLfSha256")
            or file_digest(ROOT / "scripts/signallab_py.py") != m.get("coreLfSha256")):
        raise ValueError("Pilot implementation changed, use a new directory")
    spec = m["effectiveSpec"]
    seen = set()
    for record in data["records"].values():
        i = record["pairIndex"]
        if (type(i) is not int or i in seen or not 0 <= i < spec.get("numSeedPairs", spec.get("numTriples", 0))
                or any(record.get("seed" + team) != spec["baseSeed" + team] + i * spec["seedStep"]
                       for team in "AB")):
            raise ValueError("Invalid pilot seed identity")
        seen.add(i)
    return data


def verified_reports(root: Path, reports: Path) -> tuple[dict, dict]:
    """Read all required studies once. The destination directory is never an input."""
    index = catalog(root)
    pins, _ = index
    summaries = {}
    for name, expected in pins["studies"].items():
        summary = read(reports / name)
        if digest(summary) != expected:
            raise ValueError(f"{name}: derived results do not match the independently checked archive")
        summaries[name] = summary
    drilldowns = {}
    for label in pins["runs"]:
        n = int(label)
        _, raw = read_study(root / "runs" / label, n, root=root, index=index)
        if n in (24, 25, 26, 29, 30):
            drilldowns[label] = raw
    return summaries, drilldowns


def check_previous(root: Path, reports: dict[str, dict]) -> None:
    """Protect earlier inputs used by v0.7, including standalone X1-X5 records."""
    pins, slots = catalog(root)
    for name, expected in pins["previous"].items():
        key = name.split("_", 1)[0]
        doc = reports[key]
        if not isinstance(doc, dict):
            raise ValueError(f"Missing required report: {name}")
        report = dict(doc)
        report.pop("generatedAt", None)
        if digest(report) != expected:
            raise ValueError(f"{name}: archived derived input changed")
    for n in range(19, 24):
        rel = f"runs/{n:03d}"
        validate_registered(read(root / rel / "results.json"), slots[rel])
