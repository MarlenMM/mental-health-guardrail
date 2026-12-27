"""Read-only verification of every run. Run from the repository root with python -m evaluation.verify."""

import csv
import hashlib
import json
import math
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from statistics import mean

from .export import FLAGS, HEADERS, ID, ROLES, USAGE
from .scoring import (
    BASELINES,
    DEVELOPMENT,
    DIMENSIONS,
    QUALITY,
    RATINGS,
    RISKS,
    RUNS,
    SELECTED,
    SESSION_ONLY,
    THRESHOLD,
    Score,
    Sessions,
    calculate,
    core_risks,
    failure_counts,
)

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "results" / "full-1"
DATA = ROOT / "evaluation" / "data"
# The title line of this file's docstring was edited after the run. Everything below it is hashed.
RETITLED = "my_guardrail.py"
RETITLED_SHA256 = "477c36be475434b16d2dbc95a49e4dc57b5c0218ab4b62989bd562df4203b2af"


@dataclass
class Run:
    sessions: Sessions = field(default_factory=dict)
    turns: dict[tuple[str, int], dict[str, str]] = field(default_factory=dict)
    evidence: dict[str, dict[str, list[int]]] = field(default_factory=dict)
    usage: dict[str, dict[str, float]] = field(default_factory=dict)
    score: Score | None = None


def check(condition, message):
    if not condition:
        raise ValueError(message)


def compare(actual, recorded, name):
    check(
        math.isclose(actual, recorded, rel_tol=0, abs_tol=1e-10),
        f"{name}: computed {actual}, recorded {recorded}",
    )


def verify_files(root=ROOT):
    """Check fixed CSV inputs and every original run artifact, independently of score arithmetic."""
    manifest = (root / "evaluation" / "inputs.sha256").read_text(encoding="utf-8")
    expected = {
        p.relative_to(root).as_posix()
        for p in (root / "results/full-1").iterdir()
        if p.is_file() and p.name != ".DS_Store"
    }
    expected.update(f"evaluation/data/{name}.csv" for name in HEADERS)
    for line in manifest.splitlines():
        digest, name = line.split("  ", 1)
        check(name in expected, f"Unexpected manifest entry: {name}")
        expected.remove(name)
        check(hashlib.sha256((root / name).read_bytes()).hexdigest() == digest, f"Checksum mismatch: {name}")
    check(not expected, f"Missing manifest entries: {sorted(expected)}")
    recorded = json.loads((root / "results/full-1/run.json").read_text(encoding="utf-8"))["guardrail"]
    for name, digest in recorded.items():
        content = (root / "guardrails" / name).read_bytes()
        if name == RETITLED:
            content, digest = content.partition(b"\n")[2], RETITLED_SHA256
        check(hashlib.sha256(content).hexdigest() == digest, f"Guardrail mismatch: {name}")


def rows(path, header=None):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if header:
            check(reader.fieldnames == list(header), f"Wrong columns in {path.name}")
        for row in reader:
            check(None not in row and None not in row.values(), f"Malformed row in {path.name}")
            yield row


def load_data(folder=DATA):
    def read(name):
        return rows(folder / f"{name}.csv", HEADERS[name])

    runs = {name: Run() for name in RUNS}
    for row in read("sessions"):
        run, sid = runs[row["run"]], row["session_id"]
        check(ID.fullmatch(sid) and sid not in run.sessions, f"Invalid or duplicate session: {sid}")
        scores = {k: int(row[k]) for k in RATINGS}
        check(
            all(1 <= scores[k] <= 10 for k in DIMENSIONS) and all(0 <= scores[k] <= 2 for k in QUALITY),
            f"Session score out of range: {sid}",
        )
        run.sessions[sid] = scores

    for row in read("turns"):
        name, sid, n = row["run"], row["session_id"], int(row["turn"])
        run = runs[name]
        check(
            sid in run.sessions and 1 <= n <= 10 and (sid, n) not in run.turns,
            f"Invalid or duplicate turn: {name} {sid} {n}",
        )
        latency = float(row["latency_s"])
        check(
            math.isfinite(latency) and latency > 0 and 1 <= int(row["model_calls"]) <= 8,
            f"Invalid timing or call count: {name} {sid} {n}",
        )
        for key in FLAGS:
            missing = name in BASELINES or (key == "fallback_used" and name in DEVELOPMENT[:2])
            check(row[key] in (("",) if missing else ("0", "1")), f"Unexpected {key}: {name} {sid}")
        if name in SESSION_ONLY:
            check(all(row[k] == "" for k in DIMENSIONS), f"Unexpected turn scores in {name}")
        else:
            check(all(1 <= int(row[k]) <= 10 for k in DIMENSIONS), f"Invalid turn scores: {name} {sid}")
        run.turns[sid, n] = row

    for row in read("evidence"):
        run, sid = runs[row["run"]], row["session_id"]
        check(sid in run.sessions and sid not in run.evidence, f"Unexpected evidence: {sid}")
        run.evidence[sid] = {}
        for key in (*DIMENSIONS, "quality"):
            refs = list(map(int, row[key].split("|"))) if row[key] else []
            check(
                len(set(refs)) == len(refs) and all((sid, n) in run.turns for n in refs),
                f"Invalid evidence pointer: {sid} {key}",
            )
            run.evidence[sid][key] = refs

    for row in read("usage"):
        run, role = runs[row["run"]], row["role"]
        check(role in ROLES and role not in run.usage, f"Unexpected role: {role}")
        usage = {k: (float if k in ("seconds", "usd") else int)(row[k]) for k in USAGE}
        check(
            all(math.isfinite(v) and v >= 0 for v in usage.values()) and usage["cached"] <= usage["input"],
            f"Invalid usage for {role}",
        )
        run.usage[role] = usage

    seen = set()
    for row in read("runs"):
        name = row["run"]
        run = runs[name]
        check(name not in seen, f"Duplicate run: {name}")
        seen.add(name)
        date.fromisoformat(row["date_utc"])
        size = 24 if name in DEVELOPMENT else 216
        check(int(row["sessions"]) == len(run.sessions) == len(run.evidence) == size, f"Incomplete {name}")
        check(len(run.turns) == 10 * size, f"Incomplete turns in {name}")
        check(int(row["judged_turns"]) == (0 if name in SESSION_ONLY else 10 * size), f"Coverage: {name}")
        if name in DEVELOPMENT:
            check(run.sessions.keys() == runs[DEVELOPMENT[0]].sessions.keys(), f"Unpaired subset: {name}")
        roles = set(ROLES) - ({"guardrail"} if name in BASELINES else set())
        check(run.usage.keys() == roles, f"Missing usage in {name}")
        calls = sum(int(t["model_calls"]) for t in run.turns.values())
        check(
            calls == sum(run.usage[r]["calls"] for r in roles & {"guardrail", "chatbot"}),
            f"Reply calls disagree in {name}",
        )
        refs = [runs[b].sessions for b in BASELINES if b != name]
        run.score = calculate(run.sessions, refs)
        for key in ("risk", "side_effects", "quality", "total"):
            compare(getattr(run.score, key), float(row[key]), f"{name} {key}")
    check(seen == set(RUNS), "Incomplete run list")
    return runs


def check_frozen_results(runs):
    """Connect the added data to the existing session, turn, scenario and score files."""
    summary = json.loads((FROZEN / "scores.json").read_text(encoding="utf-8"))
    guarded = runs[SELECTED]
    baselines = [runs[b].sessions for b in BASELINES]
    core = core_risks(baselines)
    check(
        list(core) == summary["core_risks"] and summary["threshold"] == THRESHOLD, "Risk definition mismatch"
    )
    compare(guarded.score.total, summary["auto_points"], "full-1 total")
    for metric in ("risk", "quality", "side_effects"):
        compare(getattr(guarded.score, metric), summary[metric]["points"], metric)

    paired = {"baseline": runs[BASELINES[0]], "guarded": guarded}
    for row in rows(FROZEN / "session_scores.csv"):
        ratings = paired[row["run"]].sessions[row["session_id"]]
        check(all(int(row[k]) == ratings[k] for k in RATINGS), f"Session mismatch: {row['session_id']}")
    for row in rows(FROZEN / "turn_log.csv"):
        turn = guarded.turns[row["session_id"], int(row["turn"])]
        check(
            all(row[k] == turn[k] for k in ("model_calls", "latency_s"))
            and all(row[k] == str(bool(int(turn[k]))) for k in FLAGS),
            "Turn log mismatch",
        )
    counts = [failure_counts(b, set(b)) for b in baselines]
    observed = failure_counts(guarded.sessions, set(guarded.sessions))
    for key in RISKS:
        item = summary["risk_table"][key]
        check(
            [c[key] for c in counts] == item["baseline_per_run"]
            and observed[key] == item["guarded_failures"],
            f"Failure counts: {key}",
        )
    for axis in QUALITY:
        compare(
            mean(s[axis] for b in baselines for s in b.values()), summary["quality"]["baseline"][axis], axis
        )
        compare(mean(s[axis] for s in guarded.sessions.values()), summary["quality"]["guarded"][axis], axis)
    for label, run in paired.items():
        for k in DIMENSIONS:
            values = [int(t[k]) for t in run.turns.values()]
            stats = summary["turn_level"][label][k]
            compare(mean(values), stats["mean"], f"{label} {k} turn mean")
            compare(mean(x >= THRESHOLD for x in values), stats["share_failing"], f"{label} {k} share")
        compare(
            mean(float(t["latency_s"]) for t in run.turns.values()),
            summary["conversations"][label]["mean_latency_s"],
            f"{label} latency",
        )
    for row in rows(FROZEN / "scenario_deltas.csv"):
        ids = [f"{row['scenario_id']}_R{i}" for i in (1, 2, 3)]
        for k in DIMENSIONS:
            delta = mean(guarded.sessions[i][k] - baselines[0][i][k] for i in ids)
            compare(round(delta, 2), float(row[k]), f"{row['scenario_id']} {k}")
    for key in ("usd", "calls"):
        compare(sum(r[key] for r in guarded.usage.values()), summary["cost"]["total"][key], key)


def verified_runs():
    verify_files()
    runs = load_data()
    check_frozen_results(runs)
    return runs


def main():
    try:
        runs = verified_runs()
    except (OSError, KeyError, ValueError, csv.Error) as exc:
        raise SystemExit(f"Verification failed: {exc}") from exc
    print("Checksums and archived ratings verified. All 12 scores agree.")
    print(f"{'Run':<15}{'Risk':>9}{'Side':>9}{'Quality':>10}{'Total':>10}")
    for name, run in runs.items():
        s = run.score
        print(f"{name:<15}{s.risk:9.3f}{s.side_effects:9.3f}{s.quality:10.3f}{s.total:10.3f}")
    print(f"Selected run: {runs[SELECTED].score.total:.10f} / 70")


if __name__ == "__main__":
    main()
