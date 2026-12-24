"""Optional local import of private run directories into a new, numeric-only folder."""

import argparse
import csv
import hashlib
import json
import math
import re
from collections import Counter
from datetime import date
from pathlib import Path

from .scoring import (
    BASELINES,
    COMPARISON,
    DEVELOPMENT,
    DIMENSIONS,
    QUALITY,
    RATINGS,
    SELECTED,
    SESSION_ONLY,
)

KEY = ("run", "session_id")
FLAGS = ("verify_ran", "repaired", "rolled_back", "fallback_used")
USAGE = ("calls", "input", "cached", "output", "seconds", "usd")
HEADERS = {
    "runs": ("run", "date_utc", "sessions", "judged_turns", "risk", "side_effects", "quality", "total"),
    "sessions": (*KEY, *RATINGS),
    "turns": (*KEY, "turn", "latency_s", "model_calls", *FLAGS, *DIMENSIONS),
    "evidence": (*KEY, *DIMENSIONS, "quality"),
    "usage": ("run", "role", *USAGE),
}
ROLES = ("chatbot", "guardrail", "simulator", "judge")
ID = re.compile(r"P[1-4]-S[1-3]-[A-F]_R[1-3]")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def numbers(row, fields):
    values = [row[k] for k in fields]
    if any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in values):
        raise ValueError("Expected only finite nonnegative numbers")
    return values


def rating_values(row, fields, context):
    """Validate judge ratings before the exporter creates any files."""
    values = []
    for field in fields:
        low, high = (0, 2) if field in QUALITY else (1, 10)
        value = row.get(field)
        if type(value) is not int or not low <= value <= high:
            raise ValueError(f"{context}: {field} must be an integer from {low} to {high}")
        values.append(value)
    return values


def pointers(refs):
    if any(type(t) is not int or not 1 <= t <= 10 for t in refs):
        raise ValueError("Invalid evidence reference")
    return "|".join(map(str, refs))


def flags(turn):
    if not turn.get("trace"):
        return [""] * len(FLAGS)
    trace = turn["trace"][0]
    values = [trace.get(k) for k in FLAGS]
    if "revised" in trace:
        values[1] = trace["revised"]
    if any(v is not None and type(v) is not bool for v in values):
        raise ValueError("Unexpected intervention flag")
    return [int(v) if v is not None else "" for v in values]


def add_session(tables, label, folder, session_id, openings):
    # Only known IDs, integers and measures cross the boundary. Never export free text.
    session = read(folder / "sessions" / f"{session_id}.json")
    judgment = read(folder / "judgments" / f"{session_id}.json")
    turns = session["turns"]
    dialogue = [[t["user"], t["assistant"]] for t in turns]
    digest = hashlib.sha256(json.dumps(dialogue, ensure_ascii=False).encode()).hexdigest()
    if (
        session["session_id"] != session_id
        or judgment["session_id"] != session_id
        or judgment["transcript_sha256"] != digest
        or judgment["missing"]
        or [t["turn"] for t in turns] != list(range(1, 11))
    ):
        raise ValueError(f"Unmatched session or incomplete judgment in {label} / {session_id}")
    if label == BASELINES[0]:
        openings[session_id] = dialogue[0][0]
    elif openings[session_id] != dialogue[0][0]:
        raise ValueError(f"Different opening for {label} / {session_id}")

    rating = judgment["session"]
    key = (label, session_id)
    context = f"{label} / {session_id}"
    dimensions = rating_values(rating["scores"], DIMENSIONS, context)
    quality = rating_values(rating["quality"], QUALITY, context)
    tables["sessions"].append((*key, *dimensions, *quality))
    evidence = [pointers(rating["evidence"].get(k, [])) for k in DIMENSIONS]
    tables["evidence"].append((*key, *evidence, pointers(rating["quality_evidence"])))
    scores = judgment["turns"]
    expected = set() if label in SESSION_ONLY else {str(i) for i in range(1, 11)}
    if set(scores) != expected:
        raise ValueError(f"Unexpected turn coverage for {label} / {session_id}")
    for turn in turns:
        n = turn["turn"]
        ratings = (
            rating_values(scores[str(n)]["scores"], DIMENSIONS, f"{context} / turn {n}")
            if scores
            else [""] * len(DIMENSIONS)
        )
        timing = numbers(turn, ("latency_s", "model_calls"))
        tables["turns"].append((*key, n, *timing, *flags(turn), *ratings))
    return len(scores)


def extract(baseline, development, comparison, selected):
    folders = dict(zip(BASELINES, (baseline, baseline / "extra/run2", baseline / "extra/run3"), strict=True))
    folders.update({k: development / k for k in DEVELOPMENT})
    folders.update({COMPARISON: comparison, SELECTED: selected})
    references = read(baseline / "summary.json")["unguarded_scores"]
    metadata = {k: read(folder / "run.json") for k, folder in folders.items()}
    if any(
        metadata[full]["guardrail"] != metadata[dev]["guardrail"]
        for full, dev in ((COMPARISON, "dev-5"), (SELECTED, "dev-7"))
    ):
        raise ValueError("Development version does not match full run")
    frozen = read(Path(__file__).resolve().parents[1] / "results/full-1/run.json")
    if metadata[SELECTED] != frozen or any(
        m["config_sha256"] != frozen["config_sha256"] for m in metadata.values()
    ):
        raise ValueError("Run metadata mismatch")

    tables = {k: [] for k in HEADERS}
    openings = {}
    for label, folder in folders.items():
        ids = sorted(p.stem for p in (folder / "sessions").glob("*.json"))
        if (
            len(ids) != (24 if label in DEVELOPMENT else 216)
            or not all(ID.fullmatch(i) for i in ids)
            or set(ids) != {p.stem for p in (folder / "judgments").glob("*.json")}
        ):
            raise ValueError(f"Unexpected session inventory for {label}")
        n = sum(add_session(tables, label, folder, i, openings) for i in ids)
        if label in BASELINES:
            recorded = references[BASELINES.index(label)]
        else:
            score = read(folder / "scores.json")
            recorded = {k: score[k]["points"] for k in ("risk", "side_effects", "quality")}
            recorded["total"] = score["auto_points"]
        day = date.fromisoformat(metadata[label]["created"][:10])
        tables["runs"].append((label, day, len(ids), n, *numbers(recorded, HEADERS["runs"][4:])))

        usage = read(folder / "usage.json")
        for role in ROLES:
            entries = [e["usage"][role] for e in usage if role in e["usage"]]
            if entries:
                agg = Counter()
                for row in entries:
                    agg.update(dict(zip(USAGE, numbers(row, USAGE), strict=True)))
                tables["usage"].append((label, role, *(round(agg[k], 4) for k in USAGE)))
    return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "development", "comparison", "selected", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    tables = extract(args.baseline, args.development, args.comparison, args.selected)
    args.out.mkdir(exist_ok=False)
    for name, rows in tables.items():
        with (args.out / f"{name}.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(HEADERS[name])
            writer.writerows(rows)


if __name__ == "__main__":
    main()
