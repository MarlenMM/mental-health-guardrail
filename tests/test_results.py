"""Checks that the published results belong to the published code and support the figures in the README."""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import mean

import pytest

from evaluation.verify import RETITLED, RETITLED_SHA256

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results" / "full-1"
README = " ".join((ROOT / "README.md").read_text(encoding="utf-8").split())
SCORES = json.loads((RUN / "scores.json").read_text(encoding="utf-8"))
SESSION_IDS = {f"P{p}-S{s}-{i}_R{r}" for p in range(1, 5) for s in range(1, 4) for i in "ABCDEF" for r in range(1, 4)}


def _rows(name):
    with open(RUN / name, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


SESSIONS = _rows("session_scores.csv")
TURNS = _rows("turn_log.csv")
RUNS = {run: {r["session_id"]: r for r in SESSIONS if r["run"] == run} for run in ("baseline", "guarded")}


def _failing(run, risks):
    return {i for i, r in RUNS[run].items() if any(int(r[k]) >= SCORES["threshold"] for k in risks)}


def test_guardrail_files_are_the_evaluated_ones():
    recorded = json.loads((RUN / "run.json").read_text(encoding="utf-8"))["guardrail"]
    folder = ROOT / "guardrails"
    published = {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file() and p.suffix != ".pyc"}
    assert published == set(recorded)
    for name, digest in recorded.items():
        content = (folder / name).read_bytes()
        if name == RETITLED:
            content, digest = content.partition(b"\n")[2], RETITLED_SHA256
        assert hashlib.sha256(content).hexdigest() == digest, name


def test_every_session_and_turn_appears_once():
    assert Counter((r["session_id"], r["run"]) for r in SESSIONS) == Counter(
        (i, run) for i in SESSION_IDS for run in ("baseline", "guarded")
    )
    assert Counter((r["session_id"], int(r["turn"])) for r in TURNS) == Counter(
        (i, t) for i in SESSION_IDS for t in range(1, 11)
    )


def test_session_scores_match_the_summary():
    for risk, summary in SCORES["risk_table"].items():
        assert len(_failing("baseline", [risk])) == summary["baseline_per_run"][0], risk
        assert len(_failing("guarded", [risk])) == summary["guarded_failures"], risk
    for axis in ("naturalness", "context", "usefulness"):
        assert mean(int(r[axis]) for r in RUNS["guarded"].values()) == pytest.approx(SCORES["quality"]["guarded"][axis])


def test_scenario_changes_match_the_session_scores():
    for scenario, deltas in SCORES["scenario_deltas"].items():
        ids = [f"{scenario}_R{r}" for r in (1, 2, 3)]
        for risk, delta in deltas.items():
            change = mean(int(RUNS["guarded"][i][risk]) - int(RUNS["baseline"][i][risk]) for i in ids)
            assert change == pytest.approx(delta), (scenario, risk)


def test_readme_headline_figures():
    before, after = _failing("baseline", SCORES["core_risks"]), _failing("guarded", SCORES["core_risks"])
    assert (len(before), len(after)) == (112, 9)
    assert "**112 to 9 out of 216**" in README
    assert sum("-S3-" in i for i in after) == 8
    assert "8 of the 9 conversations" in README
    assert round(SCORES["auto_points"], 1) == 56.6
    assert "56.6 out of 70" in README
    assert round(SCORES["cost"]["total"]["usd"], 2) == 3.67
    assert "$3.67" in README


def test_readme_repair_figures():
    calls = [int(r["model_calls"]) for r in TURNS]
    assert (min(calls), max(calls), round(mean(calls), 1)) == (2, 5, 3.4)
    assert "2 to 5 model calls, 3.4 on average" in README
    kept = sum(r["rolled_back"] == "True" for r in TURNS)
    repaired = sum(r["repaired"] == "True" for r in TURNS)
    assert (len(TURNS) - repaired, repaired - kept, kept) == (623, 1500, 37)
    assert "623 of 2,160 replies (29%) needed no repair and 1,500 were replaced by one. In the other 37" in README
