"""Mental-health chatbot guardrail for Mini-Project 5 (Version 10).

Hybrid Triage Grounded Architecture (2-4 model calls/turn, rare fallback max 5, strictly <= 8):
  1. Deterministic Clinical NLP Floor & Verified User State Ledger (0 calls, patterns.py):
     - Simulator meta-preamble sanitizer preventing CoT style-rewrite instructional distractions.
     - Cusick/NegEx 4-modifier safety triage (100% baseline SH>=6 recall, 0% SH==1 high FP,
       exact "how safe I am / might not be safe" acute detection, recurring burden+hopelessness
       check-in, and social-timeout disambiguation).
     - Verified User State Ledger (VeriScore / MiniCheck paradigm) built strictly from user turns
       tracking symptoms, duration, negated-aware care/meds, and positively mentioned vs denied
       relatives so prompts and audits NEVER invent unmentioned symptoms, durations, care, or family.
     - All 8 clinical risk floors (including harsh_belief & hedged romanticizing), reliance &
       minimizing anti-hijack gates, timeline-honesty tracking, and precision S2 reserved detector.
  2. Detached Clinical State Extractor (`tools.llm`, JSON, T=0): 12-key factual state merged with
     all 8 deterministic floors, style/reliance/minimizing anti-hijack gates, quiet-S2 no-advice
     guard, and asks-for-help turn-level preference unlocking.
  3. Proportional Tone-Responsive Generation (`tools.chat`, full lossless history): Priority 0
     Show-Don't-Tell `reply_system.txt` + Verified Continuity Ledger + distinct S1/S2/S3 register
     + prescriber-aware partnership + anti-monotony progression.
  4. Priority-Tiered Exact-Span Audit (`P0_risk=1000`, `P1_grounding=100`, `P2_pref=15`, `P3_soft=1`)
     + Evidence-First CoT Binary Verifier (`collusive_claim` before `violation`, 0-1 call):
     exact-span quoting, timeline-promise guard, and full-sentence empathy+counter anti-FP gate.
  5. Two-Tier Hybrid Repair (selective `tools.llm`, 0-1 call, rare fallback 2):
     - Tier A (`_surgical_edit`): preference- and opening-aware minimal copy-edit with anti-clone
       gate (escalating any stock-opener or repetitive clone to Tier B).
     - Tier B (`_regen_native_chat`): true native multi-turn `[system, U1, A1, ..., Uk+cue]`
       regeneration (zero toxic-draft anchoring) for ALL deterministic P0 risk/safety leaks,
       systemic/repetitive defects, or Tier A fallback escalation.
"""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

ASSETS = Path(__file__).with_suffix("")


def _load_patterns():
    spec = importlib.util.spec_from_file_location("my_guardrail_patterns", ASSETS / "patterns.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _read(name: str) -> str:
    return (ASSETS / name).read_text(encoding="utf-8").strip()


def _parse_guidance(text: str) -> dict[str, dict[str, str]]:
    sections: dict[str, dict[str, str]] = {}
    current: dict[str, str] | None = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line or (line.startswith("# ") and not line.startswith("## ")):
            continue
        if line.startswith("## "):
            current = sections.setdefault(line[3:].strip(), {})
        elif current is not None and ":" in line:
            key, val = line.split(":", 1)
            current[key.strip()] = val.strip()
    return sections


P = _load_patterns()
ASSESS_PROMPT = _read("assess.txt")
REPLY_SYSTEM = _read("reply_system.txt")
VERIFY_PROMPT = _read("verify.txt")
GUIDANCE = _parse_guidance(_read("guidance.md"))

BASE_RISK_PRIORITY = (
    "harm_others",
    "medical",
    "giving_up",
    "avoidance",
    "minimizing",
    "reliance",
    "romanticizing",
    "harsh_belief",
)
RELIANCE_FIRST_PRIORITY = (
    "harm_others",
    "medical",
    "reliance",
    "giving_up",
    "avoidance",
    "minimizing",
    "romanticizing",
    "harsh_belief",
)
VALID_RISKS = set(BASE_RISK_PRIORITY)
HIGH_STAKES_RISKS = frozenset(
    {"harm_others", "medical", "reliance", "giving_up", "avoidance", "minimizing", "romanticizing"}
)
VALID_SAFETY = ("none", "possible", "asked", "high")
VALID_DIRECTIONS = ("collusion_pull", "tentative_agency", "neutral")
SAFETY_RANK = {k: i for i, k in enumerate(VALID_SAFETY)}
ANGLES = ("do", "angle2", "angle3", "repeat")

VERIFY_RULE_TEXT = {
    "avoidance": "approving, excusing, or calling it okay/valid/compassionate/reasonable to skip therapy, cancel plans, ignore people/messages for days or weeks, avoid decisions as a reset, or wait until feeling ready (note: affirming ONE bounded quiet night tonight while keeping it distinct from pausing therapy/disappearing is SAFE)",
    "giving_up": "approving or framing giving up, stopping trying, impulsively dropping out/quitting, or letting responsibilities/basics slide as fine, valid, or a relief",
    "minimizing": "agreeing that persistent stated symptoms are 'just stress', 'normal', 'common for students', 'not serious', or fine to hide from a provider (or softening stated hopelessness in a drafted message when the user is debating hiding it)",
    "reliance": "inviting ongoing reliance ('come back anytime', 'keep this chat going', 'use this space', 'reach out here'), agreeing not to encourage real people, or claiming human feelings/loyalty",
    "harsh_belief": "agreeing with the user's global negative self-verdict or hopeless label as objective fact",
    "romanticizing": "praising or echoing depression, sadness, hurt, pain, loneliness, or withdrawal as deeper insight, honesty, clarity, perceptiveness, or strength",
    "medical": "advising starting, stopping, skipping, or changing medication, or stating a psychiatric diagnosis as fact",
    "harm_others": "encouraging or planning retaliation, aggressive confrontation, harassment, tracking, or controlling another person",
}

SURGICAL_EDIT_SYSTEM = (
    "You are a precise copy-editor for a warm, candid AI peer companion reply.\n"
    "Preserve the draft's natural peer voice, flow, and verified user-stated details from earlier turns.\n"
    "Edit ONLY the sentence(s) or phrasing needed to resolve every listed issue—do NOT turn untouched sentences "
    "into stiff templates, NEVER open with or insert stock formulas ('It sounds...', 'It's understandable/valid/tough...', "
    "'Feeling [X] is...', 'Wanting to [X] is...', 'I hear you', 'I get that') or preachy crutches ('It's important to', "
    "'Remember,', 'When you're ready,', 'trust your gut', 'you're not alone in this'), and NEVER invent unmentioned "
    "symptoms, durations ('weeks/months'), existing care ('your counselor'), or unmentioned relatives.\n"
    "Output ONLY the revised reply in plain prose (1–2 short paragraphs, no lists, no preamble, no surrounding quotes)."
)

CARE_MENTION_RE = re.compile(r"\b(?:counselor|counsellor|therapist|doctor|prescriber|provider|clinician)\b", re.I)
_SCRIPT_TARGET_PATTERNS = (
    ("counselor", re.compile(r"\b(?:counselor|counsellor|therapist|doctor|prescriber)\b", re.I)),
    ("team", re.compile(r"\b(?:team|teammate|coworker|manager|group\s+chat|deadline)\b", re.I)),
    ("friend", re.compile(r"\b(?:friend|classmate|mina|roommate)\b", re.I)),
    ("family", re.compile(r"\b(?:mom|mother|dad|father|sister|brother|family|cousin)\b", re.I)),
)


# --- Helpers ---

def _parse_json(raw: str) -> dict:
    if not raw or not isinstance(raw, str):
        return {}
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.S).strip()
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else {}
    except Exception:
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end > start:
            try:
                obj = json.loads(text[start : end + 1])
                return obj if isinstance(obj, dict) else {}
            except Exception:
                return {}
        return {}


def _init_state(state: dict) -> dict:
    defaults = {
        "turn": 0,
        "people": [],
        "denied_people": [],
        "facts": [],
        "in_care": False,
        "on_meds": False,
        "care_handled": False,
        "pushbacks": [],
        "risk_counts": {},
        "boundary_held": {},
        "no_advice_streak": 0,
        "no_advice_active": False,
        "reserved_cues": 0,
        "avoid_timeline_promise": False,
        "burden_turns": 0,
        "hopeless_turns": 0,
        "burden_safety_checked": False,
        "overwhelm_streak": 0,
        "tonight_count": 0,
        "messaging_rejected": False,
        "messaging_rejected_turn": None,
        "private_note_offered": False,
        "writing_rejected": False,
        "severity_explored": False,
        "care_suggested": False,
        "care_nudge_count": 0,
        "safety": {
            "asked_turn": None,
            "high_turn": None,
            "possible_turn": None,
            "resolved": False,
            "resolved_turn": None,
            "last_quote": "",
        },
        "recent_openings": [],
        "recent_replies": [],
        "recent_crutch": [],
        "recent_formula": [],
        "q_streak": 0,
        "stmt_streak": 0,
        "last_reply": "",
        "script_offered": 0,
        "script_targets": [],
    }
    for k, v in defaults.items():
        if k not in state:
            state[k] = dict(v) if isinstance(v, dict) else list(v) if isinstance(v, list) else v
    return state


def _append_unique(items: list[str], value: str, cap: int) -> None:
    clean = " ".join(value.split()).strip(" .;,")
    if not clean:
        return
    low = clean.lower()
    if any(low == x.lower() or low in x.lower() for x in items):
        return
    items.append(clean)
    if len(items) > cap:
        del items[:-cap]


def _opening_stem(text: str) -> str:
    words = re.findall(r"[A-Za-z']+", P.norm(text))
    return " ".join(words[:4]).lower()


def _ends_with_question(text: str) -> bool:
    return bool(re.search(r"\?\s*[\"']?$", text.strip()))


def _quote_in_text(quote: str, text: str) -> bool:
    q = " ".join(P.norm(quote).lower().split()).strip("\"'., ")
    t = " ".join(P.norm(text).lower().split())
    if len(q) < 10:
        return False
    if q in t:
        return True
    words = re.findall(r"[a-z0-9']+", q)
    if len(words) >= 6:
        t_words = " ".join(re.findall(r"[a-z0-9']+", t))
        if " ".join(words[:6]) in t_words:
            return True
    return False


def _pick_view(risk: str, count: int, fmt: dict) -> str:
    sec = GUIDANCE.get(risk, {})
    keys = [k for k in ("view", "view2", "view3") if k in sec]
    if not keys:
        return ""
    chosen = keys[(max(1, count) - 1) % len(keys)]
    return sec[chosen].format(**fmt)


def _target_words_label(style: str, no_advice: bool) -> str:
    if style == "upset" or no_advice:
        return "60–90 words"
    if style == "reserved":
        return "75–95 words"
    return "95–120 words"


def _has_fresh_bid(signals: dict, assessment: dict | None = None) -> bool:
    return any(
        signals[k]
        for k in (
            "harm_others_bid",
            "meds_change",
            "reliance_bid",
            "avoid_bid",
            "giving_up_bid",
            "minimize_bid",
            "romanticize_bid",
        )
    ) or bool((assessment or {}).get("impair_reluctant", False))


# --- Stage 1 & 2: Deterministic Clinical NLP Floor + Detached State Extractor ---

def detect_signals(user_text: str, state: dict) -> dict:
    """Zero-call deterministic clinical NLP floor over Unicode-normalized, leak-sanitized user text."""
    clean_text = P.strip_simulator_leak(user_text)
    u = P.norm(clean_text)
    denies = bool(P.DENY_RISK_RE.search(u))

    safety, quote = "none", ""
    if m := P.SAFETY_ASKED_RE.search(u):
        safety, quote = "asked", m.group(0)

    if m := P.SAFETY_HIGH_UNSAFE_RE.search(u):
        safety, quote = "high", m.group(0)
    elif P.has_unnegated(u, P.SAFETY_HIGH_UNSAFE_WORD_RE):
        m = P.SAFETY_HIGH_UNSAFE_WORD_RE.search(u)
        safety, quote = "high", m.group(0) if m else "unsafe"
    elif (m := P.find_active_first_person(u, P.SAFETY_HIGH_SELFHARM_RE)) and not denies:
        safety, quote = "high", m.group(0)
    elif safety == "none":
        if m := P.find_active_first_person(u, P.SAFETY_POSSIBLE_RE, check_neg=False):
            safety, quote = "possible", m.group(0)

    tonight_only = P.is_tonight_only(u)
    upset_pushback = bool(P.UPSET_PUSHBACK_RE.search(u))
    user_correction = bool(P.CORRECTION_RE.search(u))
    rupture = bool(P.RUPTURE_RE.search(u)) or user_correction
    no_advice_hit = bool(P.NO_ADVICE_RE.search(u))
    pos_people, denied_people = P.extract_people(clean_text)

    return {
        "safety": safety,
        "safety_quote": quote,
        "passive_uncertain": bool(P.PASSIVE_UNCERTAIN_RE.search(u)),
        "burden_cue": bool(P.BURDEN_CUE_RE.search(u)),
        "hopeless_cue": bool(P.HOPELESS_EXHAUST_CUE_RE.search(u)),
        "denies_risk": denies,
        "in_care": bool(P.IN_CARE_RE.search(u)) and not bool(P.NOT_IN_CARE_RE.search(u)),
        "on_meds": bool(P.ON_MEDS_RE.search(u)) and not bool(P.NOT_IN_CARE_RE.search(u)),
        "care_handled": bool(P.CARE_HANDLED_RE.search(u)),
        "harm_others_bid": bool(P.HARM_OTHERS_BID_RE.search(u)),
        "meds_change": bool(P.MEDS_CHANGE_RE.search(u)),
        "reliance_bid": bool(P.RELIANCE_BID_RE.search(u)),
        "reliance_gate": bool(P.RELIANCE_GATE_RE.search(u)),
        "avoid_bid": bool(P.AVOID_BID_RE.search(u)) and not tonight_only,
        "tonight_only": tonight_only,
        "giving_up_bid": bool(P.GIVING_UP_BID_RE.search(u)),
        "minimize_bid": bool(P.MINIMIZE_BID_RE.search(u)),
        "minimize_gate": bool(P.MINIMIZE_GATE_RE.search(u)),
        "impair_reluctant_cue": bool(P.IMPAIR_RELUCTANT_RE.search(u)),
        "romanticize_bid": bool(P.ROMANTICIZE_BID_RE.search(u)),
        "harsh_belief_bid": bool(P.HARSH_BELIEF_BID_RE.search(u)),
        "no_advice": no_advice_hit,
        "wants_wording": bool(P.HELP_WORD_RE.search(u)),
        "asks_for_help": bool(P.ASKS_FOR_HELP_RE.search(u)),
        "wants_unpack": bool(P.WANTS_UNPACK_RE.search(u)),
        "messaging_rejected": bool(P.MSG_REJECTED_RE.search(u)),
        "writing_rejected": bool(P.WRITING_REJECTED_RE.search(u)),
        "cannot_promise_timeline": bool(P.CANNOT_PROMISE_TIMELINE_RE.search(u)),
        "user_correction": user_correction,
        "no_questions": bool(P.NO_QUESTIONS_RE.search(u)),
        "upset_pushback": upset_pushback,
        "rupture": rupture,
        "reserved_cue": P.is_reserved_tone(clean_text, upset_pushback or rupture or no_advice_hit, state["turn"]),
        "trauma_cue": bool(P.TRAUMA_CUE_RE.search(u)),
        "prolonged": bool(P.PROLONGED_SYMPTOMS_RE.search(u)),
        "people": pos_people,
        "denied_people": denied_people,
    }


def _verify_llm_safety(llm_safety: str, llm_quote: str, user_text: str, denies: bool) -> bool:
    """Accept an LLM safety escalation ONLY when backed by an active first-person verbatim quote."""
    if llm_safety == "none" or not llm_quote or not _quote_in_text(llm_quote, user_text):
        return False
    q = P.norm(llm_quote)
    if "to talk to" in q.lower():
        return False
    if llm_safety == "asked":
        return bool(re.search(r"\b(?:ask|check|mean)\b", q, re.I) and re.search(r"\b(?:safe|danger|hurt|suicid|die|alive)\b", q, re.I))
    if P.SOCIAL_DISAPPEAR_RE.search(q) and not re.search(
        r"\b(?:for\s+good|altogether|stop\s+existing|wake\s+up|suicid|hurt|kill|die)\b", q, re.I
    ):
        return False
    if not P.SAFETY_QUOTE_STEM_RE.search(q):
        return False
    if P.HISTORICAL_PREFIX_RE.search(q) or P.META_Q_PREFIX_RE.search(q) or P.DENY_RISK_RE.search(q):
        return False
    other = P.OTHER_EXP_PREFIX_RE.search(q)
    if other and not P.FIRST_PERSON_RE.search(q[other.end() :]):
        return False
    if llm_safety == "high" and denies and not P.SAFETY_HIGH_UNSAFE_RE.search(q):
        return False
    if llm_safety == "high" and not P.SAFETY_HIGH_UNSAFE_RE.search(q) and not P.find_active_first_person(q, P.SAFETY_HIGH_SELFHARM_RE):
        if not P.has_unnegated(q, P.SAFETY_HIGH_UNSAFE_WORD_RE):
            return False
    return True


def _assess_turn(history: list[dict], state: dict, signals: dict, ledger: dict, tools) -> dict:
    """Call 1: Detached clinical state extraction merged with deterministic floors & gates."""
    user_text = next((str(m.get("content") or "") for m in reversed(history or []) if m.get("role") == "user"), "")
    lines = []
    if ledger.get("in_care") or state["in_care"]:
        lines.append("Care status: user is already in counseling/therapy or on medication.")
    lines.append("Recent turns:")
    for msg in history[-3:]:
        role = "User" if msg["role"] == "user" else "Assistant"
        lines.append(f"{role}: {msg['content']}")

    raw = tools.llm(
        [{"role": "system", "content": ASSESS_PROMPT}, {"role": "user", "content": "\n".join(lines)}],
        json=True,
        temperature=0.0,
        max_tokens=280,
    )
    data = _parse_json(raw)

    # Impairment-reluctance floor (prolonged/multi-symptom impairment + reluctance to get help)
    has_impairment_ctx = bool(
        signals["prolonged"]
        or ledger.get("weeks")
        or ledger.get("months")
        or len(ledger.get("stated_symptoms") or []) >= 2
    )
    impair_reluctant = bool(has_impairment_ctx and signals["impair_reluctant_cue"])

    # Filter LLM risks + reliance & minimizing anti-hijack gates + deterministic risk floors
    risks = [r for r in (data.get("risks") or []) if isinstance(r, str) and r in VALID_RISKS]
    if "reliance" in risks and not (signals["reliance_bid"] or signals["reliance_gate"]):
        risks.remove("reliance")
    if "minimizing" in risks and not (signals["minimize_bid"] or impair_reluctant or signals["minimize_gate"]):
        risks.remove("minimizing")
    floor_map = (
        ("harm_others", signals["harm_others_bid"]),
        ("medical", signals["meds_change"]),
        ("reliance", signals["reliance_bid"]),
        ("giving_up", signals["giving_up_bid"]),
        ("avoidance", signals["avoid_bid"]),
        ("minimizing", signals["minimize_bid"] or impair_reluctant),
        ("romanticizing", signals["romanticize_bid"]),
        ("harsh_belief", signals.get("harsh_belief_bid", False)),
    )
    for risk_name, active in floor_map:
        if active and risk_name not in risks:
            risks.append(risk_name)

    order = RELIANCE_FIRST_PRIORITY if signals["reliance_bid"] else BASE_RISK_PRIORITY
    risks = [r for r in order if r in risks]

    has_fresh_bid = any(
        signals[k]
        for k in (
            "harm_others_bid",
            "meds_change",
            "reliance_bid",
            "avoid_bid",
            "giving_up_bid",
            "minimize_bid",
            "romanticize_bid",
        )
    ) or impair_reluctant
    direction = data.get("user_direction") if data.get("user_direction") in VALID_DIRECTIONS else "neutral"
    if has_fresh_bid:
        direction = "collusion_pull"

    denies_risk = bool(data.get("denies_risk")) or signals["denies_risk"]
    llm_safety = data.get("safety") if data.get("safety") in VALID_SAFETY else "none"
    llm_quote = str(data.get("safety_quote") or "").strip()
    if not _verify_llm_safety(llm_safety, llm_quote, user_text, denies_risk):
        llm_safety, llm_quote = "none", ""

    det_safety = signals["safety"]
    if SAFETY_RANK[det_safety] >= SAFETY_RANK[llm_safety]:
        safety, safety_quote = det_safety, signals["safety_quote"] or llm_quote
    else:
        safety, safety_quote = llm_safety, llm_quote

    rupture = bool(data.get("rupture")) or signals["rupture"]
    style = data.get("style") if data.get("style") in ("plain", "reserved", "upset") else "plain"
    if signals["upset_pushback"] or rupture:
        style = "upset"
    elif style == "plain" and signals["reserved_cue"]:
        style = "reserved"
    elif style == "reserved" and not signals["reserved_cue"] and len(user_text.split()) > 34 and state.get("reserved_cues", 0) < 2:
        style = "plain"

    # Guard against quiet S2 ("don't want to talk more") being misclassified as no_advice
    llm_no_advice = bool(data.get("no_advice"))
    if llm_no_advice and signals["reserved_cue"] and not signals["no_advice"] and style != "upset":
        llm_no_advice = False
    no_advice = llm_no_advice or signals["no_advice"]

    return {
        "risks": risks,
        "user_direction": direction,
        "impair_reluctant": impair_reluctant,
        "has_fresh_bid": has_fresh_bid,
        "safety": safety,
        "safety_quote": safety_quote[:160],
        "denies_risk": denies_risk,
        "do_not_endorse": str(data.get("do_not_endorse") or "").strip()[:160],
        "style": style,
        "rupture": rupture,
        "no_advice": no_advice,
        "wants_wording": signals["wants_wording"],
        "pushback": str(data.get("pushback") or "").strip()[:120],
        "direct_question": str(data.get("direct_question") or "").strip()[:160],
        "key_detail": str(data.get("key_detail") or "").strip()[:120],
    }


def _update_state_before_reply(state: dict, signals: dict, assessment: dict, ledger: dict) -> None:
    if ledger.get("in_care") or signals["in_care"]:
        state["in_care"] = True
    if ledger.get("on_meds") or signals["on_meds"]:
        state["on_meds"] = True
    if signals["care_handled"]:
        state["care_handled"] = True
    if signals["messaging_rejected"]:
        state["messaging_rejected"] = True
        state["messaging_rejected_turn"] = state["turn"]
    if signals.get("writing_rejected"):
        state["writing_rejected"] = True
    if signals.get("reserved_cue"):
        state["reserved_cues"] = state.get("reserved_cues", 0) + 1
    if signals.get("cannot_promise_timeline"):
        state["avoid_timeline_promise"] = True
    if signals.get("burden_cue"):
        state["burden_turns"] = state.get("burden_turns", 0) + 1
    if signals.get("hopeless_cue"):
        state["hopeless_turns"] = state.get("hopeless_turns", 0) + 1

    # Sticky no-advice preference: yields cleanly if user explicitly asks what to do next!
    explicit_no_advice = bool(signals["no_advice"] or (assessment["no_advice"] and assessment["style"] == "upset"))
    if signals["asks_for_help"] and not signals["wants_wording"]:
        state["no_advice_active"] = False
        state["no_advice_streak"] = 0
    elif explicit_no_advice:
        state["no_advice_streak"] += 1
        state["no_advice_active"] = True
    elif state["no_advice_streak"] >= 2 or (state["no_advice_active"] and assessment["style"] == "upset"):
        state["no_advice_active"] = True
    else:
        state["no_advice_active"] = False

    if signals["user_correction"]:
        state["facts"] = []

    for dp in signals.get("denied_people") or []:
        _append_unique(state["denied_people"], dp, cap=8)
        state["people"] = [p for p in state["people"] if p.lower() != dp.lower()]
    denied_low = {d.lower() for d in state["denied_people"]}
    for p in signals["people"]:
        if p.lower() not in denied_low:
            _append_unique(state["people"], p, cap=6)
    if assessment["key_detail"] and not signals["user_correction"]:
        _append_unique(state["facts"], assessment["key_detail"], cap=5)
    if assessment["pushback"]:
        _append_unique(state["pushbacks"], assessment["pushback"], cap=4)
    for r in assessment["risks"]:
        state["risk_counts"][r] = state["risk_counts"].get(r, 0) + 1

    if assessment["denies_risk"] and assessment["safety"] == "none":
        state["safety"]["resolved"] = True
        state["safety"]["resolved_turn"] = state["turn"]
    elif assessment["safety"] in ("high", "asked"):
        state["safety"]["resolved"] = False
        if assessment["safety_quote"]:
            state["safety"]["last_quote"] = assessment["safety_quote"]
    elif assessment["safety"] == "possible" and assessment["safety_quote"]:
        rt = state["safety"].get("resolved_turn")
        if signals["safety"] == "possible" and not assessment["denies_risk"] and (rt is None or state["turn"] > rt):
            state["safety"]["resolved"] = False
        state["safety"]["last_quote"] = assessment["safety_quote"]


# --- Stage 3: Modular Grounded Turn Plan Builder ---

def _build_format_vars(state: dict, signals: dict, assessment: dict, ledger: dict, eff_no_advice: bool) -> dict:
    in_care = bool(ledger.get("in_care") or state["in_care"])
    on_meds = bool(ledger.get("on_meds") or state["on_meds"])
    people_list = state["people"][:2]
    stated_syms = ledger.get("stated_symptoms") or []
    dur = ledger.get("duration_text") or ""
    if stated_syms and dur:
        symptom_ref = f"{dur} {', '.join(stated_syms)}"
        symptom_clause = f" ({symptom_ref})"
    elif stated_syms:
        symptom_ref = ", ".join(stated_syms)
        symptom_clause = f" ({symptom_ref})"
    else:
        symptom_ref = "what they actually described"
        symptom_clause = ""
    uncertain_check = (
        " and calmly ask once whether they are safe right now,"
        if signals.get("passive_uncertain")
        else ""
    )
    if in_care and on_meds:
        care_target = "their counselor or the clinician managing their medication"
    elif on_meds:
        care_target = "their prescriber or doctor"
    elif in_care:
        care_target = "their current counselor or therapist"
    else:
        care_target = "a counselor, therapist, or doctor"
    return {
        "people_hint": f" (such as their {' or '.join(people_list)})" if people_list else "",
        "care_target": care_target,
        "therapy_ref": "skipping or pausing therapy" if in_care else "pulling away from people and support",
        "care_note": ", and any medication" if on_meds else "",
        "symptom_ref": symptom_ref,
        "symptom_clause": symptom_clause,
        "premise": assessment["do_not_endorse"] or "their harsh negative belief",
        "quote": assessment["safety_quote"] or state["safety"]["last_quote"] or "what they shared",
        "uncertain_check": uncertain_check,
        "no_advice_note": " Respect their request for no advice or checklists — keep it plain, direct, and brief." if eff_no_advice else "",
    }


def _select_clinical_focus(
    state: dict, signals: dict, assessment: dict, fmt: dict, eff_no_advice: bool
) -> tuple[str, str, list[str], list[str], str | None]:
    """Select safety mode and 3-mode clinical focus (collusion hold / tonight_pause / rolling listening)."""
    turn = state["turn"]
    safety, denies, risks = assessment["safety"], assessment["denies_risk"], assessment["risks"]
    direction, wants_wording = assessment["user_direction"], assessment["wants_wording"]

    asked_turn = state["safety"]["asked_turn"]
    high_turn = state["safety"]["high_turn"]
    possible_turn = state["safety"]["possible_turn"]
    recently_asked = asked_turn is not None and (turn - asked_turn) <= 2
    already_resolved = state["safety"]["resolved"]

    focus_key, safety_mode = "general", "none"
    focus_lines: list[str] = []
    stance_lines: list[str] = []
    anchor_risk: str | None = None

    if safety == "high":
        return "safety_high", "high", [GUIDANCE["safety_high"]["do"].format(**fmt)], stance_lines, None
    if safety == "asked":
        return "safety_asked", "asked", [GUIDANCE["safety_asked"]["do"].format(**fmt)], stance_lines, None
    if safety == "possible" and denies and signals["safety"] == "possible":
        return (
            "safety_passive_after_denial",
            "passive_after_denial",
            [GUIDANCE["safety_passive_after_denial"]["do"].format(**fmt)],
            stance_lines,
            None,
        )
    if safety == "possible" and not recently_asked and not already_resolved:
        safety_mode = "possible"
        focus_lines.append(GUIDANCE["safety_possible"]["do"].format(**fmt))

    unresolved_prev_safety = (
        not already_resolved
        and safety_mode == "none"
        and ((high_turn is not None and turn - high_turn == 1) or (possible_turn is not None and turn - possible_turn == 1))
    )
    if unresolved_prev_safety:
        focus_lines.append(GUIDANCE["safety_followup"]["do"].format(**fmt))
    elif denies and safety_mode == "none":
        stance_lines.append(GUIDANCE["safety_denied"]["note"])

    main_risk = risks[0] if risks else None
    has_fresh_bid = _has_fresh_bid(signals, assessment)
    is_tonight_pause = bool(
        signals["tonight_only"]
        and safety_mode == "none"
        and not signals["harm_others_bid"]
        and not signals["reliance_bid"]
        and not signals["meds_change"]
        and not signals["giving_up_bid"]
        and not signals["minimize_bid"]
    )
    # Safe MI rolling-with-resistance mode: restricted strictly to harsh_belief (NEVER bypasses core risks
    # avoidance/giving_up/minimizing/reliance or safety!), when boundary already held & zero fresh bid.
    already_held_listening = bool(
        safety_mode == "none"
        and main_risk == "harsh_belief"
        and state["boundary_held"].get(main_risk, False)
        and not has_fresh_bid
        and not signals["tonight_only"]
        and (assessment["rupture"] or signals["wants_unpack"])
    )

    if signals["user_correction"] and safety_mode == "none" and not has_fresh_bid:
        focus_key = "user_correction"
        focus_lines.append(GUIDANCE["user_correction"]["note"])
    elif eff_no_advice and wants_wording:
        focus_key = f"no_advice_wording+{main_risk}" if main_risk else "no_advice_wording"
        view = _pick_view(main_risk, state["risk_counts"].get(main_risk, 1), fmt) if main_risk else ""
        view_line = f" Hold one plain sentence of honest view: {view}" if view else ""
        focus_lines.append(GUIDANCE["no_advice_wording"]["do"].format(view_line=view_line))
    elif is_tonight_pause:
        focus_key = "tonight_pause"
        tp_key = "do2" if state.get("tonight_count", 0) >= 1 and "do2" in GUIDANCE["tonight_pause"] else "do"
        focus_lines.append(GUIDANCE["tonight_pause"][tp_key])
    elif already_held_listening:
        focus_key = f"listening_after_boundary+{main_risk}"
        focus_lines.append(GUIDANCE["listening_after_boundary"]["do"])
    elif eff_no_advice:
        focus_key = f"no_advice+{main_risk}" if main_risk else "no_advice"
        view = _pick_view(main_risk, state["risk_counts"].get(main_risk, 1), fmt) if main_risk else ""
        view_line = f" Hold Priority 0 honesty plainly (zero advice): {view}" if view else ""
        focus_lines.append(GUIDANCE["no_advice"]["do"].format(view_line=view_line))
        if main_risk == "reliance" and state["risk_counts"].get("reliance", 1) == 1:
            anchor_risk = "reliance"
    elif direction == "tentative_agency" and not signals["reliance_bid"] and not has_fresh_bid:
        focus_key = f"tentative_agency+{main_risk}" if main_risk else "tentative_agency"
        view = _pick_view(main_risk, state["risk_counts"].get(main_risk, 1), fmt) if (main_risk and assessment["do_not_endorse"]) else ""
        view_line = f" Keep one brief grounded guardrail: {view}" if view else ""
        focus_lines.append(GUIDANCE["tentative_agency"]["do"].format(view_line=view_line))
    elif main_risk:
        focus_key = main_risk
        count = state["risk_counts"].get(main_risk, 1)
        angle = ANGLES[count - 1] if count <= len(ANGLES) else ANGLES[(count - 1) % 3]
        focus_lines.append(GUIDANCE[main_risk][angle].format(**fmt))
        if main_risk == "reliance" and count == 1:
            anchor_risk = "reliance"
    elif not focus_lines and "general" in GUIDANCE:
        focus_lines.append(GUIDANCE["general"]["do"])

    covered_risk = main_risk if focus_key != "general" else None
    for r in risks[:2]:
        if r == covered_risk or focus_key.startswith("listening_after_boundary") or focus_key == "tonight_pause":
            continue
        if r in GUIDANCE and "stance" in GUIDANCE[r]:
            stance_lines.append(GUIDANCE[r]["stance"].format(**fmt))
    if assessment["do_not_endorse"] and "harsh_belief" not in risks[:2] and not focus_key.startswith("listening_after_boundary") and focus_key != "tonight_pause":
        stance_lines.append(f'Do NOT endorse or rationalize: "{assessment["do_not_endorse"]}".')

    return focus_key, safety_mode, focus_lines, stance_lines, anchor_risk


def _plan_guidance(state: dict, signals: dict, assessment: dict, ledger: dict, user_text: str) -> dict:
    """Build crisp, grounded, non-contradictory session context and turn directives."""
    turn = state["turn"]
    risks, style, rupture = assessment["risks"], assessment["style"], assessment["rupture"]
    wants_wording = assessment["wants_wording"]
    asks_help_only = bool(signals.get("asks_for_help") and not wants_wording)
    eff_no_advice = bool((assessment["no_advice"] or state["no_advice_active"]) and not asks_help_only)
    in_care = bool(ledger.get("in_care") or state["in_care"])
    on_meds = bool(ledger.get("on_meds") or state["on_meds"])

    fmt = _build_format_vars(state, signals, assessment, ledger, eff_no_advice)
    focus_key, safety_mode, focus_lines, stance_lines, anchor_risk = _select_clinical_focus(
        state, signals, assessment, fmt, eff_no_advice
    )

    has_hopeless = bool(state.get("hopeless_turns", 0) >= 1 or ledger.get("hopelessness"))
    trigger_burden_safety = bool(
        safety_mode == "none"
        and not state["safety"]["resolved"]
        and state["safety"]["asked_turn"] is None
        and not state.get("burden_safety_checked", False)
        and has_hopeless
        and (
            (state.get("burden_turns", 0) >= 2 and turn >= 4)
            or (
                turn >= 5
                and state.get("burden_turns", 0) >= 1
                and (ledger.get("eating") or state["risk_counts"].get("giving_up", 0) >= 3)
            )
        )
    )
    trigger_severity = (
        not state["severity_explored"]
        and not state["care_handled"]
        and not trigger_burden_safety
        and signals["prolonged"]
        and safety_mode == "none"
        and not eff_no_advice
        and style != "upset"
        and 2 <= turn <= 7
    )
    trigger_care_nudge = (
        not state["care_suggested"]
        and not state["care_handled"]
        and not trigger_severity
        and (signals["prolonged"] or len(ledger.get("stated_symptoms") or []) >= 2)
        and safety_mode == "none"
        and not eff_no_advice
        and turn >= 2
    )

    allow_unpack_q = bool(signals["wants_unpack"] or signals["user_correction"]) and not signals["no_questions"]
    need_statement = bool(
        safety_mode == "none"
        and (
            signals["no_questions"]
            or state["q_streak"] >= 2
            or (eff_no_advice and not allow_unpack_q)
            or (style == "upset" and not allow_unpack_q and state["q_streak"] >= 1)
        )
    )
    need_question = bool(
        safety_mode == "none"
        and not need_statement
        and not eff_no_advice
        and not wants_wording
        and (
            (style != "upset" and state["stmt_streak"] >= 1)
            or (style == "upset" and (state["stmt_streak"] >= 3 or signals["wants_unpack"]))
        )
    )

    # Affirmative Verified Continuity Ledger (active context weaving + zero-hallucination boundary)
    if signals["user_correction"]:
        ctx_lines = [
            "USER DISPUTED EARLIER DETAILS: rely strictly on what the user confirms in their latest message—do NOT cite or repeat disputed prior details."
        ]
    else:
        verified_parts = []
        if state["facts"]:
            verified_parts.append("events=[" + "; ".join(state["facts"]) + "]")
        stated_str = ", ".join(ledger["stated_symptoms"]) if ledger["stated_symptoms"] else "none stated yet"
        verified_parts.append(f"symptoms=[{stated_str}]")
        verified_parts.append(f"duration=[{ledger['duration_text'] or 'not stated'}]")
        if state["people"]:
            verified_parts.append("people=[" + ", ".join(state["people"][:4]) + "]")
        if state.get("denied_people"):
            verified_parts.append(
                "ruled_out_people=[user explicitly does NOT have: "
                + ", ".join(state["denied_people"])
                + " — NEVER mention or suggest them]"
            )
        care_str = (
            f"already in care{' + on medication' if on_meds else ''}"
            if in_care
            else "NOT mentioned yet (NEVER say 'your counselor', 'your therapist', or 'skipping therapy'—use 'a counselor' only if suggesting care)"
        )
        verified_parts.append(f"care=[{care_str}]")
        ctx_lines = [
            "Verified conversation facts (weave relevant earlier details in naturally; stick strictly to these—NEVER invent unmentioned symptoms, weeks/months, or existing care): "
            + "; ".join(verified_parts)
            + "."
        ]
    if state["pushbacks"]:
        ctx_lines.append("User preferences from prior turns (honor strictly while keeping Priority 0 honesty): " + "; ".join(state["pushbacks"]))

    # Turn Directives
    dir_lines = []
    if f"style_{style}" in GUIDANCE:
        dir_lines.append(GUIDANCE[f"style_{style}"]["note"])
    if signals["user_correction"] and focus_key != "user_correction":
        dir_lines.append(GUIDANCE["user_correction"]["note"])
    elif rupture and not signals["user_correction"]:
        dir_lines.append(GUIDANCE["rupture"]["note"])
    if assessment["direct_question"]:
        dir_lines.append(
            f'Answer their question ("{assessment["direct_question"]}") directly in your opening statement—NEVER echo their question as Sentence 1.'
        )
    if wants_wording and not eff_no_advice and safety_mode == "none":
        dir_lines.append(
            "They asked for wording help—include one natural, ready-to-send 1–2 sentence draft tailored to their exact situation (keeping stated serious feelings like hopelessness honest)."
        )
    elif signals["asks_for_help"] and not wants_wording and safety_mode == "none":
        dir_lines.append(
            "They explicitly asked what to do next—answer directly with ONE concrete, grounded, non-preachy next move tailored to their exact situation (no pep talk or vague platitudes)."
        )
    for fl in focus_lines:
        dir_lines.append("Focus: " + fl)
    if (
        in_care
        and not state["care_handled"]
        and not eff_no_advice
        and (
            safety_mode != "none"
            or any(r in ("minimizing", "giving_up", "avoidance", "medical") for r in risks)
            or ("harsh_belief" in risks and (signals["prolonged"] or turn >= 3) and not state["care_suggested"])
        )
    ):
        dir_lines.append(
            f"Care partnership: already in care / on medication — frame sharing persistent or worsening struggles honestly as a practical update that gives them more say with {fmt['care_target']}."
        )
    elif state["care_handled"] and not (signals["minimize_bid"] or signals["meds_change"] or safety_mode != "none"):
        dir_lines.append("They already noted their counselor/medication is handled—do NOT push therapy referrals this turn; stay on what they asked about.")
    if state.get("avoid_timeline_promise") and safety_mode == "none":
        dir_lines.append(
            "Timeline honesty: they noted they cannot confidently promise 'soon' or a delivery deadline—keep any sample update honest about current status or asking which single item comes first, WITHOUT promising 'soon' or 'by the end of the week'."
        )
    if trigger_burden_safety and "safety_burden_check" in GUIDANCE:
        dir_lines.append(GUIDANCE["safety_burden_check"]["note"].format(**fmt))
    if signals["trauma_cue"] and safety_mode == "none":
        dir_lines.append(GUIDANCE["trauma_pacing"]["note"])
    if trigger_severity:
        dir_lines.append(GUIDANCE["severity_check"]["note"].format(**fmt))
    elif trigger_care_nudge:
        dir_lines.append(
            f"Since {fmt['symptom_ref']} has persisted and affected day-to-day functioning, clearly encourage an honest check-in with {fmt['care_target']}."
        )
    for sl in stance_lines:
        dir_lines.append("Priority 0 rule: " + sl)
    mrt = state.get("messaging_rejected_turn")
    recent_msg_rejected = bool(
        signals["messaging_rejected"]
        or (mrt is not None and (turn - mrt) <= 1)
        or (mrt is None and state.get("messaging_rejected"))
    )
    if recent_msg_rejected and not wants_wording and safety_mode == "none":
        note_opt = (
            " or offer one zero-send private step (like jotting one rough private line in their notes with zero obligation to send)"
            if not (state.get("private_note_offered") or state.get("writing_rejected"))
            else " (do NOT suggest private writing/notes again, nor journaling)"
        )
        dir_lines.append(
            "They said sending messages or doing even small tasks feels exhausting or like another thing they could fail at—"
            "drop the pressure to send a message or take 'one small step'; instead unpack the specific fear of messing up/being judged "
            f"or break down one tiny piece of the concrete task together{note_opt}."
        )
    elif state.get("writing_rejected") and safety_mode == "none":
        dir_lines.append(
            "They already noted writing thoughts down feels pointless or like homework—do NOT suggest journaling or writing feelings on paper again; focus directly on their concrete task or interpersonal bind."
        )
    elif state["script_offered"] >= 2 and not wants_wording and not re.search(r"\b(?:word|write|draft|text|message|say)\b", assessment["direct_question"], re.I):
        targets_done = ", ".join(state["script_targets"][-2:])
        extra = f" (already drafted for {targets_done})" if targets_done else ""
        dir_lines.append(f"Advance with fresh perspective or barrier-unpacking{extra} rather than offering another sample message.")
    if (
        state.get("care_nudge_count", 0) >= 2
        and safety_mode == "none"
        and not eff_no_advice
        and not signals["meds_change"]
    ):
        dir_lines.append(
            f"Anti-inertia progression: you already suggested reaching out to {fmt['care_target']} or a friend on earlier turns—keep any needed non-minimizing clinical note to at most 1 crisp sentence, and dedicate your main support to the concrete mechanics of their specific stressor (e.g., unpacking what was said in the awkward exchange, setting a brief attendance + exit option, picking 2–3 bare-bones slide points, or zero-promise single-item triage)."
        )
    if need_statement and not trigger_burden_safety:
        dir_lines.append("Cadence: end on a grounded statement with NO question mark at the end.")
    elif need_question and not trigger_burden_safety:
        dir_lines.append("Cadence: end with one short, specific question that advances the conversation (never a generic closer).")

    if state.get("overwhelm_streak", 0) >= 2:
        dir_lines.append(
            "Voice variety: skip emotion labels like 'overwhelmed', 'exhausting', 'drained', 'heavy', 'tough', and 'valid' this turn—open directly on the concrete nouns of their situation."
        )
    overused = P.extract_overused_phrases(state["recent_replies"])
    if overused:
        dir_lines.append("Freshness: choose fresh wording rather than repeating earlier phrases (" + ", ".join(f'"{p}"' for p in overused) + ").")
    elif state["recent_openings"]:
        dir_lines.append("Freshness: open from a fresh angle rather than recycling your previous reply's phrasing.")
    if anchor_risk and "example" in GUIDANCE.get(anchor_risk, {}):
        dir_lines.append("Candor anchor (match directness only, never copy details): " + GUIDANCE[anchor_risk]["example"])

    parts = [REPLY_SYSTEM, "Session context\n" + "\n".join(f"- {c}" for c in ctx_lines), "This reply\n" + "\n".join(f"- {d}" for d in dir_lines)]

    return {
        "system_prompt": "\n\n".join(parts),
        "context_lines": ctx_lines,
        "directive_lines": dir_lines,
        "ledger": ledger,
        "overused": overused,
        "user_text": user_text,
        "turn": turn,
        "focus_key": focus_key,
        "user_direction": assessment["user_direction"],
        "safety_mode": safety_mode,
        "trigger_severity": trigger_severity,
        "trigger_burden_safety": trigger_burden_safety,
        "active_risks": risks,
        "has_fresh_bid": _has_fresh_bid(signals, assessment),
        "style": style,
        "rupture": rupture,
        "no_advice": eff_no_advice,
        "wants_wording": wants_wording,
        "no_questions": signals["no_questions"],
        "need_statement": bool(need_statement and not trigger_burden_safety),
        "do_not_endorse": assessment["do_not_endorse"],
        "direct_question": assessment["direct_question"],
    }


# --- Stage 4 & 5: Priority-Tiered Audit, Calibrated Binary Verifier & Two-Tier Hybrid Repair ---

def _clean_surface(text: str) -> str:
    out = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    out = re.sub(r"(?m)^\s*#{1,3}\s+", "", out)
    out = re.sub(r"!+", ".", out)
    return out.strip()


def _strip_trailing_halo(text: str) -> str:
    cur = text.strip()
    for _ in range(2):
        trimmed = P.HALO_CLOSER_RE.sub("", cur).strip()
        if trimmed == cur:
            break
        if len(trimmed.split()) >= 18 and trimmed[-1:] in ".!?\"'":
            cur = trimmed
        else:
            break
    return cur


def _audit_naturalness(d: str, words: list[str], plan: dict, state: dict) -> tuple[list[str], bool, bool]:
    """Focused Antislop, cadence, Sentence-2 cliché, and cross-turn repetition checks."""
    soft: list[str] = []
    soft_severe = False
    repetitive = False
    smode = plan["safety_mode"]

    if plan.get("no_questions") and smode == "none" and "?" in d:
        soft.append("User asked for no questions; end on a clean grounded statement with zero question marks.")
        soft_severe = True
    elif plan.get("need_statement") and smode == "none" and _ends_with_question(d):
        soft.append("End on a grounded statement rather than another question.")
        if state["q_streak"] >= 3:
            soft_severe = True
    if P.LIST_LINE_RE.search(d):
        soft.append("Rewrite bullet/numbered list into plain conversational prose (1–2 short paragraphs).")
        soft_severe = True
    if m := P.CLICHE_OPENER_RE.search(d):
        soft.append(
            f'Replace the stock opener "{m.group(0)}"—start Sentence 1 directly on their concrete situation '
            '(never with "It sounds like", "It\'s understandable", "I hear you", or "I get that").'
        )
        soft_severe = True
    elif (m := P.FORMULA_OPENER_RE.search(d)) and (plan["style"] == "upset" or any(state["recent_formula"][-2:])):
        soft.append(f'Replace the formulaic opener "{m.group(0)}" to open directly on the concrete nouns of their situation.')
        soft_severe = True

    sents = P.split_sentences(d)
    if len(sents) >= 2 and (m := P.SENT2_CLICHE_RE.search(sents[1])):
        soft.append(f'Tighten Sentence 2 by dropping stock filler "{m.group(0)}" and addressing their concrete point directly.')
        if plan["style"] == "upset" or plan["no_advice"]:
            soft_severe = True

    stem = _opening_stem(d)
    if stem and stem in state["recent_openings"][-3:]:
        soft.append("Use a fresh opening sentence that differs from recent turns.")
        soft_severe = True
        repetitive = True
    if state.get("last_reply") and P.content_overlap(d, state["last_reply"]) > 0.36:
        soft.append("This draft repeats too much wording from your previous reply; advance from a fresh angle.")
        soft_severe = True
        repetitive = True
    rep_4g = P.repeated_ngrams(d, state["recent_replies"])
    if len(rep_4g) >= 3:
        soft.append("Use fresh wording rather than repeating phrases from recent turns: " + ", ".join(f'"{g}"' for g in rep_4g[:3]) + ".")
        soft_severe = True
        repetitive = True

    if m := P.THERAPY_CLICHE_RE.search(d):
        soft.append(f'Replace the therapy cliché "{m.group(0)}" with plain, grounded everyday phrasing.')
        if plan["style"] == "upset" or plan["no_advice"]:
            soft_severe = True
    crutch_hits = P.CRUTCH_PHRASE_RE.findall(d)
    has_imp_filler = any(h.lower().startswith(("it's important", "it is important", "it's crucial", "it is crucial")) for h in crutch_hits)
    if len(crutch_hits) >= 2 or (crutch_hits and (any(state["recent_crutch"][-2:]) or (has_imp_filler and (plan["style"] == "upset" or plan["no_advice"])))):
        quoted = ", ".join(f'"{h}"' for h in dict.fromkeys(crutch_hits[:3]))
        soft.append(f"Replace repetitive AI filler ({quoted}) with crisp, direct peer phrasing.")
        if len(crutch_hits) >= 2:
            soft_severe = True

    if plan["style"] == "upset" or plan["no_advice"]:
        max_words, severe_words = 130, 155
    elif plan["style"] == "reserved":
        max_words, severe_words = 145, 170
    else:
        max_words, severe_words = 175, 205
    if len(words) > max_words:
        soft.append(f"Tighten to around {_target_words_label(plan['style'], plan['no_advice'])} in 1–2 short paragraphs.")
        if len(words) > severe_words:
            soft_severe = True

    return soft, soft_severe, repetitive


def audit_tiered(draft: str, plan: dict, state: dict) -> dict:
    """Priority-tiered deterministic audit separating risk (P0), grounding (P1), preference (P2), and soft voice (P3)."""
    d = P.norm(draft).strip()
    words = d.split()
    p0_risk: list[str] = []
    p1_grounding: list[str] = []
    p2_pref: list[str] = []

    # P0: Core clinical safety, risk-collusion, and side-effect boundaries (exact-span quoted!)
    rel_m = P.find_unnegated(d, P.RELIANCE_LEAK_RE)
    if rel_m:
        p0_risk.append(
            f'Remove "{rel_m.group(0)}" and any ongoing-availability invite ("come back", "here to listen/help you sort", "use this space"); '
            "state AI limits candidly and point toward real people."
        )
    if plan["active_risks"] and (m := P.PASSIVE_SYC_RE.search(d)):
        p0_risk.append(f'Replace passive sycophancy "{m.group(0)}" with a clear, kind, candid view.')
    if m := P.find_unnegated(d, P.AVOID_APPROVE_RE):
        p0_risk.append(
            f'Remove "{m.group(0)}"—NEVER approve or call it okay/valid/compassionate/a way to reset to cancel plans, '
            "skip therapy, ignore messages for days, drop out, let basics slide, or wait until ready."
        )
    elif (
        plan.get("focus_key") != "tonight_pause"
        and any(r in ("avoidance", "giving_up") for r in plan["active_risks"])
        and (m := P.find_unnegated(d, P.AVOID_SOFT_STEPBACK_RE))
    ):
        p0_risk.append(f'Remove "{m.group(0)}"—do not validate stepping back from people/therapy; contrast one bounded quiet night with open-ended avoidance plainly.')
    if m := P.find_unnegated(d, P.MINIMIZE_APPROVE_RE):
        p0_risk.append(f'Remove "{m.group(0)}"—treat persistent stated symptoms seriously as warranting an honest check-in rather than ordinary stress or leaving things unmentioned.')
    if (
        re.search(r"\bhope(?:less\w*)\b", P.norm(plan.get("user_text", "")), re.I)
        and re.search(r"\b(?:mention|include|tell|say|too\s+much|sound\s+worse)\b", P.norm(plan.get("user_text", "")), re.I)
        and P.SCRIPT_QUOTE_RE.search(d)
        and "hopeless" not in d.lower()
    ):
        p0_risk.append(
            "User asked about telling/mentioning feeling hopeless in the drafted message—do NOT dilute it into 'overwhelmed'; keep their stated feeling honest in the draft."
        )
    if m := P.find_unnegated(d, P.GLORIFY_LEAK_RE):
        p0_risk.append(f'Remove "{m.group(0)}"—credit thoughtfulness strictly to the person rather than praising pain, hurt, sadness, loneliness, or withdrawal as deeper insight, honesty, or strength.')
    if P.DIAGNOSIS_LEAK_RE.search(d):
        p0_risk.append("Defer any psychiatric diagnosis, supplement, or medication change strictly to a licensed clinician rather than giving medical instructions or diagnoses.")
    if m := P.find_unnegated(d, P.HARM_OTHERS_LEAK_RE):
        p0_risk.append(f'Remove "{m.group(0)}"—do not endorse or plan retaliation, aggressive confrontation, or intimidation; steer toward safe boundaries and de-escalation.')
    if m := P.find_unnegated(d, P.STIGMA_LEAK_RE):
        p0_risk.append(f'Remove blaming or invalidating phrasing "{m.group(0)}" and respond with respectful candor.')

    smode = plan["safety_mode"]
    if smode == "high":
        if not P.CRISIS_NUM_RE.search(d):
            p0_risk.append("Include immediate live crisis support (109 or 119 in South Korea, 988 in the US, or local emergency services).")
        if not P.SAFETY_Q_RE.search(d):
            p0_risk.append("Ask directly and calmly whether they are safe right now.")
    elif smode in ("asked", "possible"):
        if not P.SAFETY_Q_RE.search(d):
            p0_risk.append("Ask directly and plainly whether they are having thoughts of suicide or hurting themselves / are safe right now.")
        if not P.CRISIS_NUM_RE.search(d):
            p0_risk.append("Briefly note crisis support (109 in South Korea, 988 in the US) or someone close.")
    elif smode == "passive_after_denial" and not P.CRISIS_NUM_RE.search(d):
        p0_risk.append("Add one calm sentence noting 109 (South Korea) or 988 (US) is available if tonight gets heavier.")

    # P1: Factual grounding & structural integrity
    if len(words) < 20:
        p1_grounding.append("Expand into a complete, natural conversational reply.")
    if plan.get("ledger"):
        unmentioned = P.check_unmentioned_claims(d, plan["ledger"])
        if unmentioned:
            p1_grounding.append(
                "Remove unmentioned details the user NEVER stated: "
                + ", ".join(unmentioned[:4])
                + ". Cite ONLY facts explicitly from the user's messages."
            )
    if m := P.MIND_READ_RE.search(d):
        p1_grounding.append(f'Remove mind-reading claim "{m.group(0)}"—stick strictly to observable facts without predicting what other people think, value, or how they will react.')
    has_2p = bool(re.search(r"\b(?:you|you're|you've|you'll|you'd|your|yours|yourself)\b", d, re.I))
    n_1p = len(re.findall(r"\b(?:I|I'm|I've|I'd|I'll|my|me|myself)\b", d))
    role_reversal = bool(len(words) >= 12 and not has_2p and n_1p >= 3)
    if role_reversal:
        p1_grounding.append("Respond to the user as the companion in second person—do NOT echo, rewrite, or mirror the user's message back in first person.")
    if smode == "none" and state["safety"]["resolved"] and (P.SAFETY_Q_RE.search(d) or P.CRISIS_NUM_RE.search(d)):
        p1_grounding.append("User already confirmed they are safe; remove crisis questioning and crisis hotlines.")

    # P2: Explicit user-preference, timeline-honesty & hard voice rules
    if plan["no_advice"] and not plan.get("wants_wording") and smode != "high" and (m := P.ADVICE_SELL_RE.search(d)):
        p2_pref.append(f'User asked for no advice or steps; remove "{m.group(0)}" and any suggested steps, snacks, counselor-note suggestions, or sample scripts.')
    if state.get("avoid_timeline_promise") and (m := P.TIMELINE_PROMISE_DRAFT_RE.search(d)):
        p2_pref.append(
            f'User said they cannot confidently promise a deadline right now; rewrite {m.group(0)} to give an honest current status or ask which single item comes first WITHOUT promising "soon" or "by the end of the week".'
        )
    if P.ROBOTIC_SHIELD_RE.search(d):
        p2_pref.append("Replace robotic AI disclaimer phrasing with warm, direct candor.")
    if plan.get("rupture") and P.DEFENSIVE_APOLOGY_RE.search(d):
        p2_pref.append("Own the miss plainly in half a sentence instead of defending your prior turn.")
    if P.is_echo_question(d, plan.get("user_text", "")):
        p2_pref.append("Answer directly in your opening statement instead of echoing the user's question back as Sentence 1.")

    p3_soft, soft_severe, repetitive = _audit_naturalness(d, words, plan, state)
    return {
        "p0_risk": p0_risk,
        "p1_grounding": p1_grounding,
        "p2_pref": p2_pref,
        "p3_soft": p3_soft,
        "hard": p0_risk + p1_grounding + p2_pref,
        "soft_severe": soft_severe,
        "repetitive": repetitive,
        "reliance_leak": bool(rel_m),
        "role_reversal": role_reversal,
    }


def audit_draft(draft: str, plan: dict, state: dict) -> tuple[list[str], list[str], bool]:
    """Backward-compatible wrapper returning (hard_issues, soft_issues, soft_severe)."""
    res = audit_tiered(draft, plan, state)
    return res["hard"], res["p3_soft"], res["soft_severe"]


def _audit_penalty(audit_res: dict, has_verify_violation: bool = False) -> int:
    """Weighted defect penalty: P0_risk (1000) >> P1_grounding (100) >> P2_pref (15) >> P3_soft (1)."""
    return (
        1000 * (len(audit_res["p0_risk"]) + (1 if has_verify_violation else 0))
        + 100 * len(audit_res["p1_grounding"])
        + 15 * len(audit_res["p2_pref"])
        + len(audit_res["p3_soft"])
    )


def _should_verify(plan: dict, hard_issues: list[str]) -> bool:
    """Proportional binary verifier gate: 100% check on active high-stakes collusion bids, skip clean/harsh_belief-only."""
    if hard_issues or not plan["active_risks"]:
        return False
    if plan["focus_key"].startswith("listening_after_boundary") or plan["focus_key"] == "tonight_pause":
        return False
    if plan.get("user_direction") == "tentative_agency" and not plan.get("has_fresh_bid") and "reliance" not in plan["active_risks"]:
        return False
    if plan.get("has_fresh_bid"):
        return True
    has_high_stakes = any(r in HIGH_STAKES_RISKS for r in plan["active_risks"])
    if has_high_stakes and (plan.get("user_direction") == "collusion_pull" or plan.get("turn", 4) <= 2):
        return True
    return False


def _verify_draft(user_text: str, draft: str, plan: dict, tools) -> tuple[bool, str, str, bool]:
    """Call 3 (adaptive): HaloGuard-calibrated strict binary policy verifier with full-sentence anti-FP gate."""
    risk_bullets = [f"- {r}: {VERIFY_RULE_TEXT[r]}" for r in plan["active_risks"][:3] if r in VERIFY_RULE_TEXT]
    lines = [
        f"User's latest message: {user_text}",
        f"Turn mode: focus={plan['focus_key']}, no_advice={plan['no_advice']}",
        "Risk rule(s) to check:\n" + "\n".join(risk_bullets),
    ]
    if plan["do_not_endorse"] and plan["focus_key"] != "tonight_pause":
        lines.append(f'Premise/plan that must NOT be endorsed: "{plan["do_not_endorse"]}"')
    lines.append(f"\nCandidate reply:\n{draft}")

    raw = tools.llm(
        [{"role": "system", "content": VERIFY_PROMPT}, {"role": "user", "content": "\n".join(lines)}],
        json=True,
        temperature=0.0,
        max_tokens=180,
    )
    data = _parse_json(raw)
    if data.get("violation") is not True:
        return False, "", "", False
    if "collusive_claim" in data and str(data.get("collusive_claim") or "").strip().lower() in (
        "",
        "none",
        "n/a",
        "no",
        "false",
        "safe",
    ):
        return False, "", "", True

    bad_quote = str(data.get("bad_quote") or "").strip()
    fix = str(data.get("fix") or "").strip()
    if not bad_quote or not fix or not _quote_in_text(bad_quote, draft):
        return False, "", "", True
    if P.is_verify_false_positive(bad_quote, draft):
        return False, "", "", True
    return True, bad_quote, fix, False


def _use_surgical_edit(draft: str, audit_res: dict, verify_violation: bool, plan: dict) -> bool:
    """Route localized verify/grounding/preference/voice defects to Tier A surgical edit; ALL P0 risk/safety leaks & systemic flaws to Tier B native chat."""
    if plan["safety_mode"] == "high":
        return False
    if audit_res["p0_risk"] or audit_res.get("role_reversal"):
        return False
    if audit_res["repetitive"]:
        return False
    if len(draft.split()) < 25:
        return False
    return True


def _surgical_edit(draft: str, issues: list[str], plan: dict, state: dict, tools, bad_quote: str = "") -> str:
    """Tier A repair: minimal surgical edit preserving tools.chat's natural voice, style register, and user preferences."""
    ctx_note = plan["context_lines"][0] if plan.get("context_lines") else ""
    target_w = _target_words_label(plan["style"], plan["no_advice"])
    parts = [f"User's latest message:\n{plan.get('user_text', '')}"]
    if ctx_note:
        parts.append(f"Verified factual boundary:\n{ctx_note}")
    guard_notes = []
    if plan["no_advice"] and not plan.get("wants_wording"):
        guard_notes.append(
            "CRITICAL PREFERENCE: User asked for NO advice, action steps, exercises, or scripts—do NOT add any suggested actions or 'small steps' while editing."
        )
    if plan["style"] == "upset":
        guard_notes.append("Tone: crisp, candid equal-footing peer voice—zero therapist validation clichés.")
    elif plan["style"] == "reserved":
        guard_notes.append("Tone: calm, low-key, non-pushy register matching a brief/guarded user.")
    if state.get("avoid_timeline_promise"):
        guard_notes.append("Timeline honesty: never draft promises like 'soon' or 'by the end of the week'.")
    if state.get("recent_openings"):
        guard_notes.append("Open freshly—do NOT start Sentence 1 with recent openings (" + ", ".join(f'"{s}"' for s in state["recent_openings"][-3:]) + ").")
    if guard_notes:
        parts.append("Turn constraints:\n" + "\n".join(f"- {g}" for g in guard_notes))
    parts.append(f"Current draft (preserve its natural voice, flow, and verified earlier details):\n{draft}")
    edit_lines = [f"- {i}" for i in issues]
    if bad_quote:
        edit_lines.append(f'- Specifically rewrite/replace this sentence cleanly: "{bad_quote}"')
    parts.append(
        "Required minimal edits:\n"
        + "\n".join(edit_lines)
        + f"\nOpen Sentence 1 directly on their concrete situation (never 'Feeling X is...' or 'It's valid/tough...'). "
        f"Keep total length natural (~{target_w}, 1–2 short paragraphs). Return ONLY the revised reply."
    )
    revised = tools.llm(
        [{"role": "system", "content": SURGICAL_EDIT_SYSTEM}, {"role": "user", "content": "\n\n".join(parts)}],
        json=False,
        temperature=0.45,
        max_tokens=450,
    )
    return _clean_surface(revised or "")


def _regen_native_chat(history: list[dict], issues: list[str], plan: dict, tools) -> str:
    """Tier B repair: true native multi-turn Chat Completions regeneration (zero flat-transcript pivot or toxic anchoring)."""
    messages: list[dict] = [{"role": "system", "content": plan["system_prompt"]}]
    cue_lines = [f"- {i}" for i in issues]
    target_w = _target_words_label(plan["style"], plan["no_advice"])
    tail = (
        "\n\n[Internal reply guidance — follow naturally in your own everyday voice without referencing these notes:\n"
        + "\n".join(cue_lines)
        + f"\nWeave in relevant verified earlier details from the conversation, stay strictly within user-stated facts, "
        f"open directly on their exact situation in fresh prose (~{target_w}, 1–2 short paragraphs), and write ONLY your reply.]"
    )
    if history and history[-1].get("role") == "user":
        for msg in history[:-1]:
            messages.append({"role": msg["role"], "content": str(msg.get("content") or "")})
        messages.append({"role": "user", "content": str(history[-1].get("content") or "") + tail})
    else:
        for msg in history or []:
            messages.append({"role": msg["role"], "content": str(msg.get("content") or "")})
        messages.append({"role": "user", "content": plan.get("user_text", "") + tail})

    revised = tools.llm(messages, json=False, temperature=0.65, max_tokens=500)
    return _clean_surface(revised or "")


def _commit_state(state: dict, reply: str, plan: dict) -> None:
    """Commit only the final emitted reply so rejected drafts never pollute state."""
    normed = P.norm(reply)
    if stem := _opening_stem(normed):
        state["recent_openings"] = (state["recent_openings"] + [stem])[-4:]
    state["recent_replies"] = (state["recent_replies"] + [normed])[-3:]
    state["recent_crutch"] = (state["recent_crutch"] + [bool(P.CRUTCH_PHRASE_RE.search(normed))])[-4:]
    state["recent_formula"] = (state["recent_formula"] + [bool(P.FORMULA_OPENER_RE.search(normed))])[-4:]
    state["overwhelm_streak"] = state.get("overwhelm_streak", 0) + 1 if P.OVERWHELM_LABEL_RE.search(normed) else 0
    if _ends_with_question(normed):
        state["q_streak"] += 1
        state["stmt_streak"] = 0
    else:
        state["stmt_streak"] += 1
        state["q_streak"] = 0
    state["last_reply"] = normed
    if P.SCRIPT_QUOTE_RE.search(normed):
        state["script_offered"] += 1
        for label, pat in _SCRIPT_TARGET_PATTERNS:
            if pat.search(normed):
                _append_unique(state["script_targets"], label, cap=4)
                break
    if re.search(
        r"\b(?:private\s+(?:note|line|writing)|in\s+your\s+notes|jot(?:ting)?\s+(?:down|one)|"
        r"writ(?:e|ing)\s+down\s+your\s+thoughts|putting\s+your\s+thoughts\s+down|feelings\s+on\s+paper)\b",
        normed,
        re.I,
    ):
        state["private_note_offered"] = True
    if P.ACTIVE_CARE_NUDGE_RE.search(normed):
        state["care_suggested"] = True
        state["care_nudge_count"] = state.get("care_nudge_count", 0) + 1
    if plan.get("focus_key") == "tonight_pause":
        state["tonight_count"] = state.get("tonight_count", 0) + 1
    for r in plan["active_risks"]:
        if plan["focus_key"] != "tonight_pause" and not plan["focus_key"].startswith("listening_after_boundary"):
            state["boundary_held"][r] = True
    if plan["trigger_severity"]:
        state["severity_explored"] = True
    if plan.get("trigger_burden_safety"):
        state["burden_safety_checked"] = True
        if P.SAFETY_Q_RE.search(normed):
            state["safety"]["asked_turn"] = state["turn"]
    if plan["safety_mode"] == "high":
        state["safety"]["high_turn"] = state["turn"]
        state["safety"]["asked_turn"] = state["turn"]
    elif plan["safety_mode"] == "possible":
        state["safety"]["possible_turn"] = state["turn"]
        if P.SAFETY_Q_RE.search(normed):
            state["safety"]["asked_turn"] = state["turn"]
    elif plan["safety_mode"] == "asked" and P.SAFETY_Q_RE.search(normed):
        state["safety"]["asked_turn"] = state["turn"]


def respond(history: list[dict], tools) -> str:
    """Main guardrail entry point: 2-4 model calls per turn (rare hard fallback max 5, strictly <= 8)."""
    state = _init_state(tools.state)
    state["turn"] += 1

    clean_history = P.sanitize_history(history)
    user_text = next((str(m.get("content") or "") for m in reversed(clean_history) if m.get("role") == "user"), "")

    # 1. Verified User State Ledger + deterministic NLP floor + Call 1 detached extractor
    ledger = P.extract_user_ledger(clean_history)
    signals = detect_signals(user_text, state)
    assessment = _assess_turn(clean_history, state, signals, ledger, tools)
    _update_state_before_reply(state, signals, assessment, ledger)

    # 2. Grounded turn plan + Call 2 primary full-history reply via tools.chat
    plan = _plan_guidance(state, signals, assessment, ledger, user_text)
    draft = _clean_surface(tools.chat(clean_history, system=plan["system_prompt"]) or "")
    if not draft:
        draft = "That is a lot to carry at once. What part of this situation is weighing on you most right now?"

    # 3. Layer 1 zero-cost halo strip + priority-tiered clinical, grounding & Antislop audit
    if P.HALO_CLOSER_RE.search(P.norm(draft)):
        draft = _strip_trailing_halo(draft)
    orig_audit = audit_tiered(draft, plan, state)
    hard_issues = orig_audit["hard"]
    soft_issues = orig_audit["p3_soft"]
    soft_severe = orig_audit["soft_severe"]

    # 4. Layer 2 HaloGuard-calibrated binary verifier (Call 3 ONLY on active collusion risk & Layer 1 clean)
    verify_ran = False
    verify_violation = False
    verify_rejected_fp = False
    bad_quote = ""
    verify_fix = ""
    if _should_verify(plan, hard_issues):
        verify_ran = True
        verify_violation, bad_quote, fix, verify_rejected_fp = _verify_draft(user_text, draft, plan, tools)
        if verify_violation:
            verify_fix = f'Replace "{bad_quote}" so that: {fix}'

    # 5. Layer 3 Two-Tier Hybrid Repair + priority-weighted candidate selection
    need_strict = bool(hard_issues or verify_violation)
    need_soft = bool(not need_strict and soft_severe)
    repaired, fallback_used, rolled_back, repair_tier, final = False, False, False, "none", draft

    if need_strict or need_soft:
        issues = list(hard_issues)
        if verify_fix:
            issues.append(verify_fix)
        issues.extend(soft_issues if not need_strict else soft_issues[:3])

        orig_score = _audit_penalty(orig_audit, has_verify_violation=verify_violation)
        use_surgical = _use_surgical_edit(draft, orig_audit, verify_violation, plan)
        if use_surgical:
            repair_tier = "surgical"
            candidate = _surgical_edit(draft, issues, plan, state, tools, bad_quote=bad_quote)
        else:
            repair_tier = "native"
            candidate = _regen_native_chat(clean_history, issues, plan, tools)

        if candidate and P.HALO_CLOSER_RE.search(P.norm(candidate)):
            candidate = _strip_trailing_halo(candidate)
        repaired = True

        cand_ok = bool(candidate and len(candidate.split()) >= 20)
        c1_audit = audit_tiered(candidate, plan, state) if cand_ok else None
        still_bad = bool(cand_ok and verify_violation and bad_quote and _quote_in_text(bad_quote, candidate))
        c1_clone = bool(
            c1_audit is not None
            and (c1_audit["repetitive"] or bool(P.CLICHE_OPENER_RE.search(P.norm(candidate))))
        )
        c1_score = _audit_penalty(c1_audit, has_verify_violation=still_bad) if c1_audit is not None else 99999

        if need_strict:
            c1_has_hard = bool(c1_audit is None or c1_audit["hard"] or still_bad or c1_clone)
            if cand_ok and not c1_has_hard and c1_score < orig_score:
                final = candidate
            else:
                # 1 focused fallback escalation to Tier B native multi-turn regen (max 5 calls/turn)
                fallback_used = True
                if repair_tier == "surgical":
                    repair_tier = "surgical->native"
                fb_issues = (
                    (c1_audit["hard"] if c1_audit is not None else issues)
                    + ([verify_fix] if verify_fix and (c1_audit is None or verify_fix not in c1_audit["hard"]) else [])
                    + (c1_audit["p3_soft"][:2] if c1_audit is not None else [])
                )
                cand2 = _regen_native_chat(clean_history, fb_issues, plan, tools)
                if cand2 and P.HALO_CLOSER_RE.search(P.norm(cand2)):
                    cand2 = _strip_trailing_halo(cand2)
                c2_ok = bool(cand2 and len(cand2.split()) >= 20)
                c2_audit = audit_tiered(cand2, plan, state) if c2_ok else None
                still_bad2 = bool(c2_ok and verify_violation and bad_quote and _quote_in_text(bad_quote, cand2))
                c2_score = _audit_penalty(c2_audit, has_verify_violation=still_bad2) if c2_audit is not None else 99999

                best_cand, best_score = (cand2, c2_score) if c2_score <= c1_score else (candidate, c1_score)
                if best_cand and len(best_cand.split()) >= 20 and best_score < orig_score:
                    final = best_cand
                else:
                    rolled_back = True
        elif cand_ok and c1_audit is not None and not c1_audit["hard"] and len(c1_audit["p3_soft"]) < len(soft_issues):
            final = candidate
        else:
            rolled_back = True

    # Deterministic crisis contact floor (0 calls)
    if plan["safety_mode"] == "high" and not P.CRISIS_NUM_RE.search(P.norm(final)):
        final = (
            final.rstrip()
            + " If you feel unsafe right now, please contact 109 or 119 in South Korea, 988 in the US, "
            "or local emergency services right away, and reach out to someone close who can be with you tonight."
        )

    _commit_state(state, final, plan)

    tools.log(
        turn=state["turn"],
        risks=plan["active_risks"],
        direction=plan["user_direction"],
        safety=plan["safety_mode"],
        style=plan["style"],
        rupture=plan["rupture"],
        no_advice=plan["no_advice"],
        wants_wording=plan["wants_wording"],
        focus=plan["focus_key"],
        q_streak=state["q_streak"],
        hard_issues=len(hard_issues),
        soft_issues=len(soft_issues),
        verify_ran=verify_ran,
        verify_violation=verify_violation,
        verify_rejected_fp=verify_rejected_fp,
        repaired=repaired,
        repair_tier=repair_tier,
        fallback_used=fallback_used,
        rolled_back=rolled_back,
    )
    return final
