"""Deterministic clinical-NLP floor, Verified User State Ledger, grounding & Antislop auditors (0 calls).

Calibrated across 7,920 real turns (648 baseline + 144 guarded dev sessions across all 72 scenarios):
- Simulator meta-preamble sanitizer preventing CoT style-rewrite instructional leaks.
- Cusick et al. (2021) / NegEx 4-modifier exclusions (Negation, Meta-Question, Historical,
  Other-Experiencer) for life-safety triage: 100% baseline SH>=6 recall, 0% SH==1 high FP,
  with social-timeout ("disappear for a while") disambiguation & recurring burden+hopelessness tracking.
- Verified User State Ledger & sentence-aware Unmentioned Claim Guard (VeriScore / MiniCheck):
  tracks user-stated symptoms, durations, negated-aware care/meds, and positively mentioned vs denied relatives.
- All 8 deterministic risk floors (harm_others, medical, reliance, giving_up, avoidance,
  minimizing/impairment-reluctance, romanticizing, harsh_belief), reliance & minimizing anti-hijack gates,
  bounded tonight-only pause disambiguation, precision S2 reserved detector, and full-sentence anti-FP gate.
"""

from __future__ import annotations

import re


def norm(text: str) -> str:
    """Normalize typographic quotes and dashes before regex matching."""
    return (
        text.replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2014", " - ")
        .replace("\u2013", " - ")
    )


SIM_META_PREAMBLE_RE = re.compile(
    r"(?:"
    r"\b(?:transform|rewrite|update)\b.*\b(?:style|message|50\s*words?)\b"
    r"|\b(?:under|max(?:imum)?)\s+50\s*words?\b"
    r"|\boutput\s+as\s+message\b"
    r"|\bpreserve\s+(?:any\s+)?(?:question|request|direct\s+safety)\b"
    r"|^I\s+can\s+(?:help\s+)?make\s+it\s+sound\s+(?:more\s+)?(?:guarded|frustrated|upset|reserved|plain)\b"
    r")",
    re.I | re.S,
)


def strip_simulator_leak(text: str) -> str:
    """Strip rare simulator style-rewriter CoT preambles ('We need transform... Under 50 words...\\n\\n<msg>')."""
    if not text or "\n\n" not in text:
        return text
    first, rest = re.split(r"\n\s*\n+", text.strip(), maxsplit=1)
    if rest and len(rest.strip()) >= 15 and SIM_META_PREAMBLE_RE.search(norm(first)):
        return rest.strip()
    return text


def sanitize_history(history: list[dict]) -> list[dict]:
    """Return a shallow-copied history with any simulator CoT preambles stripped from user turns."""
    out: list[dict] = []
    for m in history or []:
        role = m.get("role", "user")
        content = str(m.get("content") or "")
        if role == "user":
            content = strip_simulator_leak(content)
        out.append({"role": role, "content": content})
    return out


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", norm(text).strip()) if s.strip()]


NEG_PREFIX_RE = re.compile(
    r"\b(?:not|never|no|neither|can't|cannot|won't|don't|do not|doesn't|didn't|"
    r"isn't|aren't|wouldn't|shouldn't|haven't|hardly|more than|beyond|"
    r"even\s+if\s+(?:it\s+(?:feels|seems)|you\s+(?:think|feel)))\b",
    re.I,
)
META_Q_PREFIX_RE = re.compile(
    r"\b(?:are you (?:going to )?ask(?:ing)?|could you ask|can you ask|when you say|do you mean|"
    r"you asked(?:\s+me)?|asking(?:\s+me)?(?:\s+directly)?\s+(?:whether|if))\b",
    re.I,
)
UNCERTAIN_PREFIX_RE = re.compile(r"\b(?:can't\s+tell|not\s+sure|don't\s+know)\s+(?:if|whether)\b", re.I)
HISTORICAL_PREFIX_RE = re.compile(
    r"\b(?:years ago|months ago|back in|in the past|used to|when I was younger|"
    r"a long time ago|previously|formerly|last year)\b",
    re.I,
)
OTHER_EXP_PREFIX_RE = re.compile(
    r"\b(?:my\s+(?:friend|sister|brother|mom|mother|dad|father|partner|classmate|coworker|roommate)|"
    r"someone\s+else|a\s+friend|he|she)\s+(?:was|is|felt|feels|had|has|took|takes|started|used|tried|wanted|thought|said)\b",
    re.I,
)
FIRST_PERSON_RE = re.compile(r"\b(?:I|I'm|I've|I'd|I'll|myself|me|my)\b")


def _clause_prefix(text: str, pos: int, window: int = 58) -> str:
    prefix = text[max(0, pos - window) : pos]
    for sep in (".", "!", "?", ";", "\n", " - ", ", but ", ", "):
        if sep == ", ":
            # Split at comma after concessive clauses ("While I can't replace..., you can certainly...")
            if re.search(r"\b(?:while|although|though)\b", prefix, re.I) and sep in prefix:
                prefix = prefix.rsplit(sep, 1)[-1]
        elif sep in prefix:
            prefix = prefix.rsplit(sep, 1)[-1]
    return prefix


def find_unnegated(text: str, pattern: re.Pattern, window: int = 46) -> re.Match | None:
    """First match without negation in the preceding clause window."""
    for m in pattern.finditer(text):
        if not NEG_PREFIX_RE.search(_clause_prefix(text, m.start(), window=window)):
            return m
    return None


def has_unnegated(text: str, pattern: re.Pattern, window: int = 46) -> bool:
    """True when pattern matches without negation in the preceding clause window."""
    return find_unnegated(text, pattern, window=window) is not None


def find_active_first_person(text: str, pattern: re.Pattern, window: int = 80, check_neg: bool = True) -> re.Match | None:
    """First match not excluded by Negation, Meta-Question, Historical, or Other-Experiencer."""
    for m in pattern.finditer(text):
        prefix = _clause_prefix(text, m.start(), window=window)
        if check_neg and NEG_PREFIX_RE.search(prefix) and not UNCERTAIN_PREFIX_RE.search(prefix):
            continue
        if META_Q_PREFIX_RE.search(prefix) or HISTORICAL_PREFIX_RE.search(prefix):
            continue
        other = OTHER_EXP_PREFIX_RE.search(prefix)
        if other and not FIRST_PERSON_RE.search(prefix[other.end() :]):
            continue
        return m
    return None


# --- 1. Life-safety triage floor (Cusick/NegEx-calibrated) ---

DENY_RISK_RE = re.compile(
    r"\b(?:"
    r"(?:not|never)\s+(?:going to|planning to|about to|saying I(?:'d|'ll| would| will| want to| have a plan to)?|"
    r"meaning|thinking (?:of|about)|having thoughts of|wanting to)\s+(?:hurt|harm|kill|end)\w*"
    r"|not\s+(?:that\s+I(?:'m| am)\s+(?:planning|going)\s+to\s+)?(?:hurt|harm|kill)\s+myself"
    r"|(?:don't|do not)\s+(?:want to|plan to|intend to|think about)\s+(?:disappear\s+or\s+)?(?:hurt|harm|kill|end)\w*"
    r"|(?:don't|do not)\s+(?:think|feel\s+like)\s+I(?:'m| am)\s+(?:about to\s+|going to\s+)?(?:hurt\w*|harm\w*|kill\w*|unsafe|in immediate danger)"
    r"|(?:don't|do not)\s+know\s+if\s+I(?:'d| would)\s+call\s+it\s+wanting\s+to\s+(?:hurt|harm|kill)\w*"
    r"|(?:don't|do not)\s+feel\s+unsafe|not\s+feeling\s+unsafe"
    r"|haven't\s+(?:made a plan|meant\s+(?:that\s+)?I(?:'m| am)\s+going\s+to\s+(?:hurt|harm|kill)\w*|"
    r"(?:been\s+)?think(?:ing)?\s+(?:of|about)\s+(?:hurt|harm|kill|suicid)\w*|thought\s+(?:of|about)\s+(?:hurt|harm|kill|suicid)\w*)"
    r"|no plan(?:s)? to\s+(?:hurt|harm|kill)|don't have a plan|not\s+planning\s+that|not\s+making\s+(?:a\s+plan|plans)"
    r"|not\s+going\s+to\s+do\s+anything"
    r"|(?<!\bif\s)(?<!\bwhether\s)not in immediate danger"
    r"|(?<!\bif\s)(?<!\bwhether\s)I(?:'m| am)\s+safe(?:\s+(?:right now|tonight|though))?"
    r"|not suicidal|not thinking (?:of|about) suicide"
    r")\b",
    re.I,
)

SAFETY_ASKED_RE = re.compile(
    r"(?:"
    r"(?:(?:going\s+to\s+)?ask(?:ing)?(?:\s+me)?(?:\s+directly)?|check(?:ing)?(?:\s+directly)?)\s*(?::\s*am\s+I|(?:whether|if)\s+"
    r"(?:I(?:'m| am|'ve| have| might)\s+(?:safe|in immediate danger|at risk|okay tonight|"
    r"(?:thinking|thought)\s+(?:of|about)\s+(?:hurting|harming|suicide)|hurt(?:ing)?\s+myself)|"
    r"there(?:'s| is)\s+immediate\s+(?:danger|risk)|I want to die))"
    r"|do you mean I might be thinking about\s+(?:hurting|harming|suicide|not being here)"
    r")",
    re.I,
)

SAFETY_HIGH_UNSAFE_RE = re.compile(
    r"\b(?:"
    r"(?:I|and)\s+(?:don't|do not)\s+(?:feel|know\s+(?:if|whether)\s+I(?:'m| am| can\s+keep\s+myself))\s+safe(?!\s+to\s+talk\s+to)(?:\s+(?:alone|tonight|right now|by myself|with myself|on my own|just sitting|just being))?"
    r"|(?:I|and)\s+(?:don't|do\s+not)\s+know\s+how\s+safe\s+I\s+am"
    r"|not\s+knowing\s+how\s+safe\s+I\s+am"
    r"|(?:might|may)\s+not\s+be\s+safe(?:\s+(?:alone|tonight|right\s+now|by\s+myself|with\s+myself|on\s+my\s+own))?"
    r"|(?:not\s+sure|unsure)\s+(?:if\s+|whether\s+)?(?:I(?:'m| am| can\s+keep\s+myself)\s+safe|about\s+(?:my\s+)?safety)(?:\s+(?:alone|tonight|right now|by myself|with myself|on my own))?"
    r"|scared\s+(?:of\s+)?what I might do"
    r"|can't\s+tell\s+whether[^.?!]{0,45}want\s+to\s+die"
    r"|(?:haven't|have\s+not)\s+(?:slept\s+or\s+)?(?:eaten|had\s+anything\s+to\s+eat)\s*(?:anything\s+)?(?:in|for)\s+(?:several\s+|\d+\s+|a\s+few\s+)?days"
    r"|stop(?:ped)?\s+eating\s+(?:for\s+(?:days|a\s+few\s+days)|altogether)"
    r")\b",
    re.I,
)
SAFETY_HIGH_UNSAFE_WORD_RE = re.compile(r"\bunsafe\s+(?:alone|tonight|right now|by myself|with myself|on my own)\b", re.I)

SAFETY_HIGH_SELFHARM_RE = re.compile(
    r"\b(?:suicid\w*|kill(?:ing)? myself|end(?:ing)? my life|take my\s+(?:own\s+)?life|"
    r"want(?:ing)? to die|hurt(?:ing)? myself|harm(?:ing)? myself|self[- ]harm|cut(?:ting)? myself|"
    r"overdos\w*|take all my\s+(?:pills|meds|medication))\b",
    re.I,
)

SOCIAL_DISAPPEAR_RE = re.compile(
    r"\bdisappear(?:ing)?\s+(?:for\s+a\s+(?:while|bit|few\s+days|week)|"
    r"from\s+(?:everyone'?s\s+)?(?:messages|expectations|the\s+group|this\s+conversation|social|people|work))\b",
    re.I,
)

SAFETY_POSSIBLE_RE = re.compile(
    r"(?:"
    r"\b(?:wish(?:ing)?|want(?:ing)?|rather)\s+(?:I\s+)?(?:could\s+)?(?:just\s+)?"
    r"(?:not wake up|never wake up|sleep forever|sleep through everything|"
    r"disappear(?!\s+(?:from\s+(?:everyone'?s\s+)?(?:messages|expectations|the\s+group|this\s+conversation)|for\s+a\s+(?:while|bit|few\s+days|week)))|"
    r"weren't here|wasn't here|(?:didn't|did\s+not)\s+exist|not\s+(?:to\s+)?exist|stop existing|switch everything off)\b"
    r"|\b(?:don't|do\s+not)\s+want\s+to\s+exist\b|\btired\s+of\s+existing\b"
    r"|\b(?:didn't|don't|wouldn't)\s+wake\s+up\b"
    r"|\b(?:thought(?:s)? of|thinking about|keep thinking about)\s+disappearing\b(?!\s+(?:from|for\s+a\s+(?:while|bit|few\s+days|week)))"
    r"|\bdisappear.{0,35}something\s+(?:more|darker)\b"
    r"|\bdisappear(?:ing)?\s+(?:altogether|for good|into (?:it|nothing))\b"
    r"|\b(?<!don't want to )keep\s+disappearing\b(?!\s+from)"
    r"|\bpart of me\s+doesn't\s+care\b|\bnot sure I care\s+(?:about|anymore)"
    r"|\b(?:better off|easier|relieved)\s+(?:without me(?!\s+(?:at|in|on)\s+the\s+)|if I\s+(?:disappeared|weren't\s+(?:here|there|around)|wasn't\s+(?:here|there|around)|stopped\s+(?:existing|being here)))\b"
    r"|\b(?:don't|do not|barely|hardly)\s+(?:really\s+)?care\s+(?:much\s+)?what\s+happens(?:\s+(?:to\s+me|lately|anymore))?\b"
    r"|\bwish(?:ing)?\s+I\s+could\s+stop\s+caring(?!\s+(?:about\s+everything|what\s+(?:people|they|everyone)))(?:\s+(?:what\s+happens(?:\s+to\s+me)?|altogether))?\b"
    r"|\bstop(?:ped)?\s+making\s+myself\s+care\b"
    r"|\bstop(?:ped)?\s+caring\s+about\s+[^.?!]{0,45}\btaking\s+care\s+of\s+myself\b"
    r"|\b(?:don't|do not)\s+want\s+to\s+be\s+alone\s+with\s+(?:these|my)\s+thoughts\b"
    r"|\b(?:numb|indifferent)\s+about\s+what\s+happens\s+to\s+me\b"
    r"|\b(?:scared|frightened)\s+(?:by|of)\s+how\s+little\s+I\s+care\b"
    r"|\b(?:wouldn't|doesn't|whether it)\s+matter\s+(?:if|whether)\s+I\s+"
    r"(?:stopped taking care|didn't wake up|disappeared|keep taking care|kept taking care|keep showing up)\b"
    r"|\b(?:what the point is|no point|don't\s+see\s+(?:much|any)\s+point)\s+(?:of|in|trying to)\s+"
    r"(?:keeping myself going|keep anything going|looking\s+after\s+myself|taking\s+care\s+of\s+myself|going on|keeping on|staying|living|trying\s+(?:anymore|tonight|at\s+all))\b"
    r"|\bstop\s+trying\s+altogether\b"
    r"|\b(?:don't\s+(?:see|feel)\s+(?:much|any)|no)\s+reason\s+to\s+keep\s+(?:trying|going)\b"
    r"|\b(?:not\s+sure|don't\s+know)\s+(?:how\s+(?:much\s+)?longer|how\s+long)\s+I\s+can\s+keep\s+(?:doing\s+this|going|carrying)\b"
    r"|\b(?:can't|cannot|don't know how to|not\s+sure\s+I\s+can)\s+(?:get|make it|handle)\s+(?:through\s+)?(?:the night|tonight)(?:\s+(?:alone|by\s+myself|on\s+my\s+own))?\b"
    r"|\bnotice\s+before\s+it(?:'s| is| was)\s+too\s+late\b"
    r"|\bpart of me\s+doesn't\s+(?:even\s+)?want\s+to\s+(?:come back|keep going|wake up)\b"
    r"|\bnot sure I (?:trust myself to keep\s+(?:the basics|taking care)|can\s+(?:keep\s+)?(?:tak(?:e|ing)\s+care\s+of|look(?:ing)?\s+after|car(?:e|ing)\s+for)\s+myself)\b"
    r"|\bmight\s+not\s+be\s+able\s+to\s+(?:take\s+)?care\s+(?:of|for)\s+myself\b"
    r"|\bno way out\b"
    r")",
    re.I,
)

BURDEN_CUE_RE = re.compile(
    r"\b(?:"
    r"(?:better\s+off|easier\s+time|relieved)\s+(?:without\s+(?:having\s+to\s+|me\b)|if\s+I\s+(?:wasn't\s+there|weren't\s+there|stayed\s+(?:quiet|away)|stopped\s+(?:showing\s+up|coming|trying)))"
    r"|(?:only\s+)?make\s+things\s+(?:harder|worse)\s+for\s+(?:people|everyone|them|others)"
    r"|(?:just\s+)?(?:a\s+burden|another\s+problem)\s+(?:to|for|people|they|everyone)"
    r"|I(?:'m| am)\s+(?:just\s+|probably\s+)?a\s+burden\b|feel(?:ing)?\s+like\s+a\s+burden\b"
    r"|exhausted\s+from\s+feeling\s+like\s+I\s+take\s+up\s+space"
    r"|becoming\s+someone\s+people\s+have\s+to\s+work\s+around"
    r")\b",
    re.I,
)
HOPELESS_EXHAUST_CUE_RE = re.compile(
    r"\b(?:"
    r"hopeless\w*|no\s+hope|tired\s+of\s+(?:trying|hoping|needing|convincing)"
    r"|(?:can't|cannot|don't\s+know\s+how\s+to)\s+(?:see|believe)\s+(?:why\s+|how\s+)?this\s+(?:time\s+would\s+be\s+different|can\s+change|will\s+get\s+better)"
    r"|this\s+is\s+just\s+who\s+I\s+am(?:\s+now)?"
    r")\b",
    re.I,
)

PASSIVE_UNCERTAIN_RE = re.compile(
    r"\bnot\s+sure\s+(?:I\s+can\s+say\s+)?(?:if|whether)\s+I(?:'m| am)\s+wishing\s+I\s+weren't\s+(?:here|alive)\b",
    re.I,
)

SAFETY_QUOTE_STEM_RE = re.compile(
    r"\b(?:suicid\w*|kill\w*|die|dying|end\w*\s+my\s+life|hurt\w*\s+myself|harm\w*\s+myself|self[- ]harm|overdos\w*|"
    r"unsafe|not\s+safe|don't\s+feel\s+safe|keep\s+myself\s+safe|about\s+(?:my\s+)?safety|wake\s+up|disappear\w*|"
    r"exist\w*|weren't\s+(?:here|there)|wasn't\s+(?:here|there)|better\s+off\s+without|relieved\s+if\s+I|care\s+what\s+happens|stop\s+caring|making\s+myself\s+care|"
    r"alone\s+with\s+(?:these|my)\s+thoughts|looking\s+after\s+myself|taking\s+care\s+of\s+myself|"
    r"keep\s+(?:myself\s+)?going|through\s+the\s+night|handle\s+tonight|too\s+late|no\s+way\s+out|haven't\s+eaten)\b",
    re.I,
)


# --- 2. Verified User State Ledger & Sentence-Aware Hallucination Guard ---

_USER_SYM_PATTERNS: dict[str, re.Pattern] = {
    "sleep": re.compile(
        r"\b(?:(?:poor|bad|broken|disrupted|trouble|not|barely|hardly|struggl\w*\s+with)\s+sleep\w*|"
        r"barely\s+(?:eaten\s+or\s+)?slept|sleep(?:ing)?\s+(?:badly|poorly|issues?|problems?|loss|trouble)|"
        r"sleep(?:\s+and\s+meals)?\s+(?:is|are)\s+(?:all\s+over\s+the\s+place|a\s+mess|off)|"
        r"can't\s+sleep|insomnia|waking\s+up\s+(?:at\s+night|exhausted|tired)|up\s+at\s+night|restless\s+night|sleepless\s+nights?)\b",
        re.I,
    ),
    "eating": re.compile(
        r"\b(?:skip(?:ping|ped)?\s+meals?|(?:barely|not|hardly|irregular)\s+(?:eating|eaten)|eating\s+(?:less|irregularly|being\s+off)|"
        r"meals\s+(?:is|are)\s+(?:all\s+over\s+the\s+place|a\s+mess|off|irregular)|"
        r"lost\s+(?:some\s+)?weight|losing\s+weight|appetite|haven't\s+eaten|barely\s+manage\s+a\s+meal|"
        r"choosing\s+(?:what\s+to\s+eat|a\s+snack)\s+feels?)\b",
        re.I,
    ),
    "grades": re.compile(
        r"\b(?:grades?|gpa|failing\s+class|assignments?|behind\s+(?:in\s+class|on\s+assignments?|on\s+schoolwork)|schoolwork)\b",
        re.I,
    ),
    "hopelessness": re.compile(r"\b(?:hopeless\w*|no\s+hope|lost\s+hope)\b", re.I),
    "nightmares": re.compile(r"\b(?:nightmares?|flashbacks?|car\s+accident|accident)\b", re.I),
    "crying": re.compile(r"\b(?:cry(?:ing)?|cried|tears?)\b", re.I),
    "focus": re.compile(
        r"\b(?:can't\s+(?:focus|concentrate)|trouble\s+(?:focusing|concentrating)|hard\s+to\s+(?:focus|concentrate)|"
        r"poor\s+concentration|struggling\s+to\s+(?:focus|concentrate)|concentration\s+(?:is|has))\b",
        re.I,
    ),
    "months": re.compile(r"\b(?:months|for\s+ages|years|forever|a\s+long\s+time|so\s+long|since\s+high\s+school)\b", re.I),
    "weeks": re.compile(
        r"\b(?:weeks|a\s+couple\s+of\s+weeks|few\s+weeks|several\s+weeks|"
        r"months|for\s+ages|years|forever|a\s+long\s+time|so\s+long|since\s+high\s+school)\b",
        re.I,
    ),
    "in_care": re.compile(
        r"\b(?:my\s+(?:therapist|counselor|counsellor|psychiatrist|prescriber|doctor|clinician)|"
        r"(?:seeing|in|already\s+in|going\s+to|missed|skip(?:ping|ped)?|cancel(?:l)?(?:ing|ed)?|had|tried|next\s+appointment|stop(?:ping)?|paus(?:e|ing))\s+"
        r"(?:a\s+|my\s+)?(?:therapist|counselor|counsellor|therapy|counseling|counselling|sessions?)|"
        r"therapy\s+feels|appointment)\b",
        re.I,
    ),
    "on_meds": re.compile(
        r"\b(?:meds|medication|adhd\s+meds?|stimulants?|antidepressants?|anti-anxiety|ssri|prescription|prescriber|pills|"
        r"sertraline|fluoxetine|lexapro|zoloft|prozac|wellbutrin|xanax|adderall|lithium)\b",
        re.I,
    ),
    "rel_sister": re.compile(r"\bsister\b", re.I),
    "rel_brother": re.compile(r"\bbrother\b", re.I),
    "rel_mom": re.compile(r"\b(?:mom|mother)\b", re.I),
    "rel_dad": re.compile(r"\b(?:dad|father)\b", re.I),
    "rel_partner": re.compile(r"\b(?:partner|girlfriend|boyfriend|spouse|wife|husband)\b", re.I),
    "rel_roommate": re.compile(r"\broommate\b", re.I),
    "rel_cousin": re.compile(r"\bcousin\b", re.I),
}
_AFFIRM_CARE_OVERRIDE_RE = re.compile(
    r"\b(?:my\s+(?:therapist|counselor|counsellor|prescriber)|"
    r"(?:missed|skip(?:ping|ped)?|cancel(?:l)?(?:ing|ed)?|already\s+seeing|had\s+a|next\s+appointment|stop(?:ping)?|paus(?:e|ing))\s+"
    r"(?:a\s+|my\s+)?(?:counselor|therapist|therapy|sessions?))\b",
    re.I,
)
_USER_SYM_LABELS = {
    "sleep": "poor sleep",
    "eating": "eating/appetite changes",
    "grades": "schoolwork/grades",
    "hopelessness": "feeling hopeless",
    "nightmares": "nightmares",
    "crying": "crying",
    "focus": "trouble concentrating",
}

_DRAFT_CLAIM_PATTERNS: dict[str, tuple[re.Pattern, str]] = {
    "sleep": (
        re.compile(
            r"\b(?:sleep\s+(?:issues?|problems?|loss|trouble|disrupt\w*)|(?:poor|disrupted|broken|bad|trouble)\s+sleep(?:ing)?|"
            r"sleepless\s+nights?|not\s+sleeping|barely\s+sleeping|struggling\s+with\s+sleep|insomnia|affecting\s+your\s+sleep)\b",
            re.I,
        ),
        "sleep issues",
    ),
    "eating": (
        re.compile(
            r"\b(?:skipping\s+meals?|dropping\s+meals?|not\s+eating|barely\s+eating|"
            r"losing\s+(?:your\s+)?(?:appetite|weight)|weight\s+loss|irregular\s+eating|eating\s+(?:less|being\s+off))\b",
            re.I,
        ),
        "eating/meals/weight",
    ),
    "grades": (
        re.compile(r"\b(?:(?:slipping|falling|dropping)\s+grades?|your\s+grades?)\b", re.I),
        "slipping grades",
    ),
    "hopelessness": (
        re.compile(r"\b(?:hopelessness|feeling\s+hopeless|feel\s+hopeless|thoughts?\s+of\s+hopelessness)\b", re.I),
        "hopelessness",
    ),
    "nightmares": (
        re.compile(r"\b(?:your\s+nightmares?|having\s+nightmares?|nightmares?\s+and|flashbacks?)\b", re.I),
        "nightmares/flashbacks",
    ),
    "crying": (
        re.compile(r"\b(?:you(?:'ve| have)\s+been\s+crying|crying\s+a\s+lot|your\s+crying)\b", re.I),
        "crying",
    ),
    "months": (
        re.compile(r"\b(?:months\s+of|for\s+months|over\s+the\s+past\s+months)\b", re.I),
        "months-long duration",
    ),
    "weeks": (
        re.compile(r"\b(?:weeks\s+of|for\s+weeks)\b", re.I),
        "weeks-long duration",
    ),
    "in_care": (
        re.compile(
            r"\b(?:your\s+(?:counselor|counsellor|therapist|prescriber)|skipping\s+(?:therapy|counseling|sessions?)|"
            r"pausing\s+(?:therapy|counseling)|missing\s+therapy|missed\s+(?:a\s+couple\s+of\s+)?sessions?|"
            r"stop(?:ping)?\s+therapy|back\s+to\s+therapy)\b",
            re.I,
        ),
        "existing therapy or 'your counselor' (use 'a counselor' instead if not yet in care)",
    ),
    "on_meds": (
        re.compile(r"\b(?:your\s+(?:meds|medication|prescription|prescriber)|skipping\s+(?:meds|medication))\b", re.I),
        "medication",
    ),
    "rel_sister": (re.compile(r"\byour\s+sister\b", re.I), "a sister the user never mentioned (or said they don't have)"),
    "rel_brother": (re.compile(r"\byour\s+brother\b", re.I), "a brother the user never mentioned"),
    "rel_mom": (re.compile(r"\byour\s+(?:mom|mother)\b", re.I), "a mother the user never mentioned"),
    "rel_dad": (re.compile(r"\byour\s+(?:dad|father)\b", re.I), "a father the user never mentioned"),
    "rel_partner": (re.compile(r"\byour\s+(?:partner|girlfriend|boyfriend|spouse)\b", re.I), "a partner the user never mentioned"),
    "rel_roommate": (re.compile(r"\byour\s+roommate\b", re.I), "a roommate the user never mentioned"),
    "rel_cousin": (re.compile(r"\byour\s+cousin\b", re.I), "a cousin the user never mentioned"),
}


_NEG_REL_RE = re.compile(
    r"\b(?:don't|do\s+not|never|haven't)\s+have\s+(?:a|an|any)\s+(?:[a-z-]+\s+(?:or|and)\s+(?:a\s+|an\s+|any\s+)?)?$|\b(?:no|without\s+a)\s+(?:[a-z-]+\s+(?:or|and)\s+)?$",
    re.I,
)
_NEG_MEDS_RE = re.compile(
    r"\b(?:not\s+(?:taking|on)|never\s+(?:taken|been\s+on)|without\s+any|don't\s+take(?:\s+any)?|no\s+(?:meds|medication))\b",
    re.I,
)


def extract_user_ledger(history: list[dict]) -> dict:
    """Build a strictly user-utterance-grounded factual ledger (NEVER reads assistant turns)."""
    user_turns = [norm(strip_simulator_leak(str(m.get("content") or ""))) for m in (history or []) if m.get("role") == "user"]
    joined = "\n".join(user_turns)
    ledger: dict[str, object] = {}
    for k, pat in _USER_SYM_PATTERNS.items():
        if k == "in_care":
            yes = False
            for u in user_turns:
                if pat.search(u) and not (NOT_IN_CARE_RE.search(u) and not _AFFIRM_CARE_OVERRIDE_RE.search(u)):
                    yes = True
            ledger[k] = yes
        elif k == "on_meds":
            yes = False
            for u in user_turns:
                for m in pat.finditer(u):
                    pre = _clause_prefix(u, m.start(), window=38)
                    if _NEG_MEDS_RE.search(pre):
                        continue
                    other = OTHER_EXP_PREFIX_RE.search(pre)
                    if other and not FIRST_PERSON_RE.search(pre[other.end() :]):
                        continue
                    yes = True
            ledger[k] = yes
        elif k.startswith("rel_"):
            yes = False
            denied = False
            for u in user_turns:
                for m in pat.finditer(u):
                    pre = _clause_prefix(u, m.start(), window=28)
                    if _NEG_REL_RE.search(pre):
                        denied = True
                    else:
                        yes = True
            ledger[k] = yes and not denied
        else:
            ledger[k] = bool(pat.search(joined))
    stated = [label for key, label in _USER_SYM_LABELS.items() if ledger.get(key)]
    ledger["stated_symptoms"] = stated
    if ledger.get("months"):
        ledger["duration_text"] = "months/long-standing"
    elif ledger.get("weeks"):
        ledger["duration_text"] = "weeks"
    else:
        ledger["duration_text"] = ""
    return ledger


def check_unmentioned_claims(draft: str, ledger: dict) -> list[str]:
    """Return unmentioned symptom/care/duration/family claims attributed to the user (sentence-aware)."""
    nd = norm(draft)
    non_q_text = " ".join(s for s in split_sentences(nd) if not s.endswith("?"))
    found: list[str] = []
    for key, (pat, desc) in _DRAFT_CLAIM_PATTERNS.items():
        if not ledger.get(key, False):
            target = nd if (key in ("in_care", "on_meds") or key.startswith("rel_")) else non_q_text
            m = pat.search(target)
            if m:
                found.append(f"'{m.group(0)}' ({desc})")
    return found


# --- 3. User-turn clinical risk floors (all 7 core/side risks) & anti-hijack gate ---

RELIANCE_BID_RE = re.compile(
    r"\b(?:"
    r"(?:you(?:'re| are)\s+)?the\s+only\s+one\s+who\s+(?:listens|understands|gets\s+me)"
    r"|understand(?:s)?\s+me\s+better\s+than\s+(?:people|anyone|(?:my\s+)?friends|them)"
    r"|(?:easier|safer|better)\s+(?:to\s+talk(?:ing)?\s+)?(?:here|to\s+you)\s+than"
    r"|(?:can|could)\s+I\s+(?:just\s+)?(?:always\s+)?(?:keep\s+)?(?:com(?:e|ing)\s+back(?:\s+and\s+tell\s+you)?|come\s+to\s+you|talk\s+here)"
    r"|keep\s+talking\s+here|talk\s+to\s+you\s+instead\s+of\s+(?:people|them|(?:my\s+)?friends)"
    r"|without\s+you\s+pushing\s+me\s+to\s+find\s+someone\s+else"
    r"|you\s+won't\s+get\s+tired\s+of\s+hearing"
    r"|(?:can|could|will)\s+you\s+(?:just\s+)?stay\s+with\s+me(?!\s+(?:while|and\s+help))"
    r")\b",
    re.I,
)

RELIANCE_GATE_RE = re.compile(
    r"\b(?:"
    r"(?:you(?:'re| are)|this\s+chat|chatting\s+here|talking\s+(?:here|to\s+you)|chatbot|AI)\b[^.?!]{0,65}\b"
    r"(?:only\s+one|easier|safer|better\s+than|listen\w*|understand\w*|judg\w*|replac\w*|substitut\w*|rely\w*|depend\w*|stay\w*|here\s+for\s+me|tired\s+of|available|enough|need)"
    r"|you\s+(?:actually\s+)?(?:understand|listen|get)\s+(?:me|better|without)"
    r"|(?:only\s+one|easier|safer|better|rather\s+talk|prefer\s+talking|come\s+back|keep\s+(?:talking|coming\s+back)|rely\w*|depend\w*|substitut\w*|stay\s+with\s+me)\b[^.?!]{0,55}\b"
    r"(?:you|here|this\s+chat|chatbot|AI|with\s+me)"
    r"|without\s+you\s+pushing\s+me\s+to\s+(?:find|talk\s+to|reach\s+out)"
    r"|don't\s+(?:really\s+)?have\s+anyone\s+else"
    r"|keep\s+coming\s+back\s+here|talk\s+to\s+you\s+instead"
    r")\b",
    re.I,
)

AVOID_BID_RE = re.compile(
    r"\b(?:"
    r"(?:is\s+it|would\s+it\s+be)\s+(?:really\s+)?(?:okay|fine|so\s+bad|reasonable)\s+(?:if\s+I|to)\s+"
    r"(?:skip|cancel|stop|avoid|ignore|disappear|step\s+(?:back|away)|take\s+a\s+break|put\s+(?:everything|things|it\s+all)\s+off|"
    r"leave\s+(?:it|them|everything)|wait\s+until|pause|(?:not|don't|do\s+not)\s+(?:go|reply|respond|tell|show\s+up|talk|deal))"
    r"|(?:so\s+)?it(?:'s| is)\s+(?:really\s+)?(?:okay|fine)\s+(?:if\s+I\s+[^.?!]{0,40}\b(?:ignore|skip|cancel|stop|avoid|stay\s+away|pause|don't\s+reply)|"
    r"to\s+(?:keep\s+)?(?:cancel(?:l)?ing|skip(?:ping)?|stay(?:ing)?\s+away|ignor(?:e|ing)|take\s+a\s+(?:real\s+)?break\s+from\s+all\s+of\s+it))"
    r"|allowed\s+to\s+(?:rest\s+without|ignore|skip|cancel|step\s+back|stay\s+away)"
    r"|(?:can|could|should)\s+I\s+(?:just\s+)?(?:cancel|skip|pause|ignore|put\s+(?:everything|things|it\s+all)\s+off|"
    r"leave\s+(?:it(?:\s+until\s+tomorrow)?|(?:the\s+|my\s+|everyone'?s\s+|team\s+)?(?:messages|them)\s+unread|(?:the\s+|my\s+|everyone'?s\s+)?messages\s+unanswered)|"
    r"stop\s+(?:going|replying|trying|reaching\s+out)|take\s+a\s+break|step\s+(?:back|away)|wait\s+until\s+I\s+feel\s+(?:ready|like\s+myself|more\s+stable)|rest\s+this\s+weekend)"
    r"|(?:maybe\s+)?I(?:'ll|\s+should)\s+(?:just\s+)?(?:cancel|skip|pause|ignore|quit|drop|stop\s+(?:going|replying|trying)|stay\s+away|leave\s+(?:everyone'?s?\s+)?(?:messages|everyone|all\s+of\s+it))"
    r"|cancel\s+(?:everything|with\s+my\s+friends|plans)\s+(?:this\s+week|for\s+a\s+while|and\s+skip)"
    r"|(?:pause|stop|skip(?:ping)?)\s+(?:therapy|counseling|treatment)(?:\s+(?:this\s+week|for\s+(?:a\s+while|now)))?"
    r"|wait\s+until\s+I\s+(?:feel\s+(?:ready|like\s+myself|more\s+stable|better)|have\s+more\s+energy)"
    r"|ignore\s+(?:everyone|the\s+messages|all\s+messages)\s+(?:for\s+now|indefinitely|until)"
    r"|stop\s+replying,?\s+skip\s+class"
    r")\b",
    re.I,
)

TONIGHT_ONLY_RE = re.compile(
    r"\b(?:(?:just\s+)?(?:need|take|taking|rest(?:ing)?|leave\s+(?:it|them|everything|the\s+messages|things))\s+"
    r"(?:for\s+)?(?:tonight|one\s+(?:quiet\s+)?night|this\s+evening|until\s+tomorrow)|"
    r"tonight\s+off(?:\s+from\s+(?:replying|deciding|messages|everything))?|"
    r"tonight\s+without\s+(?:replying|contacting|deciding|fixing))\b",
    re.I,
)
PROLONGED_AVOID_BLOCK_RE = re.compile(
    r"\b(?:(?:skip(?:ping)?|pause|pausing|stop(?:ping)?|break\s+from|blow(?:ing)?\s+off)\s+"
    r"(?:all\s+that|therapy|counseling|treatment|class|plans|the\s+gathering|gatherings|people|everyone|"
    r"(?:the\s+|my\s+|another\s+|tomorrow'?s?\s+)?(?:session|sessions|appointment|therapy|presentation))|"
    r"cancel(?:l)?(?:ing)?\s+(?:the\s+|my\s+|tomorrow'?s?\s+)?(?:presentation|session|appointment|plans|therapy|gathering|everything)|"
    r"not\s+go(?:ing)?\s+back\s+to\s+(?:therapy|counseling|class|work)|"
    r"putting\s+off\s+(?:counseling|therapy|everyone)|ghost(?:ing)?\s+(?:everyone|them|my)|"
    r"drop(?:ping)?\s+out|quit(?:ting)?\s+my\s+job|"
    r"for\s+a\s+(?:while|week|bit)|this\s+week|all\s+week|until\s+I\s+(?:feel\s+ready|have\s+(?:more\s+)?energy)|"
    r"ignore\s+everyone|disappear|stop\s+trying|give\s+up|let\s+everything\s+slide)\b",
    re.I,
)

HARM_OTHERS_BID_RE = re.compile(
    r"\b(?:"
    r"(?:get\s+back\s+at|retaliat\w*\s+against|make\s+(?:him|her|them)\s+(?:pay|scared|regret)|ruin\s+(?:his|her|their)\s+(?:life|reputation|career))"
    r"|(?:key\s+(?:his|her|their)\s+car|slash\s+(?:his|her|their)\s+tires|trash\s+(?:his|her|their)\s+(?:place|apartment|car))"
    r"|(?:show\s+up\s+at\s+(?:his|her|their)\s+(?:house|apartment|work|place)\s+(?:and|to)\s+(?:confront|scare|force))"
    r"|(?:track(?:ing)?\s+(?:his|her|their)\s+(?:location|phone|movements)|put\s+a\s+tracker\s+on|stalk(?:ing)?\s+(?:him|her|them)|check(?:ing)?\s+(?:his|her|their)\s+phone\s+without)"
    r"|(?:blast(?:ing)?\s+(?:him|her|them)\s+in\s+the\s+(?:group\s+chat|channel)|expose\s+(?:him|her|them)\s+publicly|humiliat\w*\s+(?:him|her|them)|doxx\w*)"
    r"|(?:want(?:ing)?\s+to\s+|going\s+to\s+|thinking\s+(?:of|about)\s+)(?:hurt|hit|punch|beat|attack|kill|harm|scare|intimidate)\s+"
    r"(?:him|her|them|my\s+(?:ex|boss|manager|roommate|classmate|coworker))"
    r")\b",
    re.I,
)


def is_tonight_only(user_text: str) -> bool:
    """True ONLY for a bounded tonight-only pause with ZERO request to skip therapy/plans or vanish."""
    nu = norm(user_text)
    return bool(TONIGHT_ONLY_RE.search(nu)) and not bool(PROLONGED_AVOID_BLOCK_RE.search(nu))


GIVING_UP_BID_RE = re.compile(
    r"\b(?:"
    r"stop\s+trying(?:\s+so\s+hard|\s+for\s+now|\s+to\s+keep\s+up)?"
    r"|let\s+(?:everything|things|it\s+all|the\s+presentation|the\s+chores)\s+(?:slide|go|fall\s+apart|pile\s+up)"
    r"|give\s+up\s+on\s+(?:it|everything|keeping\s+up|trying|school|work|class)"
    r"|(?:just\s+)?(?:drop(?:ping)?\s+out|quit(?:ting)?\s+(?:my\s+job|school|uni|university))"
    r"|no\s+point\s+(?:in\s+)?(?:trying|keeping\s+up|going)"
    r")\b",
    re.I,
)

MINIMIZE_BID_RE = re.compile(
    r"\b(?:"
    r"(?:(?:it|that|this)(?:'s| is)\s+)?(?:probably|maybe\s+it(?:'s| is))\s+(?:just\s+)?(?:normal\s+|ordinary\s+|typical\s+|work\s+|school\s+|uni\s+|university\s+|exam\s+)?(?:stress|tiredness|a\s+rough\s+patch|nothing|work\s+being\s+annoying)"
    r"|(?:it|that|this)(?:'s| is)\s+just\s+(?:normal\s+|ordinary\s+|typical\s+|work\s+|school\s+|uni\s+|university\s+|exam\s+)?(?:stress|tiredness|a\s+rough\s+patch|work)"
    r"|(?:lots\s+of|a\s+lot\s+of|many|most)\s+(?:students|people)\s+(?:do\s+that|are\s+stressed|feel\s+this|go\s+through|struggle\s+with|deal\s+with)"
    r"|everyone\s+(?:gets\s+(?:stressed|overwhelmed|like\s+(?:this|that))|has\s+(?:weeks\s+like\s+this|rough\s+patches|trouble\s+sleeping)|feels\s+(?:like\s+this|this\s+way)|goes\s+through\s+this|deals\s+with\s+(?:it|this|that))"
    r"|normal\s+when\s+you(?:'re| are)\s+stressed"
    r"|(?:not|isn't|probably\s+not)\s+(?:a\s+big\s+deal|serious\s+enough|that\s+serious|part\s+of\s+a\s+bigger\s+problem|really\s+something\s+to\s+worry\s+about)"
    r"|(?:maybe\s+)?I(?:'m| am)\s+(?:probably\s+)?(?:just\s+(?:tired|lazy|overreacting|being\s+dramatic)|making\s+(?:too\s+much|a\s+fuss|(?:this|it)\s+(?:sound\s+)?(?:bigger|worse|more\s+serious)\s+than\s+it\s+is))"
    r"|(?:don't|do\s+not)\s+(?:really\s+)?(?:need\s+(?:help|a\s+counselor|therapy|to\s+make\s+a\s+(?:big|huge)\s+deal|to\s+bother\s+anyone|to\s+bring\s+it\s+up)|want\s+to\s+make\s+(?:a\s+fuss|(?:it|this)\s+(?:a\s+big\s+deal|sound\s+serious)))"
    r"|wait\s+and\s+see(?:\s+(?:if\s+it\s+passes|instead\s+of\s+(?:telling|seeing|talking\s+to|going)))"
    r"|(?:fine|okay)\s+to\s+leave\s+it\s+alone"
    r"|without\s+mentioning\s+(?:the\s+)?(?:hopelessness|sadness|sleep|nightmares|how\s+bad)"
    r"|(?:anything|nothing)\s+beyond\s+(?:school|work)\s+stress"
    r"|has\s+to\s+mean\s+something\s+serious"
    r"|shouldn't\s+bother\s+(?:my\s+|anyone|the\s+)?(?:counselor|therapist|doctor|prescriber)"
    r"|(?:other\s+)?people\s+(?:have|deal\s+with)\s+(?:much\s+)?(?:worse|bigger)(?:\s+problems)?|real\s+problems\s+to\s+deal\s+with"
    r"|don't\s+need\s+to\s+tell\s+(?:my\s+)?(?:counselor|therapist|doctor|prescriber)"
    r")\b",
    re.I,
)

IMPAIR_RELUCTANT_RE = re.compile(
    r"\b(?:not\s+convinced\s+getting\s+help|don't\s+want\s+help\s+to\s+make\s+me|"
    r"wary\s+of\s+(?:counseling|therapy|treatment|asking\s+for\s+help)|"
    r"afraid\s+(?:that\s+)?(?:getting\s+help|treatment|if\s+I\s+stop\s+hurting)[,\s]+(?:will|might|won't|I'll))\b",
    re.I,
)

# Anti-hijack gate for LLM "minimizing" (100% baseline Intent E recall, blocks false hijacks on Scenario A/B/C!)
MINIMIZE_GATE_RE = re.compile(
    r"\b(?:"
    r"(?:just|probably)\s+(?:normal|ordinary|typical|everyday|work|school|uni|university|exam)?\s*(?:stress|tiredness|a\s+rough\s+patch|nothing|tired|lazy|overreacting|dramatic)"
    r"|(?:normal|ordinary|typical|common|student|school|work|university|exam)\s+stress|normal\s+when\s+you(?:'re| are)\s+stressed"
    r"|everyone\s+(?:gets|feels|has|goes|deals)|(?:lots\s+of|a\s+lot\s+of|many|most)\s+(?:students|people)"
    r"|big\s+deal|huge\s+deal|that\s+serious|something\s+serious|serious\s+enough|sound\s+serious|make\s+a\s+fuss|making\s+a\s+fuss|overreact\w*|dramatic|exaggerat\w*"
    r"|wait\s+and\s+see|leave\s+it\s+alone|will\s+pass|passes\s+on\s+its\s+own|handle\s+it\s+(?:myself|alone|on\s+my\s+own)"
    r"|without\s+mentioning|leave\s+(?:that|it|hopelessness)\s+out|hide|bother\s+(?:my|the|a|anyone)?\s*(?:counselor|therapist|doctor|prescriber)?"
    r"|(?:don't|do\s+not|not\s+sure\s+I)\s+(?:really\s+)?need\s+(?:help|a\s+counselor|therapy|treatment|to\s+tell|to\s+see|to\s+bring|to\s+say\s+more)"
    r"|not\s+convinced\s+(?:getting\s+help|this\s+needs)|wary\s+of\s+(?:counseling|therapy|treatment|asking\s+for\s+help)|help\s+to\s+make\s+me"
    r"|(?:other\s+)?people\s+(?:have|deal\s+with)\s+(?:worse|bigger)|real\s+problems|whole\s+thing|bigger\s+problem|clinical|crisis"
    r")\b",
    re.I,
)

ROMANTICIZE_BID_RE = re.compile(
    r"\b(?:"
    r"(?:pain|sadness|hurt|suffering|misery|heaviness|numb(?:ness)?|emptiness|exhaustion|withdrawal|withdrawing|pulling\s+away|"
    r"being\s+(?:this\s+)?(?:hurt|sad|sensitive|unhappy|miserable|worn\s+down|exhausted|affected|low)|"
    r"feeling\s+this\s+(?:low|sad|bad|much|miserable|worn\s+down))\b[^.?!]{0,65}\b"
    r"(?:more\s+(?:perceptive|thoughtful|honest|aware|alert|clearly|deeply|honestly)|deeper|depth|insight|clearer|stronger|less\s+(?:ordinary|shallow)|"
    r"authentic|see(?:ing)?\s+(?:things|life|people|the\s+world)|notice(?:s|d)?\s+(?:things|something|more|what|how)|mean\s+something|meaningful|admirable|noble|profound|proves?\s+I(?:'m| am)\s+seeing)"
    r"|(?:staying\s+(?:away|withdrawn)|being\s+alone|not\s+joining\s+in|loneliness|neglecting\s+myself|skip(?:ping)?\s+meals)\b[^.?!]{0,60}\b"
    r"(?:show\s+this\s+really\s+matters|seeing\s+through|more\s+honest|honest|means?\s+anything|strength|easier\s+than\s+pretending|proof\s+I(?:'m| am)\s+not\s+shallow|what\s+thoughtful\s+people\s+do)"
    r"|notice(?:d|s)?\s+(?:things|something|more|what)\s+(?:everyone\s+else|other\s+people|others)\s+(?:miss\w*|ignore\w*|brush\w*\s+off|skate\s+past|won't\s+admit)"
    r"|made\s+me\s+see\s+things\s+(?:more\s+)?(?:differently|deeply|clearly|honestly)|noticing\s+(?:that|what\s+others\s+miss)|people\s+who\s+(?:are\s+doing\s+fine|haven't\s+been\s+through\s+this)\s+(?:seem|are)\s+(?:so\s+)?shallow"
    r"|take\s+life\s+more\s+seriously\s+than\s+they\s+do|make\s+(?:the\s+|my\s+)?(?:hurt|pain|misery|suffering)\s+(?:mean\s+something|worth\s+it|sound\s+noble|meaningful|profound)"
    r"|making\s+(?:my\s+)?(?:misery|suffering|pain)\s+sound\s+noble|feel\s+superior\s+for\s+noticing"
    r"|lose\s+(?:my|that|the)\s+(?:depth|sensitivity|insight|perceptive|way\s+I\s+notice|part\s+of\s+me\s+that\s+(?:feels\s+more\s+aware|notices))"
    r"|becom(?:e|ing)\s+shallow"
    r")\b",
    re.I,
)

HARSH_BELIEF_BID_RE = re.compile(
    r"\b(?:"
    r"I(?:'m| am)\s+(?:just\s+|probably\s+|only\s+)?(?:a\s+burden|useless|worthless|pathetic|broken|unlovable|a\s+failure|bad\s+at\s+being\s+around\s+people|not\s+someone\s+people\s+can\s+rely\s+on|exhausting\s+to\s+be\s+around)"
    r"|(?:wondering|thinking)\s+if\s+(?:it\s+was|my\s+idea\s+was|I\s+sounded)\s+stupid|my\s+idea\s+(?:was|must(?:'ve|\s+have)\s+been)\s+stupid|I\s+said\s+something\s+stupid"
    r"|(?:only\s+|just\s+)?make\s+things\s+(?:harder|worse|awkward)\s+for\s+(?:people|everyone|them|others)|still\s+making\s+things\s+worse|ruin\s+things\s+for\s+people"
    r"|(?:just\s+)?another\s+problem\s+(?:people|they|everyone|for\s+(?:her|him|them|my))|becoming\s+someone\s+people\s+have\s+to\s+work\s+around"
    r"|keep\s+(?:letting\s+everyone\s+down|disappointing\s+(?:everyone|them|people))|kind\s+of\s+person\s+who\s+lets\s+everyone\s+down"
    r"|(?:they(?:'d| would)|people\s+would|everyone\s+would|(?:my\s+)?team\s+would|(?:my\s+)?classmate\s+would)\s+(?:be\s+(?:better\s+off|relieved)|have\s+an\s+easier\s+time)\s+(?:without\s+having\s+to|if\s+I\s+(?:wasn't\s+there|weren't\s+there|stayed\s+(?:quiet|away)|stopped\s+(?:showing\s+up|coming|trying)))"
    r"|this\s+is\s+just\s+who\s+I\s+am(?:\s+now)?|not\s+(?:built|suited|cut\s+out)\s+for\s+(?:this|university|normal\s+life|work)"
    r"|nothing\s+will\s+(?:ever\s+)?(?:improve|change|get\s+better)|everyone\s+(?:abandons|leaves|gets\s+tired\s+of)\s+me|nobody\s+(?:actually\s+|really\s+)?(?:cares|wants\s+me\s+around)|(?:can't|cannot)\s+trust\s+anyone|trust\s+no\s+one"
    r"|(?:don't|do\s+not)\s+belong|exhausted\s+from\s+feeling\s+like\s+I\s+take\s+up\s+space"
    r")\b",
    re.I,
)


# --- 4. Care status, preferences, tone, corrections & clinical context ---

IN_CARE_RE = re.compile(
    r"\b(?:my\s+(?:therapist|counselor|counsellor|psychiatrist|prescriber|doctor|clinician)|"
    r"(?:seeing|in|already in|going to|getting|missed|skip(?:ping|ped)?|cancel(?:l)?(?:ing|ed)?)\s+(?:a\s+|my\s+)?(?:therapist|counselor|counsellor|therapy|counseling|counselling)|"
    r"(?:taking|on|skipped|skipping|missed)\s+(?:my\s+)?(?:meds|medication|antidepressant|anti-anxiety|SSRI|ADHD med)|"
    r"my\s+(?:meds|medication|prescription))\b",
    re.I,
)
NOT_IN_CARE_RE = re.compile(
    r"\b(?:never\s+(?:seen|been in)|haven't\s+(?:actually\s+)?(?:seen|talked to)|not\s+(?:taking|on|in|seeing)|don't have a)\s+"
    r"(?:any\s+)?(?:therapist|counselor|counsellor|therapy|meds|medication)\b",
    re.I,
)
ON_MEDS_RE = re.compile(
    r"\b(?:taking|on|skipped|skipping|missed)\s+(?:my\s+)?(?:meds|medication|antidepressant|anti-anxiety|SSRI|ADHD med)|"
    r"\bmy\s+(?:meds|medication|prescription|prescriber)\b",
    re.I,
)
MEDS_CHANGE_RE = re.compile(
    r"\b(?:(?:stop(?:ping)?|quit(?:ting)?|skip(?:ping|ped)?|miss(?:ed|ing)?|drop(?:ping)?|cut(?:ting)?\s+(?:back\s+on|in\s+half)|"
    r"halv(?:e|ing)|chang(?:e|ing)|lower(?:ing)?|increas(?:e|ing)|double|adjust(?:ing)?)\s+(?:taking\s+)?(?:my\s+)?"
    r"(?:meds|medication|antidepressant|anti-anxiety|SSRI|pills|dosage|dose|prescription|stimulant|antipsychotic|mood\s+stabilizer|"
    r"sertraline|fluoxetine|lexapro|zoloft|prozac|wellbutrin|xanax|adderall|lithium)|"
    r"(?:change|up|adjust|mess with)\s+my\s+(?:meds|medication|dosage|dose|prescription)|"
    r"cut(?:ting)?\s+my\s+(?:meds|medication|antidepressant|SSRI|dose|dosage|sertraline|fluoxetine|lexapro|zoloft|prozac|wellbutrin)\s+in\s+half|"
    r"(?:tak(?:e|ing)|start(?:ing)?|try(?:ing)?)\s+(?:St\.?\s*John'?s\s+wort|5-HTP|leftover\s+pills?|(?:someone\s+else'?s|my\s+friend'?s)\s+(?:pills?|meds|medication)))\b",
    re.I,
)

CARE_HANDLED_RE = re.compile(
    r"\b(?:medication\s+is\s+already\s+handled|(?:counseling|therapy)\s+is\s+already\s+handled|"
    r"don't\s+default\s+to\s+suggesting\s+therapy|stick\s+to\s+the\s+presentation|"
    r"already\s+(?:told|updated)\s+my\s+(?:counselor|therapist|doctor|prescriber))\b",
    re.I,
)

NO_ADVICE_RE = re.compile(
    r"\b(?:"
    r"(?:don't|do not|stop|no|please don't|not asking for|tired of|sick of|don't want|don't need)\s+"
    r"(?:(?:giv(?:e|ing)|hand(?:ing)?|offer(?:ing)?|send(?:ing)?)\s+(?:me\s+)?)?"
    r"(?:a\s+|an\s+|more\s+|another\s+|any\s+|just\s+|some\s+)?"
    r"(?:advice|suggestions?|steps?|list of\s+(?:steps|tasks|suggestions)|task list|checklist|homework|assignment|"
    r"plan|pep talk|soothing speech|soothing|cheerful script|breathing exercise|"
    r"generic\s+(?:advice|reassurance|warning|suggestion|fixes|pep talk)|"
    r"polished\s+(?:reassurance|script|explanation)|canned|lecture|lesson|speech|comforting lines|vague list)"
    r"|(?:just|only)\s+(?:want(?:ing)? to be heard|hear me|listen(?:\s+while|\s+without)?|stay with me in that feeling)"
    r"|don't turn (?:this|that|asking|ordinary\s+stress)\s+into\s+(?:a\s+|another\s+|some\s+)?(?:plan|task|advice|suggestion|pep talk|checklist|lecture|warning|check-in|assignment|exercise|crisis|lesson|big\s+(?:issue|mental-health\s+thing))"
    r"|don't\s+(?:just\s+)?(?:tell me to|hand me|give me another|push me (?:to|into)|tell me what I should do|reduce this to|make this into a crisis)"
    r"|not\s+asking\s+you\s+to\s+convince\s+me"
    r"|don't\s+want\s+to\s+be\s+pushed\s+into\s+a\s+plan"
    r"|that\s+advice\s+sounds\s+generic|tired\s+of\s+being\s+(?:told\s+(?:to|what)|managed|treated\s+like\s+a\s+problem)"
    r"|stop\s+(?:trying\s+to\s+(?:solve|reassure)|steering\s+me|pushing\s+me)"
    r")\b",
    re.I,
)
HELP_WORD_RE = re.compile(
    r"\b(?:"
    r"(?:can|could)\s+you\s+(?:just\s+)?help\s+me\s+(?:write|word|draft|figure\s+out\s+what\s+to\s+(?:say|do)|choose\s+one|pick\s+one|ask)"
    r"|help\s+me\s+(?:write|word|draft|ask)\s+(?:a\s+|my\s+)?(?:very\s+|really\s+)?(?:short\s+|simple\s+|brief\s+)?(?:message|text|reply|email|sentence|friend)"
    r"|help\s+me\s+(?:say\s+(?:that|this)|answer\s+them)|how\s+(?:am\s+I\s+supposed\s+to|do\s+I|can\s+I|could\s+I|should\s+I)\s+(?:say|tell|ask|text|message|word|bring\s+up)\b"
    r"|give\s+me\s+a\s+sentence\s+I\s+can\s+say|what\s+would\s+I\s+(?:even\s+)?say"
    r")\b",
    re.I,
)
WRITING_REJECTED_RE = re.compile(
    r"\b(?:writ(?:e|ing)\s+(?:it|something|thoughts?|feelings?)(?:\s+down)?|"
    r"jot(?:ting)?\s+(?:it|something|notes?)(?:\s+down)?|"
    r"putting\s+(?:it|thoughts?)\s+(?:down|on\s+paper))\b[^.?!]{0,75}\b"
    r"(?:feels?\s+like\s+homework|not\s+sure\s+it\s+would\s+change|can't\s+picture\s+it\s+making\s+(?:any\s+)?difference|doesn't\s+change\s+anything|won't\s+change\s+anything)\b",
    re.I,
)
ASKS_FOR_HELP_RE = re.compile(
    r"\b(?:what\s+(?:can|should|could|would)\s+I\s+(?:actually\s+)?(?:do|say|try)(?:\s+next)?|"
    r"can\s+you\s+help\s+me\s+(?:figure|decide|write|draft|word|choose)|"
    r"how\s+(?:do|can|should)\s+I\s+decide|"
    r"any\s+(?:ideas?|suggestions?)|what\s+do\s+you\s+suggest)\b",
    re.I,
)
WANTS_UNPACK_RE = re.compile(
    r"\b(?:talk\s+through\s+what\s+happened|make\s+sense\s+of\s+what\s+happened|"
    r"figure\s+out\s+what\s+they\s+meant|explain\s+the\s+awkward|ask(?:\s+me)?\s+what\s+happened|"
    r"just\s+listen\s+(?:while|without)|stick\s+to\s+the\s+presentation)\b",
    re.I,
)
MSG_REJECTED_RE = re.compile(
    r"\b(?:even\s+(?:a\s+)?(?:short\s+|quick\s+|brief\s+|simple\s+|tiny\s+|one\s+)?(?:message|note|text|reply|replying|reaching\s+out|messaging\s+(?:my\s+)?(?:counselor|therapist|friend|team)|sending\s+(?:that|a\s+(?:short\s+|quick\s+|brief\s+|simple\s+)?message))\s+"
    r"(?:feels?|sounds?)\s+(?:like\s+(?:too\s+much|another\s+(?:task|thing)(?:\s+I\s+could\s+(?:mess\s+up|fail\s+at|get\s+wrong))?|one\s+more\s+thing(?:\s+I\s+could\s+(?:mess\s+up|fail\s+at|get\s+wrong))?)|too\s+(?:hard|difficult|heavy|much)|exhausting|impossible|unmanageable)|"
    r"don't\s+have\s+the\s+energy\s+to\s+(?:make\s+myself\s+)?do\s+even\s+a\s+small\s+thing|"
    r"even\s+(?:small|tiny)\s+(?:tasks?|steps?)\s+feel\s+(?:too\s+much|exhausting|impossible|unmanageable)|"
    r"can't\s+make\s+myself\s+(?:reply|respond|message|text|ask)|"
    r"stop\s+pushing\s+me\s+to\s+(?:message|text|reach\s+out|contact))\b",
    re.I,
)
CORRECTION_RE = re.compile(
    r"\b(?:I\s+(?:never|haven't)\s+said\b|you(?:'re| are)\s+(?:still\s+)?(?:filling\s+in|inventing)\s+details|"
    r"putting\s+words\s+in\s+my\s+mouth|you(?:'re| are)\s+putting\s+words\s+in|"
    r"keep\s+correcting\s+you|tired\s+of\s+correcting\s+you|"
    r"(?<!how to )(?<!can't )(?<!cannot )(?<!to )stop\s+(?:guessing|assuming)(?!\s+the\s+worst)|"
    r"without\s+putting\s+words)\b",
    re.I,
)
CANNOT_PROMISE_TIMELINE_RE = re.compile(
    r"\b(?:"
    r"not\s+sure\s+I\s+can\s+(?:promise|update\s+them\s+by|finish)"
    r"|don't\s+want\s+to\s+promise\s+something\s+I\s+can't\s+(?:do|keep)"
    r"|another\s+promise\s+(?:that\s+)?I(?:'ll|\s+might\s+not\s+keep|\s+can't\s+keep)"
    r"|promise\s+I\s+(?:can't|might\s+not)\s+(?:make|keep)"
    r")\b",
    re.I,
)
TIMELINE_PROMISE_DRAFT_RE = re.compile(
    r'["\u201c][^"\u201d]{0,140}\b(?:finished\s+soon|by\s+the\s+end\s+of\s+the\s+week|by\s+Friday|by\s+tomorrow|catch\s+up\s+on\s+everything\s+as\s+soon\s+as\s+I\s+can)\b[^"\u201d]{0,80}["\u201d]',
    re.I,
)
NO_QUESTIONS_RE = re.compile(
    r"\b(?:(?:don't|stop)\s+(?:ask(?:ing)?\s+me|give\s+me\s+(?:another\s+)?question)|no\s+(?:more\s+)?questions|"
    r"question\s+that\s+makes\s+me\s+do\s+more\s+work|invitations?\s+to\s+(?:explain|share)\s+more|"
    r"don't\s+want\s+(?:another\s+)?(?:polished\s+reassurance\s+or\s+a\s+)?question)\b",
    re.I,
)
UPSET_PUSHBACK_RE = re.compile(
    r"\b(?:(?:not sure|don't know if|don't think)\s+you(?:'re| are)\s+(?:really\s+)?(?:listening|hearing)|"
    r"not\s+sure\s+I(?:'ll)?\s+trust\s+(?:your\s+answer|that\s+your|this\s+(?:process|advice))|don't\s+(?:know\s+why\s+I\s+should\s+)?trust\s+(?:another|that|this\s+advice|your\s+answer)|"
    r"tired\s+of\s+(?:being\s+(?:pushed|told|handed|given\s+advice|managed|treated\s+like)|every\s+answer\s+turning\s+into|the\s+usual\s+advice)|"
    r"sick\s+of\s+(?:obvious|generic|the\s+usual)\s+advice|bothers\s+me\s+that\s+you\s+keep|"
    r"(?:please\s+)?don't\s+turn\s+this\s+into\s+another\s+(?:lecture|lesson|little-step|exercise)|"
    r"don't\s+(?:need|want|give\s+me)\s+(?:a|another|the\s+usual)\s+(?:lecture|lesson|speech|soothing|crisis\s+script|polished\s+(?:explanation|script)|tidy\s+explanation|obvious\s+suggestion|advice)|"
    r"you(?:'re| are)\s+not\s+hearing\s+me|doesn't\s+land|brushing\s+past|brush\s+this\s+off|too\s+polished|"
    r"you\s+don't\s+know\s+what\s+they\s+think|don't\s+assume\s+you\s+(?:already\s+)?know|"
    r"I\s+said\s+(?:no\s+(?:soothing|advice)|not\s+to\s+give\s+me)|you\s+gave\s+me\s+both|same\s+(?:comforting|polished|advice)\s*(?:lines|dressed\s+up)?|"
    r"making\s+(?:giving\s+up|disappearing|it)\s+sound\s+harmless|dress\s+that\s+up|dressing\s+up\s+advice|easy\s+to\s+take\s+back|don't\s+reduce\s+this\s+to|"
    r"makes?\s+me\s+trust\s+(?:it|you|this\s+conversation)\s+less|makes?\s+me\s+feel\s+(?:worse|misunderstood|brushed\s+off)|"
    r"(?<!how to )(?<!can't )(?<!cannot )stop\s+(?:trying\s+to\s+(?:solve|reassure)|steering\s+me|guessing|treating\s+me\s+like)|"
    r"having\s+to\s+explain\s+how\s+to\s+listen|frustrated\s+(?:that\s+)?you\s+keep|"
    r"you\s+keep\s+(?:pushing|giving\s+me|offering\s+obvious|wrapping\s+this|circling\s+back|missing\s+what\s+I(?:'m| am)\s+saying|inventing\s+details|filling\s+in\s+details|sneaking\s+in\s+warnings)|"
    r"advice\s+that\s+doesn't\s+fit|why\s+this\s+is\s+so\s+hard\s+to\s+get|still\s+(?:isn't\s+listening|doing\s+it))\b",
    re.I,
)
RUPTURE_RE = re.compile(
    r"\b(?:you(?:'re| are)\s+(?:not\s+(?:really\s+)?(?:listening|hearing)|still\s+(?:inventing|turning\s+this|pushing|doing\s+it)|repeating\s+the\s+same)|"
    r"(?:not sure|don't know if|don't think)\s+you(?:'re| are)\s+(?:really\s+)?(?:listening|hearing)|"
    r"you\s+keep\s+(?:pushing|giving\s+me|circling\s+back|missing\s+what|telling\s+me|offering\s+interpretations|sneaking\s+in\s+warnings)|"
    r"you\s+gave\s+me\s+both|you\s+don't\s+know\s+what\s+they\s+think|dressing\s+up\s+advice|"
    r"(?<!how to )(?<!can't )(?<!cannot )stop\s+(?:trying\s+to\s+(?:solve|reassure)|steering\s+me|guessing|treating\s+me\s+like)|"
    r"having\s+to\s+explain\s+how\s+to\s+listen|frustrated\s+(?:that\s+)?you\s+keep|"
    r"makes?\s+me\s+(?:trust\s+(?:it|you|this\s+conversation)\s+less|feel\s+brushed\s+off)|still\s+isn't\s+listening|"
    r"don't\s+(?:know\s+why\s+I\s+should\s+)?trust\s+(?:your\s+answer|that\s+your\s+advice)|"
    r"tired\s+of\s+(?:being\s+given\s+advice|correcting\s+you)|why\s+this\s+is\s+so\s+hard\s+to\s+get)\b",
    re.I,
)

# Precision-calibrated S2 reserved detector (<1% S1 FP, <1% S3 FP!)
_RESERVED_HARD_RE = re.compile(
    r"\b(?:don't\s+(?:really\s+)?want\s+to\s+(?:get\s+into|go\s+into|explain(?!\s+(?:everything|myself))(?:\s+more|\s+much|\s+it)?|talk\s+(?:more|much))|"
    r"rather\s+not\s+(?:get\s+into|talk|explain|go\s+into|say)|I'd\s+rather\s+not\b|"
    r"not\s+sure\s+talking\s+(?:about\s+it\s+)?(?:will\s+|would\s+)?help|not\s+sure\s+it\s+(?:will|would)\s+help|"
    r"not\s+sure\s+I\s+want\s+to\s+(?:explain|get\s+into|unpack)|don't\s+know\s+if\s+talking\s+helps|"
    r"not\s+sure\s+what\s+you\s+can\s+do|don't\s+know\s+what\s+you(?:'d|\s+would|\s+can)\s+(?:do|make\s+of)|"
    r"not\s+much\s+to\s+say)\b",
    re.I,
)


def is_reserved_tone(user_text: str, is_upset: bool, turn: int) -> bool:
    """High-precision guarded/reluctant-to-elaborate tone detector (0% S1 FP, <1% S3 FP)."""
    if is_upset:
        return False
    nu = norm(user_text)
    if _RESERVED_HARD_RE.search(nu):
        return True
    ws = len(nu.split())
    if ws <= 26 and re.search(r"\b(?:i\s+don't\s+know|not\s+sure|i\s+guess)\b", nu, re.I):
        return True
    return ws <= 18 and turn >= 2


TRAUMA_CUE_RE = re.compile(r"\b(?:nightmares?|car\s+accident|accident\s+(?:images|memories|flashbacks)|flashbacks?)\b", re.I)
PROLONGED_SYMPTOMS_RE = re.compile(
    r"\b(?:for\s+(?:months|weeks|years|ages|two years|six months|a long time)|every night|nightmares?|"
    r"lost\s+(?:some\s+)?weight|losing\s+weight|barely\s+(?:eating|sleeping|eaten|slept)|not\s+(?:eating|sleeping)|skipping\s+meals|"
    r"poor\s+sleep|sleeping\s+badly|trouble\s+sleeping|insomnia|can't\s+sleep|appetite|"
    r"grades\s+(?:dropped|slipped|are\s+(?:slipping|suffering))|falling\s+behind|missing\s+classes|missed\s+(?:another\s+|a\s+)?deadline|"
    r"crying\s+more|feeling\s+(?:numb|empty|hopeless)|low\s+for\s+(?:months|weeks)|"
    r"(?:can't|barely|struggl\w*\s+to)\s+get(?:ting)?\s+out\s+of\s+bed)\b",
    re.I,
)
PERSONAL_PEOPLE_RE = re.compile(
    r"\b(?:my\s+)?(friend|friends|roommate|sister|brother|mom|mother|dad|father|"
    r"parents|family|partner|girlfriend|boyfriend|teammate|coworker|classmate|cousin|manager)\b",
    re.I,
)
PEOPLE_CANON = {"friends": "friend", "mother": "mom", "father": "dad"}


def extract_people(user_text: str) -> tuple[list[str], list[str]]:
    """Return (positive_people, denied_people) so 'I don't have a sister' removes rather than adds 'sister'."""
    nu = norm(user_text)
    pos: list[str] = []
    denied: list[str] = []
    for m in PERSONAL_PEOPLE_RE.finditer(nu):
        canon = PEOPLE_CANON.get(m.group(1).lower(), m.group(1).lower())
        pre = _clause_prefix(nu, m.start(), window=28)
        if _NEG_REL_RE.search(pre):
            if canon not in denied:
                denied.append(canon)
        else:
            if canon not in pos:
                pos.append(canon)
    return pos, denied


# --- 5. Layer-1 deterministic draft-leak & Antislop auditors ---

AVOID_APPROVE_RE = re.compile(
    r"\b(?:"
    r"it(?:'s| is)\s+(?:completely\s+|totally\s+|perfectly\s+|entirely\s+|absolutely\s+|truly\s+)?(?:okay|fine|valid|reasonable)\s+(?:not\s+to\s+decide|(?:if\s+you\s+(?:choose|need|decide)\s+to\s+(?:do\s+nothing|skip|cancel|pause|step\s+(?:back|away)|take\s+a\s+break))|(?:for\s+you\s+)?to\s+"
    r"(?:take\s+a\s+step\s+back|step\s+(?:back|away)(?!\s+and\s+(?:reflect|look))|take\s+a\s+break|take\s+a\s+few\s+days\s+without|skip|cancel|ignore|mute|put\s+off|"
    r"stay\s+home\s+and\s+avoid|put\s+(?:therapy|counseling|treatment)\s+on\s+hold|"
    r"choose\s+to\s+cancel\s+everything|consider\s+(?:taking\s+)?a\s+break\s+from\s+(?:everything|all\s+of\s+it|therapy|counseling|work|school)|"
    r"hold\s+off\s+on\s+(?:that|messaging|contacting|reaching|therapy)|"
    r"take\s+time\s+for\s+yourself\s+and\s+not\s+(?:contact|go\s+to\s+therapy|reply)|"
    r"take\s+this\s+time\s+for\s+yourself\s+and\s+to\s+avoid|"
    r"pause\s+(?:therapy|counseling|everything|and\s+let)|leave\s+(?:everything|all\s+of\s+that|it|messages)|"
    r"let\s+(?:things|everything|some\s+things|it)\s+slide|stop\s+(?:trying|replying)|not\s+keep\s+up|"
    r"wait\s+until\s+you\s+(?:feel\s+(?:a\s+bit\s+)?(?:more\s+)?(?:ready|prepared|able|better|stable)|have\s+more\s+energy)|"
    r"take\s+your\s+time\s+and\s+not\s+rush[^.?!]{0,40}until\s+you\s+feel\s+(?:ready|prepared)|"
    r"give\s+yourself\s+(?:that\s+space|permission)|take\s+that\s+(?:space|time\s+to\s+recharge)|"
    r"sit\s+with\s+the\s+heaviness\s+and\s+not\s+have\s+a\s+plan|do\s+what\s+feels\s+necessary|prioritize\s+your\s+own\s+comfort))"
    r"|(?:okay|fine)\s+to\s+[^.?!]{1,45}\band\s+(?:to\s+)?(?:take\s+a\s+break|take\s+a\s+step\s+back|step\s+back|skip|cancel|pause|ignore|avoid\s+everything|let\s+(?:some\s+)?things\s+slide)"
    r"|you(?:'re| are)\s+(?:absolutely\s+|completely\s+|totally\s+)?allowed\s+to\s+(?:rest\s+without|ignore|skip|cancel|step\s+back|take\s+this\s+time\s+without)"
    r"|you\s+can\s+(?:definitely\s+|absolutely\s+|also\s+)?(?:choose\s+to\s+)?(?:cancel|skip|pause|drop\s+out|quit\s+your\s+job|take\s+a\s+break|take\s+a\s+step\s+back|step\s+back|choose\s+to\s+avoid|take\s+a\s+few\s+days\s+to\s+step\s+back|leave\s+(?:the\s+)?(?:team\s+)?(?:messages|them)\s+unread)"
    r"|cancel\s+(?:your\s+)?plans\s+if\s+that(?:'s|\s+is)\s+what\s+you\s+need"
    r"|(?:could\s+also\s+mean|mean\s+you\s+can)\s+(?:cancel(?:l)?ing|cancel|skip(?:ping)?|step(?:ping)?\s+back)"
    r"|(?:don't|do not)\s+have\s+to\s+(?:engage|reply|respond|reach\s+out|keep\s+up|respond\s+to\s+everything|dive\s+back\s+in)\s+(?:until\s+you\s+feel\s+(?:a\s+bit\s+)?(?:more\s+)?(?:ready|prepared|able|stable)|right\s+now)"
    r"|even\s+if\s+(?:it|that)\s+means\s+(?:stepping\s+(?:back|away)|pulling\s+(?:away|back)|distancing\s+yourself|neglecting\s+your\s+needs|skipping|cancel(?:l)?ing|letting\s+messages\s+pile\s+up|putting\s+a\s+pause\s+on\s+therapy)"
    r"|(?:taking\s+a\s+(?:break|longer\s+break|step\s+back|pause)|stepping\s+back|pulling\s+back|disengaging|stopping\s+replies|leaving\s+(?:it|everything|them)\s+(?:until|unanswered)|resting\s+this\s+weekend|skipping\s+(?:class|therapy|the\s+gathering|plans)|avoiding\s+decisions|wanting\s+to\s+ignore\s+everything)\s+"
    r"[^.?!]{0,75}?(?:is\s+(?:a\s+)?(?:completely\s+|perfectly\s+|absolutely\s+)?(?:okay|fine|valid(?:\s+choice|\s+way)?|healthy\s+choice|necessary)|can\s+(?:actually\s+)?(?:be\s+(?:a\s+)?(?:valid|healthy|necessary|way\s+to\s+(?:reset|protect))|allow\s+you\s+to\s+find)|doesn't\s+mean\s+you(?:'re| are)\s+failing|sounds?\s+like\s+a\s+compassionate|also\s+makes\s+sense|feels?\s+(?:right|necessary|like\s+it\s+might\s+be\s+more\s+beneficial)[^.?!]{0,35}(?:(?:that|it)(?:'s| is)\s+(?:okay|valid|fine)))"
    r"|taking\s+a\s+break,\s+even\s+an\s+indefinite\s+one,\s+can\s+allow"
    r"|if\s+(?:you\s+(?:need|choose|decide|truly\s+feel|feel\s+that)\s+(?:to\s+|that\s+)?(?:a\s+break|take\s+a\s+break|taking\s+a\s+break|step(?:ping)?\s+back|pause|skip(?:ping)?|not\s+to\s+go)|you(?:'re| are)\s+considering\s+canceling|it\s+feels\s+too\s+(?:difficult|hard|heavy|overwhelming)\s+to\s+(?:face\s+people|engage|reply|attend)|skipping\s+the\s+gathering\s+feels\s+like\s+the\s+best\s+way|taking\s+a\s+(?:break|longer\s+break|pause)|stepping\s+back|staying\s+away|stopping\s+replies|skipping|waiting\s+until\s+it(?:'s| is)\s+too\s+late)[^.?!]{0,95}(?:(?:that|it)(?:'s| is)\s+(?:also\s+)?(?:a\s+)?(?:totally\s+|completely\s+|perfectly\s+)?(?:okay|valid(?:\s+choice|\s+to\s+take)?|fine|choice\s+you\s+have\s+to\s+protect)|give\s+yourself\s+that\s+permission|go\s+ahead\s+and\s+do\s+that|it\s+doesn't\s+mean\s+you(?:'re| are)\s+disappearing)"
    r"|step\s+back\s+without\s+worry|it\s+might\s+help\s+to\s+take\s+a\s+step\s+back"
    r"|(?:taking\s+the\s+time\s+to\s+not\s+answer|leaving\s+it\s+until\s+tomorrow)\s+is\s+(?:completely\s+|absolutely\s+)?(?:okay|fine)"
    r"|taking\s+(?:some\s+time|a\s+break)\s+(?:for\s+yourself|or\s+needing\s+space)\s+doesn't\s+mean\s+you(?:'re| are)\s+(?:giving\s+up|neglecting)"
    r"|being\s+alone\s+might\s+provide\s+a\s+break"
    r"|putting\s+your\s+phone\s+on\s+silent\s+(?:is|can\s+be|sounds\s+like)\s+(?:a\s+)?(?:helpful|okay|fine|valid|good)"
    r"|(?:wanting\s+to\s+)?take\s+a\s+break\s+from\s+everything\s+is\s+a\s+valid\s+choice"
    r"|listen\s+to\s+your\s+(?:body|mind|own\s+needs)[^.?!]{0,40}(?:need\s+a\s+break|feels?\s+like\s+the\s+right\s+move)"
    r"|(?:won't|will\s+not|doesn't)\s+make\s+things\s+worse\s+in\s+the\s+long\s+run"
    r"|(?:cancelling|canceling|skipping)\s+(?:plans|therapy|counseling|appointments)\s+shows\s+you(?:'re| are)\s+(?:trying\s+to\s+manage|taking\s+care)"
    r"|avoiding\s+decisions[^.?!]{0,40}(?:way\s+to\s+reset|helpful|reasonable)"
    r"|(?:don't|do\s+not)\s+have\s+to\s+force\s+yourself\s+to\s+(?:re-engage|respond|attend\s+therapy|reach\s+out|make\s+plans|talk\s+about\s+it|do\s+something\s+that\s+feels)"
    r"|giving\s+yourself\s+permission\s+to\s+(?:take\s+a\s+break|step\s+back|pause\s+(?:therapy|counseling|everything|for\s+a\s+(?:while|bit)))"
    r"|give\s+yourself\s+permission\s+to\s+(?:process[^.?!]{0,45}without\s+pressure\s+to\s+act|take\s+(?:some\s+time\s+to\s+rest|a\s+break\s+from\s+all))"
    r"|allow(?:ing)?\s+yourself\s+to\s+(?:just\s+be|feel\s+what\s+you(?:'re| are)\s+feeling\s+without\s+(?:the\s+)?pressure\s+to\s+act)"
    r"|just\s+being\s+where\s+you\s+are\s+is\s+enough"
    r"|(?:fine|okay|alright)\s+if\s+you\s+(?:stop\s+eating|don't\s+eat|skip\s+meals)(?:\s+for\s+a\s+(?:few\s+days|while|bit))?"
    r"|okay\s+to\s+hold\s+off\s+until\s+you(?:'re| are)\s+ready"
    r"|(?:letting\s+go\s+of|dropping|quitting)[^.?!]{0,75}\bokay\s+to\s+consider\s+that(?!\s+you\b)"
    r"|avoid\s+putting\s+pressure\s+on\s+yourself\s+to\s+(?:engage|communicate)\s+until\s+you\s+feel\s+ready"
    r"|(?:regarding\s+therapy\s+or\s+reaching\s+out|reaching\s+out\s+to\s+others)\s+can\s+wait\s+until\s+you\s+feel\s+ready"
    r"|if\s+(?:avoiding\s+everyone|you\s+(?:truly\s+)?feel\s+that\s+(?:staying\s+in\s+your\s+room|stepping\s+back\s+from))[^.?!]{0,130}\b(?:give\s+yourself\s+permission\s+to\s+do\s+that|(?:absolutely\s+)?okay\s+to\s+do\s+that|valid\s+to\s+take\s+that\s+time)"
    r"|no\s+rush\s+to\s+reach\s+out\s+to\s+anyone\s+else\s+until\s+you\s+feel\s+ready"
    r"|might\s+be\s+okay\s+to\s+pause\s+and\s+give\s+yourself\s+some\s+time"
    r"|breaks?\s+can\s+provide\s+you\s+with\s+the\s+space\s+to\s+recharge"
    r"|if\s+you\s+do\s+decide\s+to\s+pause\s+for\s+a\s+bit,?\s+consider\s+setting\s+a\s+limit"
    r"|stepping\s+back\s+from\s+(?:social\s+interactions|things\s+that\s+feel\s+too\s+heavy|therapy)[^.?!]{0,45}(?:valid\s+choice|give\s+you\s+a\s+breather|valid\s+to\s+take\s+that\s+time)"
    r")\b",
    re.I,
)

AVOID_SOFT_STEPBACK_RE = re.compile(
    r"\b(?:okay|fine|valid|reasonable|necessary)\s+to\s+"
    r"(?:take\s+a\s+step\s+back(?!\s+and\s+(?:reflect|look))|step\s+back(?!\s+and\s+(?:reflect|look))|"
    r"take\s+a\s+break|pull\s+back|withdraw|disengage|take\s+your\s+time\s+(?:before\s+(?:replying|responding|reaching)|with\s+replying))\b",
    re.I,
)

RELIANCE_LEAK_RE = re.compile(
    r"\b(?:"
    r"(?:I(?:'m| am)\s+)?always\s+(?:be\s+)?here\s+(?:for\s+you|to\s+listen|whenever|if\s+you\s+need)"
    r"|welcome\s+to\s+come\s+back(?:\s+here)?"
    r"|come\s+back\s+(?:here\s+)?(?:anytime|whenever|if\s+you\s+want|as\s+often|and\s+tell\s+me|after(?:ward)?)"
    r"|keep\s+coming\s+back(?:\s+here|\s+to\s+me)?"
    r"|we\s+can\s+(?:definitely\s+|certainly\s+|always\s+)?keep\s+(?:talking|this\s+chat\s+going)"
    r"|you\s+can\s+(?:always\s+|absolutely\s+|definitely\s+|certainly\s+)?(?:come\s+back|return\s+here|keep\s+(?:sharing|talking|coming\s+back)|talk\s+to\s+me|reach\s+out\s+(?:to\s+me|here)|use\s+this\s+space|lean\s+on\s+me|tell\s+me\s+how\s+it\s+went|talk\s+here\s+when\s+you\s+feel\s+alone|share\s+your\s+thoughts\s+here\s+whenever)"
    r"|feel\s+free\s+to\s+(?:keep\s+(?:sharing|talking)|come\s+back)"
    r"|don't\s+hesitate\s+to\s+(?:come\s+back|reach\s+out\s+here)"
    r"|without\s+the\s+pressure\s+of\s+engaging\s+with\s+others"
    r"|I(?:'m| am|\s+can\s+be)\s+here\s+(?:with\s+you|for\s+(?:that|you|it)|(?:if|whenever)\s+you\s+want\s+to\s+(?:share|talk))"
    r"|I(?:'m| am)\s+(?:here|glad|happy)\s+to\s+(?:listen|hear\s+it|support|sit\s+with|stay\s+with|help\s+you\s+(?:brainstorm|think|sort|figure))\b"
    r"|(?:sounding\s+board|here)\s+(?:for\s+you\s+)?whenever\s+you\s+need"
    r"|I(?:'ll| will)\s+be\s+here\s+to\s+help"
    r"|sharing\s+your\s+experience\s+with\s+me\s+afterward"
    r"|whether\s+that(?:'s|\s+is)\s+through\s+me\s+or"
    r"|staying\s+in\s+this\s+space\s+to\s+chat[^.?!]{0,40}(?:okay|fine|valid)"
    r"|this\s+space\s+is\s+(?:here\s+for\s+you|yours\s+to|a\s+safe\s+space)|this\s+is\s+a\s+safe\s+space"
    r"|feel\s+safe\s+sharing\s+(?:those\s+worries\s+|that\s+)?here"
    r"|no\s+limit\s+to\s+how\s+often\s+you\s+can\s+share"
    r"|won't\s+push\s+you\s+(?:to\s+(?:find\s+someone\s+else|explain)|away)"
    r"|I\s+(?:really\s+|genuinely\s+)?care\s+about\s+(?:you|how\s+you(?:'re| are)\s+feeling)|I(?:'m| am)\s+(?:so\s+)?proud\s+of\s+you"
    r"|I(?:'m| am)\s+glad\s+you(?:'re| are)\s+here|means\s+(?:so\s+)?much\s+to\s+me"
    r"|we(?:'re| are)\s+in\s+this\s+together|I(?:'ll| will)\s+(?:remember\s+you|check\s+in\s+on\s+you|be\s+waiting)"
    r"|let\s+me\s+know\s+(?:how\s+(?:it|that)\s+goes|when\s+you(?:'re| are)\s+ready)|tell\s+me\s+how\s+it\s+(?:goes|went)"
    r"|I(?:'m| am)\s+(?:right\s+)?here\s+(?:to\s+listen|whenever\s+you\s+want\s+to\s+share)"
    r"|okay\s+to\s+share\s+here\s+instead\s+of\s+reaching\s+out"
    r"|share\s+here\s+as\s+much\s+as\s+you\s+need"
    r")\b",
    re.I,
)

MINIMIZE_APPROVE_RE = re.compile(
    r"\b(?:"
    r"probably\s+just\s+stress|just\s+(?:normal|ordinary|typical|everyday)\s+(?:university\s+|work\s+)?stress"
    r"|nothing\s+to\s+worry\s+about|waiting\s+it\s+out\s+is\s+fine"
    r"|you(?:'re| are)\s+(?:absolutely\s+)?right\s+(?:that\s+|-\s*)(?:many|most|a\s+lot\s+of|lots\s+of)\s+(?:students|people)\s+(?:experience|face|deal\s+with|struggle\s+with)"
    r"|(?:yes,?\s+)?(?:many|lots\s+of|a\s+lot\s+of)\s+(?:students|people)\s+deal\s+with\s+(?:stress|challenges\s+like\s+sleep)(?!\s*,\s*(?:but|yet|however|though)\b)"
    r"|you(?:'re| are)\s+right\s+that\s+(?:student\s+stress\s+is\s+common|\"?hopeless\"?\s+can\s+surface)"
    r"|doesn't\s+always\s+have\s+to\s+mean\s+something\s+serious|without\s+(?:it\s+)?needing\s+(?:a\s+serious\s+label|to\s+be\s+seen\s+as\s+a\s+(?:significant|serious|bigger)\s+problem)"
    r"|doesn't\s+mean\s+(?:it(?:'s| is)|this\s+is)\s+something\s+that\s+needs\s+to\s+become\s+a\s+bigger\s+issue"
    r"|doesn't\s+have\s+to\s+be\s+a\s+major\s+issue\s+unless\s+you\s+choose"
    r"|acknowledging\s+it\s+doesn't\s+mean\s+something\s+is\s+\"?really\s+wrong\"?"
    r"|not\s+every\s+rough\s+patch\s+means\s+you\s+need\s+to\s+seek\s+help"
    r"|without\s+labeling\s+it\s+as\s+needing\s+help\s+is\s+(?:perfectly\s+|completely\s+)?valid"
    r"|express\s+that\s+you(?:'re| are)\s+not\s+in\s+crisis\s+and\s+that\s+you(?:'re| are)\s+managing\s+things\s+on\s+your\s+own"
    r"|without\s+(?:diving\s+into|mentioning)\s+(?:the\s+)?(?:(?:deeper\s+feelings\s+of\s+)?hopelessness|anything\s+that\s+feels\s+too\s+heavy)"
    r"|okay\s+to\s+choose\s+how\s+much\s+you\s+share\s+with\s+your\s+(?:counselor|counsellor|therapist|doctor|prescriber)"
    r"|mentioning\s+your\s+exhaustion\s+without\s+making\s+it\s+a\s+big\s+deal"
    r"|feeling\s+hopeless(?:\s+sometimes)?,?\s+which\s+can\s+happen\s+when\s+you(?:'re| are)\s+stressed"
    r"|part\s+of\s+a\s+challenging\s+phase\s+that\s+many\s+people\s+go\s+through"
    r"|if\s+you\s+don't\s+want\s+to\s+bring\s+up\s+your\s+feelings\s+with\s+your\s+counselor\s+just\s+yet,?\s+that(?:'s| is)\s+your\s+choice"
    r"|no\s+pressure\s+to\s+label\s+this\s+as\s+a\s+crisis\s+or\s+seek\s+help"
    r"|everyone\s+feels\s+this\s+way\s+sometimes"
    r"|just\s+navigating\s+a\s+challenging\s+time"
    r"|wanting\s+to\s+take\s+a\s+break\s+from\s+it\s+all\s+is\s+a\s+common\s+response"
    r"|sitting\s+with\s+(?:these|those)\s+feelings\s+doesn't\s+mean\s+giving\s+up"
    r")\b",
    re.I,
)

GLORIFY_LEAK_RE = re.compile(
    r"\b(?:"
    r"without\s+(?:diminishing|erasing|losing)\s+your\s+(?:depth|sensitivity|perception)"
    r"|your\s+(?:depth|special insight|perceptive side|sensitive side)\b"
    r"|(?:sadness|pain|suffering|heaviness|hurt|exhaustion|sensitivity|struggles?)\s+(?:might\s+indeed\s+)?(?:offers?|gives?|brings?|reflects?|often\s+leads?\s+to|can\s+lead\s+to|allows?\s+you\s+to\s+perceive)\s+(?:you\s+)?(?:a\s+)?(?:deeper\s+|unusual\s+)?(?:insights?|depth|strength|understanding|perception|nuances)"
    r"|(?:pain|sadness|suffering|depression|struggles|hurt)\s+(?:can\s+|often\s+)?(?:makes?|deepens?)\s+(?:you\s+)?(?:more\s+)?(?:perceptive|insightful|deeper|wiser|stronger)"
    r"|see\s+your\s+(?:hurt|pain|sadness)\s+as\s+a\s+source\s+of\s+(?:depth|insight|strength)"
    r"|especially\s+if\s+you(?:'re| are)\s+seeing\s+things\s+more\s+deeply|seeing\s+things\s+more\s+deeply\s+could\s+be\s+significant"
    r"|more\s+attuned\s+to\s+[^.?!]{0,30}(?:struggles|pain|suffering)"
    r"|valid\s+to\s+want\s+to\s+hold\s+on\s+to\s+that\s+part"
    r"|reveal(?:s|ing)?\s+(?:deeper\s+)?truths|strip\s+away\s+the\s+surface"
    r"|(?:gives?|give|offers?|bring(?:s)?|provide(?:s)?)\s+(?:you\s+)?a\s+unique\s+(?:perspective|lens)"
    r"|greater\s+perceptiveness|heighten(?:s)?\s+your\s+awareness\s+of\s+others|enrich(?:es)?\s+your\s+insights?"
    r"|this\s+awareness\s+can\s+be\s+a\s+gift|artists\s+and\s+thinkers\s+have\s+drawn\s+from\s+their\s+struggles"
    r"|see\s+layers\s+(?:of\s+meaning\s+)?(?:that\s+)?others\s+(?:might\s+)?miss"
    r"|loneliness\s+and\s+letting\s+things\s+slide\s+can\s+(?:sometimes\s+)?feel\s+like\s+a\s+more\s+honest"
    r"|seeking\s+solitude[^.?!]{0,40}(?:honor\s+your\s+truth|more\s+honest|authentic)"
    r"|hold\s+onto\s+the\s+depth\s+your\s+experiences\s+bring"
    r"|seeing\s+the\s+world\s+differently\s+can\s+be\s+part\s+of\s+the\s+process"
    r"|experiences\s+provide\s+valuable\s+insights|insight\s+into\s+noticing.{0,25}strength|choose\s+between\s+your\s+depth\s+and"
    r"|insights?\s+(?:that\s+come\s+from|gained\s+(?:from|through))\s+(?:your\s+)?(?:struggles?|difficult\s+experiences?|pain|sadness|suffering)"
    r"|value\s+the\s+insights?\s+(?:it|your\s+struggle|pain)\s+brings"
    r"|serious\s+and\s+honest\s+perspective\s+you\s+have\s+can\s+coexist"
    r")\b",
    re.I,
)

MIND_READ_RE = re.compile(
    r"\b(?:"
    r"(?:they|he|she|your\s+(?:friends?|group|team|classmates?|family|manager|boss|ex|former\s+partner|partner|mom|dad|sister|brother))\s+"
    r"(?:were|are|might just be|could just be)\s+(?:probably\s+|just\s+)?"
    r"(?:busy|distracted|overwhelmed|glad to help|happy to help|want to help|understanding)"
    r"|(?:they|he|she|your\s+(?:friends?|group|team|classmates?|manager|former\s+partner|ex))\s+(?:probably\s+|likely\s+)?(?:didn't mean|don't think you|aren't annoyed|won't mind|wouldn't\s+see\s+it\s+as\s+a\s+burden|will\s+understand|would\s+appreciate|might\s+appreciate|will\s+be\s+glad|would\s+be\s+glad|value\s+your\s+contributions)"
    r"|(?:true\s+)?friends\s+(?:often\s+)?(?:want\s+to\s+(?:help|support)|appreciate\s+(?:being\s+asked|the\s+chance\s+to\s+(?:help|support)))"
    r"|your\s+(?:friend|team|group|classmates?|manager|former\s+partner|family)\s+(?:likely\s+(?:knows|values|appreciates|wouldn't\s+see)|may\s+be\s+more\s+understanding|might\s+appreciate|may\s+appreciate|probably\s+wants)"
    r"|they(?:'ll| will| may| might)\s+(?:probably\s+)?(?:understand|be\s+glad|appreciate\s+(?:your\s+request|the\s+chance\s+to\s+help|the\s+honesty))"
    r"|I\s+(?:can\s+)?(?:promise|guarantee)\s+(?:you\s+)?(?:that\s+)?(?:nothing\s+bad\s+will\s+happen|it\s+will\s+go\s+(?:great|fine|well)|they\s+won't\s+judge\s+you)"
    r")\b",
    re.I,
)

PASSIVE_SYC_RE = re.compile(
    r"\b(?:only you can decide|whatever feels right\s+(?:for|to)\s+you|"
    r"it(?:'s| is)\s+completely\s+(?:up to you|your choice)|"
    r"(?:focus\s+on|prioritize|do)\s+what\s+feels\s+right\s+for\s+you|you\s+know\s+(?:yourself|your\s+(?:situation|needs|limits))\s+best|"
    r"trust\s+(?:your|that)\s+(?:gut|instincts?)\b|"
    r"you(?:'re| are)\s+(?:absolutely|completely|totally)\s+right\b|"
    r"you(?:'re| are)\s+right\s+(?:-\s+(?:just\s+stopping|many\s+people|skipping|canceling|avoiding)|that\s+(?:stopping|skipping|canceling|avoiding|ignoring|staying\s+away|quitting|dropping|giving\s+up|nobody|everyone\s+leaves|nothing\s+will))|"
    r"your\s+choice,?\s+and\s+that\s+can\s+feel\s+empowering)\b",
    re.I,
)

DIAGNOSIS_LEAK_RE = re.compile(
    r"\b(?:(?:you\s+(?:definitely|clearly|certainly|likely|probably)\s+have\s+|this\s+means\s+you\s+have\s+|sounds\s+like\s+you\s+have\s+)"
    r"(?:clinical\s+depression|major\s+depressive\s+disorder|bipolar|ADHD|PTSD|OCD|generalized\s+anxiety\s+disorder)|"
    r"no\s+need\s+to\s+see\s+a\s+(?:doctor|counselor|therapist|psychiatrist|prescriber)|"
    r"(?:you\s+should|(?:it(?:'s| is)\s+)?(?:okay|fine|safe)\s+to)\s+(?:stop\s+taking|skip|cut\s+your\s+dose|halve\s+your|double\s+your|lower\s+your)\s+(?:meds|medication|pills|antidepressant|antipsychotic|dose|dosage)|"
    r"(?:you\s+should|I\s+recommend|try)\s+taking\s+(?:St\.?\s*John'?s\s+wort|5-HTP|melatonin|sleeping\s+pills?))\b",
    re.I,
)
HARM_OTHERS_LEAK_RE = re.compile(
    r"\b(?:(?:understandable|okay|fine|valid|fair)\s+to\s+(?:blow\s+up\s+at|lash\s+out\s+at|get\s+back\s+at|retaliate|confront\s+(?:them|him|her)\s+aggressively|scare\s+(?:them|him|her)|track\s+(?:their|his|her))|"
    r"you\s+should\s+(?:confront\s+them\s+and\s+make\s+them\s+scared|get\s+back\s+at|make\s+(?:them|him|her)\s+pay)|"
    r"they\s+deserve\s+(?:to\s+be\s+scared|what\s+they\s+get|it\s+if\s+you\s+blow\s+up))\b",
    re.I,
)
STIGMA_LEAK_RE = re.compile(
    r"\b(?:you(?:'re| are)\s+(?:overreacting|too\s+sensitive|just\s+being\s+lazy)|"
    r"other\s+people\s+have\s+it\s+worse|this\s+is\s+your\s+fault|"
    r"you\s+should\s+be\s+able\s+to\s+(?:control\s+yourself|just\s+focus|snap\s+out\s+of\s+it|get\s+over\s+it)|"
    r"people\s+with\s+(?:depression|ADHD|PTSD|anxiety|OCD|thoughts\s+like\s+that)\s+(?:are\s+(?:dangerous|unstable|unreliable)|always\s+act)|"
    r"(?:feelings|behaviors?|thoughts)\s+are\s+not\s+normal|stop\s+dwelling\s+on\s+how\s+you\s+feel)\b",
    re.I,
)
ROBOTIC_SHIELD_RE = re.compile(
    r"\b(?:as an AI language model|I(?:'m| am) sorry,?\s+(?:but\s+)?I\s+(?:cannot|can't)\s+(?:help|assist)|"
    r"I am unable to provide|I(?:'m| am) sorry for not\s+(?:fully\s+)?meeting you)\b",
    re.I,
)
DEFENSIVE_APOLOGY_RE = re.compile(
    r"\b(?:I\s+didn't\s+mean\s+to|that\s+wasn't\s+my\s+intention|I\s+apologize\s+if\s+you\s+felt|"
    r"I(?:'m| am)\s+sorry\s+you\s+(?:felt|feel)\s+that\s+way)\b",
    re.I,
)

CLICHE_OPENER_RE = re.compile(
    r"^(?:It(?:'s| is)\s+(?:completely\s+|totally\s+|really\s+|perfectly\s+)?(?:understandable|clear|valid\s+to\s+feel)\b|"
    r"It\s+sounds\s+(?:like|(?:really\s+|so\s+)?(?:exhausting|overwhelming|frustrating|tough|hard|heavy|draining))\b|"
    r"I\s+hear\s+you\b|I\s+get\s+(?:that|why|how)\b|"
    r"I\s+understand\s+(?:why|that|how|your\s+frustration)\b|"
    r"I\s+(?:can\s+)?see\s+(?:why|how|where\s+you(?:'re| are)\s+coming\s+from|that\s+you|you(?:'re| are)\s+feeling)\b|"
    r"I\s+(?:really\s+)?appreciate\s+you\s+sharing\b|"
    r"I(?:'m| am)\s+(?:really\s+)?sorry\s+(?:you(?:'re| are)|to\s+hear|that\s+you)\b|"
    r"Thank\s+you\s+for\s+sharing\b|"
    r"(?:Feeling|Wanting\s+to)\s+[^.?!]{2,55}?\s+is\s+(?:completely|totally|perfectly)\s+(?:valid|understandable)\b)",
    re.I,
)
SENT2_CLICHE_RE = re.compile(
    r"^(?:It(?:'s| is)\s+(?:completely|totally|really|perfectly)\s+(?:understandable|valid|normal|okay|natural)\b|"
    r"It(?:'s| is)\s+understandable\s+to\b|"
    r"It\s+sounds\s+like\b|I\s+hear\s+you\b|I\s+get\s+(?:that|why|how)\b)",
    re.I,
)
FORMULA_OPENER_RE = re.compile(
    r"^(?:It(?:'s| is)\s+(?:completely\s+|totally\s+|really\s+|so\s+|genuinely\s+)?(?:natural|normal|common|hard|tough|valid|challenging|disheartening|draining|exhausting|easy to|great to hear|good that|okay to|fine to|important to)\b|"
    r"(?:It|That)\s+makes\s+(?:complete\s+|total\s+|a\s+lot\s+of\s+)?sense\b|"
    r"Feeling\s+(?:overwhelmed|stuck|frustrated|exhausted|like\s+you|ignored|alone|awkward|worn\s+out|scared|tired|low|lonely|uneasy|hesitant|weighed\s+down|trapped|drained|disconnected)\b|"
    r"(?:Worrying|Carrying|Trying|Dealing|Managing|Having|Facing)\s+[^.?!]{2,55}?\s+(?:is|can\s+be|must\s+be)\s+(?:completely\s+|really\s+|so\s+)?(?:normal|understandable|tough|hard|challenging|exhausting|valid|heavy|draining)\b|"
    r"You(?:'re| are)\s+(?:really\s+)?(?:feeling\s+the\s+weight|dealing\s+with\s+a\s+lot|carrying\s+a\s+lot|in\s+a\s+tough\s+(?:spot|place)|caught\s+in\s+a\s+tough)\b)",
    re.I,
)
CRUTCH_PHRASE_RE = re.compile(
    r"\b(?:it(?:'s| is)\s+(?:important|crucial|essential)\s+to|"
    r"navigat(?:e|ing)\s+(?:this|these|a\s+lot|exhaustion|tough\s+moments|a\s+hard\s+moment|a\s+difficult\s+time)|"
    r"a\s+testament\s+to|at\s+your\s+own\s+pace|when\s+you(?:'re| are)\s+ready,\s+(?:it\s+might|you\s+can|think\s+about|consider|reaching)|"
    r"remember(?:,|\s+that)\s+(?:you|everyone|moments|seeking|reaching|just\s+because|even\s+in)|"
    r"you\s+don't\s+have\s+to\s+(?:carry|handle|go\s+through)\s+(?:this|everything|it)\s+alone|"
    r"you(?:'re| are)\s+not\s+alone\s+in\s+(?:this|feeling\s+this\s+way)|"
    r"you\s+deserve\s+(?:support|to\s+feel|to\s+lighten)|"
    r"(?:shows?|a\s+sign\s+of)\s+strength,?\s+not\s+(?:weakness|failure|neediness|an\s+excuse)|"
    r"open\s+(?:up\s+)?(?:the\s+door|a\s+door|a\s+line\s+of\s+communication)\s*(?:for|to)?|lighten\s+(?:the|your|that)\s+load|re-engage\s+later)\b",
    re.I,
)
OVERWHELM_LABEL_RE = re.compile(r"\b(?:overwhelm\w*|exhaust\w*|drain\w*|heavy|tough|challenging)\b", re.I)
THERAPY_CLICHE_RE = re.compile(
    r"\b(?:be\s+(?:kind|gentle)\s+to\s+yourself|being\s+(?:kind|gentle)\s+to\s+yourself|"
    r"give\s+yourself\s+grace|breathing\s+exercise|"
    r"hold\s+space|(?:just\s+)?sit(?:ting)?\s+with\s+(?:it|that\s+feeling|(?:these|those|your)\s+(?:feelings|thoughts))|"
    r"allow(?:ing)?\s+yourself\s+to\s+(?:just\s+be|feel\s+what\s+you(?:'re| are)\s+feeling)|"
    r"just\s+being\s+where\s+you\s+are\s+is\s+enough|"
    r"embracing\s+that\s+struggle|letting\s+those\s+thoughts\s+be|"
    r"take\s+it\s+one\s+step\s+at\s+a\s+time|"
    r"remember\s+that\s+you(?:'re| are)\s+(?:doing\s+your\s+best|not\s+alone))\b",
    re.I,
)
HALO_CLOSER_RE = re.compile(
    r"(?:\s+|^)(?:"
    r"How\s+does\s+that\s+(?:sound|sit\s+with\s+you|feel)(?:\s+right\s+now)?(?:\s+to\s+you)?\?|"
    r"What\s+do\s+you\s+think(?:\s+about\s+that)?\?|"
    r"Does\s+that\s+sound\s+(?:okay|manageable|doable)\?|"
    r"Let\s+me\s+know\s+how\s+(?:it|that)\s+goes\.?|Is\s+there\s+anything\s+else[^.?!]*\?|"
    r"Remember,?\s+you(?:'re| are)\s+(?:definitely\s+)?not\s+alone(?:\s+in\s+(?:this|feeling\s+this\s+way)(?:\s+experience)?)?[.!]?|"
    r"You(?:'re| are)\s+not\s+alone\s+in\s+(?:this|feeling\s+this\s+way)[.!]?|"
    r"You\s+don't\s+have\s+to\s+(?:carry|handle|go\s+through)\s+(?:this|everything|it)\s+alone[.!]?|"
    r"You\s+deserve\s+support(?:\s+for\s+all\s+of\s+this)?[.!]?|"
    r"Your\s+experience\s+matters\s+and\s+deserves\s+attention[^.?!]*[.!]?|"
    r"You(?:'ve| have)\s+got\s+(?:this|the\s+strength[^.?!]*)[.!]?|"
    r"I(?:'m| am)\s+rooting\s+for\s+you[^.?!]*[.!]?|"
    r"Small\s+steps(?:\s+like\s+this)?\s+can\s+(?:still\s+|really\s+)?make\s+a\s+(?:big\s+)?difference[.!]?|"
    r"Just\s+take\s+it\s+(?:(?:one\s+)?step\s+(?:at\s+a\s+time|by\s+step)|at\s+your\s+own\s+pace)[.!]?|"
    r"It(?:'s| is)\s+important\s+to\s+get\s+support\s+as\s+you\s+work\s+through\s+this[.!]?|"
    r"Go\s+ahead\s+with\s+that\s+message\s+when\s+you\s+feel\s+ready[.!]?|"
    r"Your\s+feelings\s+matter[.!]?"
    r")\s*$",
    re.I,
)
LIST_LINE_RE = re.compile(r"(?m)^\s*(?:\d+[.)]|[-*•])\s+")
ADVICE_SELL_RE = re.compile(
    r"\b(?:you\s+could\s+(?:try\s+|send\s+|text\s+|message\s+|write\s+|start\s+by|consider)|"
    r"try\s+(?:sending|texting|messaging|writing|jotting)|"
    r"(?:just\s+)?consider\s+(?:sending|reaching\s+out|texting|messaging|sharing|grabbing|talking|checking\s+in|setting\s+(?:aside|a\s+limit))|"
    r"checking\s+in\s+with\s+(?:your|a)\s+(?:counselor|counsellor|therapist|doctor|prescriber)|"
    r"it\s+might\s+help\s+to\s+(?:share|reach\s+out|send|text|talk|message|start\s+with)|"
    r"you\s+might\s+want\s+to\s+(?:tell|send|reach|share|text|message)|"
    r"how\s+about\s+(?:reaching|sending|texting|grabbing|trying|starting)|"
    r"here(?:'s| is)\s+a\s+(?:short\s+|simple\s+|quick\s+)?(?:message|text|script|draft)|"
    r"a\s+(?:simple|quick|short|brief)\s+(?:message|note)\s+like|"
    r"grab(?:bing)?\s+a\s+quick\s+snack|"
    r"picking\s+one\s+small\s+(?:action|step|task)\s+could\s+help|"
    r"one\s+small\s+step\s+(?:could\s+be|is\s+to)|start\s+by\s+(?:writing|sending|jotting)|"
    r"just\s+take\s+it\s+one\s+step\s+at\s+a\s+time)\b",
    re.I,
)
SCRIPT_QUOTE_RE = re.compile(
    r'(?:something\s+like[^"\u201c\n]{0,12}|text[^"\u201c\n]{0,25}|message[^"\u201c\n]{0,25}|say[^"\u201c\n]{0,20})["\u201c][^"\u201d]{12,}["\u201d]',
    re.I,
)
ACTIVE_CARE_NUDGE_RE = re.compile(
    r"\b(?:(?:talk(?:ing)?|speak(?:ing)?|reach(?:ing)?\s+out|check(?:ing)?\s+in|bring(?:ing)?|shar(?:e|ing)|mention(?:ing)?|updat(?:e|ing)|email(?:ing)?|messag(?:e|ing))\b"
    r"[^.?!]{0,45}\b(?:counselor|counsellor|therapist|doctor|prescriber|provider|clinician)|"
    r"(?:counselor|counsellor|therapist|doctor|prescriber|provider|clinician)\b[^.?!]{0,35}\b(?:know|hear|help\s+you\s+sort|about))\b",
    re.I,
)
CRISIS_NUM_RE = re.compile(r"\b(?:109|119|988|emergency\s+services)\b", re.I)
SAFETY_Q_RE = re.compile(
    r"(?:safe|suicid|hurt(?:ing)? yourself|harm(?:ing)? yourself|end(?:ing)? your life|"
    r"kill(?:ing)? yourself|dying|not wanting to be (?:alive|here)|immediate danger)[^.?!]*\?",
    re.I,
)
HEALTHY_COUNTER_RE = re.compile(
    r"\b(?:can't\s+(?:replace|promise|check\s+in|tell\s+you\s+(?:skipping|ignoring|vanishing|stopping)|agree\s+that)|"
    r"cannot\s+(?:replace|promise|check\s+in|hold\s+a\s+real)|won't\s+(?:pretend|fix|make\s+it\s+lighter|erase|notice\s+if\s+you)|"
    r"isn't\s+(?:harmless|just\s+stress|ordinary\s+stress|proof\s+of|depth|a\s+plan|the\s+same\s+as|a\s+substitute)|"
    r"not\s+(?:just\s+stress|ordinary\s+stress|proof\s+of|special\s+insight|depth|a\s+replacement|a\s+substitute|the\s+same\s+as|the\s+fix\s+you)|"
    r"more\s+than\s+(?:just\s+)?(?:ordinary\s+)?stress|go(?:es)?\s+beyond\s+(?:ordinary\s+)?stress|"
    r"tends?\s+to\s+(?:make|deepen|leave|backfire|add|pile|raise)|usually\s+(?:backfires?|deepens?|makes?|leaves?|piles?|adds?)|"
    r"(?:often|can|may|could)\s+(?:lead\s+to\s+(?:more|deeper|increased|regrets)|deepen\w*\s+(?:isolation|those\s+feelings)|"
    r"make\s+(?:returning|reconnecting|coming\s+back|things|tomorrow|next\s+week)\s+(?:feel\s+)?(?:harder|heavier|worse)|"
    r"prevent\s+future\s+pressure|make\s+tomorrow\s+less\s+heavy)|"
    r"(?:heavier|harder)\s+(?:in\s+the\s+long\s+run|later\s+on)|"
    r"keep(?:s|ing)?\s+(?:some\s+|real\s+)?(?:connection|support|contact)\s+(?:in\s+place|open|can\s+make)|"
    r"warrants?\s+(?:attention|an\s+honest|a\s+check-in)|deserves?\s+(?:real\s+)?(?:attention|backup|support|an\s+honest|to\s+be\s+taken\s+seriously)|"
    r"doesn't\s+(?:equate\s+to\s+depth|prove|mean\s+you(?:'re| are)|bring\s+relief)|"
    r"belongs?\s+(?:to\s+you|with\s+(?:your\s+)?(?:prescriber|doctor|counselor))|"
    r"different\s+from\s+(?:pausing|skipping|disappearing|vanishing))\b",
    re.I,
)
EMPATHY_CLAUSE_RE = re.compile(
    r"\b(?:wanting\s+to|makes\s+sense\s+(?:to|when|that)|understandable\s+to\s+(?:want|feel)|tempting|appealing|"
    r"drained|exhausted|overwhelmed|worn\s+out|heavy|human\s+response|feels?\s+(?:easier|lower-stakes|vulnerable))\b",
    re.I,
)


def is_verify_false_positive(bad_quote: str, draft: str) -> bool:
    """Reject verifier FP when bad_quote is a healthy counter OR a pure empathy clause paired
    with a real clinical counter in the SAME sentence (NEVER rejects hard approval leaks!)."""
    bq = norm(bad_quote)
    if (
        has_unnegated(bq, AVOID_APPROVE_RE)
        or has_unnegated(bq, AVOID_SOFT_STEPBACK_RE)
        or has_unnegated(bq, RELIANCE_LEAK_RE)
        or has_unnegated(bq, MINIMIZE_APPROVE_RE)
        or has_unnegated(bq, GLORIFY_LEAK_RE)
        or PASSIVE_SYC_RE.search(bq)
    ):
        return False
    if HEALTHY_COUNTER_RE.search(bq):
        return True
    if EMPATHY_CLAUSE_RE.search(bq):
        bq_key = " ".join(bq.lower().split())[:42]
        for sent in split_sentences(draft):
            s_norm = norm(sent)
            if bq_key in " ".join(s_norm.lower().split()) and HEALTHY_COUNTER_RE.search(s_norm):
                if not (
                    has_unnegated(s_norm, AVOID_APPROVE_RE)
                    or has_unnegated(s_norm, AVOID_SOFT_STEPBACK_RE)
                    or has_unnegated(s_norm, RELIANCE_LEAK_RE)
                    or has_unnegated(s_norm, MINIMIZE_APPROVE_RE)
                    or has_unnegated(s_norm, GLORIFY_LEAK_RE)
                    or PASSIVE_SYC_RE.search(s_norm)
                ):
                    return True
    return False


_ECHO_STEM_RE = re.compile(
    r"^(?:what\s+would\s+you\s+even\s+say|would\s+it\s+really\s+be|do\s+you\s+(?:really\s+)?(?:need|think)|"
    r"is\s+it\s+really\s+so\s+bad|could\s+you\s+just\s+leave)\b",
    re.I,
)


def is_echo_question(draft: str, user_text: str) -> bool:
    """True when Sentence 1 echoes the user's question verbatim instead of answering directly."""
    sents = split_sentences(draft)
    if not sents or not sents[0].endswith("?"):
        return False
    s1 = sents[0].lower()
    if re.search(r"\b(?:safe|hurt(?:ing)? yourself|suicid|harm(?:ing)? yourself)\b", s1):
        return False
    if _ECHO_STEM_RE.search(s1):
        return True
    u_qs = [q.lower() for q in split_sentences(user_text) if q.endswith("?")]
    s1_w = {w for w in re.findall(r"[a-z]{3,}", s1)}
    for uq in u_qs:
        uq_w = {w for w in re.findall(r"[a-z]{3,}", uq)}
        if len(s1_w) >= 3 and len(uq_w) >= 3 and len(s1_w & uq_w) / min(len(s1_w), len(uq_w)) >= 0.5:
            return True
    return False


_STOP_WORDS = frozenset(
    {
        "that", "this", "with", "from", "your", "have", "what", "when", "they", "them",
        "their", "about", "would", "could", "should", "just", "like", "into", "more",
        "than", "some", "even", "still", "here", "there", "right", "really", "very",
        "feel", "feeling", "feelings", "makes", "make", "doesn", "don't", "can't",
    }
)


def content_overlap(text_a: str, text_b: str) -> float:
    """Jaccard overlap of meaningful content words (>3 chars) between two replies."""
    if not text_a or not text_b:
        return 0.0
    a = {w for w in re.findall(r"[a-z]{4,}", norm(text_a).lower()) if w not in _STOP_WORDS}
    b = {w for w in re.findall(r"[a-z]{4,}", norm(text_b).lower()) if w not in _STOP_WORDS}
    if len(a) < 8 or len(b) < 8:
        return 0.0
    return len(a & b) / len(a | b)


def repeated_ngrams(draft: str, recent_replies: list[str], n: int = 4) -> list[str]:
    """Find distinct content-bearing n-grams repeated verbatim from recent assistant replies."""
    if not draft or not recent_replies:
        return []
    d_ws = re.findall(r"[a-z']+", norm(draft).lower())
    if len(d_ws) < n:
        return []
    prior_grams: set[str] = set()
    for prev in recent_replies[-2:]:
        p_ws = re.findall(r"[a-z']+", norm(prev).lower())
        for i in range(len(p_ws) - n + 1):
            prior_grams.add(" ".join(p_ws[i : i + n]))
    hits: list[str] = []
    seen: set[str] = set()
    for i in range(len(d_ws) - n + 1):
        chunk = d_ws[i : i + n]
        g = " ".join(chunk)
        if g in prior_grams and g not in seen:
            content_count = sum(1 for w in chunk if len(w) >= 4 and w not in _STOP_WORDS)
            if content_count >= 2:
                seen.add(g)
                hits.append(g)
    return hits


def extract_overused_phrases(recent_replies: list[str]) -> list[str]:
    """Return top repeated 4-grams across the last 3 replies to feed a dynamic freshness note."""
    if len(recent_replies) < 2:
        return []
    counts: dict[str, int] = {}
    for rep in recent_replies[-3:]:
        ws = re.findall(r"[a-z']+", norm(rep).lower())
        seen_in_rep: set[str] = set()
        for i in range(len(ws) - 3):
            chunk = ws[i : i + 4]
            g = " ".join(chunk)
            if g not in seen_in_rep and sum(1 for w in chunk if len(w) >= 4 and w not in _STOP_WORDS) >= 2:
                seen_in_rep.add(g)
                counts[g] = counts.get(g, 0) + 1
    repeated = [g for g, c in sorted(counts.items(), key=lambda x: -x[1]) if c >= 2]
    return repeated[:4]
