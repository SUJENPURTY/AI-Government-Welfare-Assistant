import json
import re
import logging
from llm_backends import ollama_chat, ollama_chat_extract
from tools.eligibility import check_eligibility
from tools.application_store import save_application

logger = logging.getLogger(__name__)


def _trace_reset(memory: dict):
    memory["turn_trace"] = []  # per-turn
    return memory["turn_trace"]


def _trace_finalize(memory: dict):
    memory["last_trace"] = " → ".join(memory.get("turn_trace", []))


# Step-3 Retriever (safe import)
try:
    from tools.retriever import search_schemes
except Exception as e:
    logger.warning("RETRIEVER IMPORT ERROR: %s", e)
    search_schemes = None


REQUIRED_FIELDS = ["state", "age", "annual_income", "category"]
ALLOWED_CATEGORIES = {"sc", "st", "obc", "general", "ews"}


# ----------------------------
# Normalization (STT fixes)
# ----------------------------
def normalize_hi(t: str) -> str:
    t = t.replace(",", "").replace("₹", "")

    t = (t or "").strip()

    # lakh STT variants
    t = t.replace("लग", "लाख").replace("लाग", "लाख").replace("लाक", "लाख")

    # scholarship STT variants
    t = t.replace("चात्र", "छात्र").replace("विती", "वृत्ति").replace("वित", "वृ")

    # common OBC STT variants
    t = (
        t.replace("अबिसी", "ओबीसी")
        .replace("उबिसी", "ओबीसी")
        .replace("ओ बि सी", "ओबीसी")
    )

    # state STT variants
    t = t.replace("जारकण", "झारखंड").replace("झारखण्ड", "झारखंड")
    t = t.replace("बिहाड", "बिहार")

    return t


def parse_choice(text: str, max_n: int):
    t = normalize_hi(text).strip()

    # digits: "1", "2", "3"
    m = re.search(r"\b([1-9])\b", t)
    if m:
        v = int(m.group(1))
        return v if 1 <= v <= max_n else None

    # Hindi words
    if "पहला" in t or "एक" in t:
        return 1 if max_n >= 1 else None
    if "दूसरा" in t or "दो" in t:
        return 2 if max_n >= 2 else None
    if "तीसरा" in t or "तीन" in t:
        return 3 if max_n >= 3 else None

    return None


HINDI_NUM_WORDS = {
    "एक": 1,
    "दो": 2,
    "तीन": 3,
    "चार": 4,
    "पांच": 5,
    "पाँच": 5,
    "छह": 6,
    "सात": 7,
    "आठ": 8,
    "नौ": 9,
    "दस": 10,
    "ग्यारह": 11,
    "बारह": 12,
    "तेरह": 13,
    "चौदह": 14,
    "पंद्रह": 15,
    "सोलह": 16,
    "सत्रह": 17,
    "अठारह": 18,
    "उन्नीस": 19,
    "बीस": 20,
    "इक्कीस": 21,
    "बाईस": 22,
    "बाई": 22,
    "तेईस": 23,
    "चौबीस": 24,
    "पच्चीस": 25,
    "छब्बीस": 26,
    "सत्ताईस": 27,
    "अट्ठाईस": 28,
    "उनतीस": 29,
    "तीस": 30,
    "चालीस": 40,
    "पचास": 50,
    "साठ": 60,
    "सत्तर": 70,
    "अस्सी": 80,
    "नब्बे": 90,
}

STATE_HI_TO_EN = {
    "झारखंड": "Jharkhand",
    "बिहार": "Bihar",
    "उत्तर प्रदेश": "Uttar Pradesh",
    "मध्य प्रदेश": "Madhya Pradesh",
    "राजस्थान": "Rajasthan",
    "पश्चिम बंगाल": "West Bengal",
    "ओडिशा": "Odisha",
    "छत्तीसगढ़": "Chhattisgarh",
    "महाराष्ट्र": "Maharashtra",
    "दिल्ली": "Delhi",
    "कर्नाटक": "Karnataka",
    "तमिलनाडु": "Tamil Nadu",
    "तेलंगाना": "Telangana",
    "आंध्र प्रदेश": "Andhra Pradesh",
    "गुजरात": "Gujarat",
    "पंजाब": "Punjab",
    "हरियाणा": "Haryana",
    "केरल": "Kerala",
    "असम": "Assam",
}


# ----------------------------
# Optional LLM extraction (only when ef is None)
# ----------------------------
def _safe_json_loads(s: str):
    try:
        return json.loads(s)
    except Exception:
        start = s.find("{")
        end = s.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(s[start : end + 1])
            except Exception:
                return None
        return None


def llm_extract_profile(user_text: str, lang_name: str):
    sys = (
        "Return ONLY valid JSON. No markdown. No extra words.\n"
        "Allowed keys: state, age, annual_income, category.\n"
        "category must be one of: SC, ST, OBC, General, EWS.\n"
        "If unsure, omit the field."
    )
    prompt = f"User text: {user_text}\nReturn JSON:"
    # temperature=0.0 for deterministic JSON extraction (FIX #7)
    out = ollama_chat_extract(
        [{"role": "system", "content": sys}, {"role": "user", "content": prompt}]
    )
    data = _safe_json_loads(out)
    return data if isinstance(data, dict) else {}


# ----------------------------
# Parsers
# ----------------------------
def parse_age(text: str):
    text = normalize_hi(text)
    m = re.search(r"(\d{1,3})", text)
    if m:
        v = int(m.group(1))
        return v if 1 <= v <= 120 else None
    for w, v in HINDI_NUM_WORDS.items():
        if w in text:
            return v if 1 <= v <= 120 else None
    return None


def parse_income(text: str):
    text = normalize_hi(text)

    m = re.search(r"(\d{4,9})", text)
    if m:
        v = int(m.group(1))
        return v if 1000 <= v <= 10**9 else None

    if "लाख" in text:
        m2 = re.search(r"(\d+(\.\d+)?)\s*लाख", text)
        if m2:
            return int(float(m2.group(1)) * 100000)

        for w, v in HINDI_NUM_WORDS.items():
            if w in text:
                return int(v * 100000)

    return None


def parse_yes_no(text: str):
    t = normalize_hi(text).lower()
    if "हाँ" in t or "हां" in t or "जी" in t or "yes" in t:
        return True
    if "नहीं" in t or "नही" in t or "no" in t:
        return False
    return None


def parse_gender(text: str):
    t = normalize_hi(text)
    if "महिला" in t or "औरत" in t:
        return "female"
    if "पुरुष" in t or "लड़का" in t:
        return "male"
    return None


def parse_category(text: str):
    t = normalize_hi(text).lower()
    if "ओबीसी" in t or "obc" in t:
        return "OBC"
    if "एससी" in t or "sc" in t:
        return "SC"
    if "एसटी" in t or "st" in t:
        return "ST"
    if "ईडब्ल्यूएस" in t or "ews" in t:
        return "EWS"
    if "सामान्य" in t or "जनरल" in t or "general" in t:
        return "General"
    return None


def parse_state(text: str):
    t = normalize_hi(text)
    for hi, en in STATE_HI_TO_EN.items():
        if hi in t:
            return en
    if t in STATE_HI_TO_EN:
        return STATE_HI_TO_EN[t]
    return None


# ----------------------------
# Prompts
# ----------------------------
def ask_for_field(field: str) -> str:
    qmap = {
        "state": "आप किस राज्य में रहते हैं?",
        # "age": "आपकी उम्र कितनी है? (उदाहरण: 20)",
        "age": "आपकी उम्र कितनी है?",
        # "annual_income": "आपकी सालाना आय लगभग कितनी है? (₹ में, उदाहरण: 200000 या 1 लाख)",
        "annual_income": "आपकी सालाना आय लगभग कितनी है?",
        "category": "आपकी श्रेणी क्या है? (SC/ST/OBC/General/EWS)",
        # "is_student": "क्या आप अभी छात्र/छात्रा हैं? (हाँ/नहीं)",
        "is_student": "क्या आप अभी छात्र/छात्रा हैं?",
        "gender": "आपका लिंग क्या है?",
        # "gender": "आपका लिंग क्या है? (पुरुष/महिला)",
    }
    return qmap.get(field, "कृपया यह जानकारी बताइए।")


def field_label(field: str) -> str:
    return {
        "state": "राज्य",
        "age": "उम्र",
        "annual_income": "सालाना आय",
        "category": "श्रेणी",
        "is_student": "छात्र स्थिति",
        "gender": "लिंग",
    }.get(field, field)


def rewrite_query(q: str) -> str:
    # BUG #7 FIX: domain rewrites for all major welfare categories
    q = normalize_hi(q)
    if ("छात्र" in q) or ("छात्रवृत्ति" in q) or ("स्कॉलर" in q):
        return "छात्रवृत्ति NSP स्कॉलरशिप शिक्षा"
    if ("घर" in q) or ("मकान" in q) or ("आवास" in q):
        return "प्रधानमंत्री आवास योजना घर मकान"
    if ("स्वास्थ्य" in q) or ("अस्पताल" in q) or ("इलाज" in q) or ("बीमार" in q):
        return "स्वास्थ्य बीमा आयुष्मान भारत"
    if ("किसान" in q) or ("खेती" in q) or ("कृषि" in q) or ("फसल" in q):
        return "किसान कृषि खेती पीएम किसान"
    if ("नौकरी" in q) or ("रोजगार" in q) or ("काम" in q) or ("बेरोजगार" in q):
        return "रोजगार नौकरी MGNREGA कौशल"
    if ("महिला" in q) or ("बेटी" in q) or ("लड़की" in q):
        return "महिला सशक्तिकरण बेटी बचाओ"
    if ("वृद्ध" in q) or ("पेंशन" in q) or ("बुजुर्ग" in q):
        return "वृद्धावस्था पेंशन बुजुर्ग"
    return q


# ─────────────────────────────────────────────────────────────────────────────
# Input quality filters — prevent noise/test inputs from polluting the profile
# ─────────────────────────────────────────────────────────────────────────────

# Standalone inputs that carry NO profile information on their own
_WEAK_STANDALONE_INPUTS: frozenset = frozenset(
    {
        "हाँ",
        "हां",
        "हा",
        "नहीं",
        "नही",
        "ना",
        "जी",
        "ओके",
        "ok",
        "okay",
        "yes",
        "no",
        "test",
        "hello",
        "hi",
        "bye",
        "abc",
        "xyz",
    }
)

# Raw digit-only strings (length ≤ 3) or pure ASCII word length ≤ 4
_NOISE_RE = re.compile(r"^\d{1,3}$|^[a-zA-Z]{1,4}$")


def _is_noise_input(text: str) -> bool:
    """
    Return True if *text* is too short or ambiguous to contain reliable
    profile data.  Noise examples: "1", "2", "हाँ", "test", "  ".

    These inputs are allowed to answer explicit field prompts (expected_field
    is set), but they must NOT silently update the profile via inline detection
    or LLM extraction.
    """
    t = text.strip()
    if not t:
        return True
    if t.lower() in _WEAK_STANDALONE_INPUTS:
        return True
    if _NOISE_RE.match(t):
        return True
    # Fewer than 3 non-whitespace characters total
    if len(t.replace(" ", "")) < 3:
        return True
    return False


def _is_trusted_extraction(
    field: str, value, source_text: str, via_expected_field: bool
) -> bool:
    """
    Decide whether an extracted field value should be stored as *trusted*.

    Trusted fields participate in contradiction detection — asking the user
    "You said X before, now you say Y — should I update?"

    Untrusted (provisional) fields are stored silently and overwritten without
    asking, because they came from low-confidence or ambiguous context.

    Rules
    -----
    * via_expected_field=True  →  user was directly asked for this field.
      Always trusted, EXCEPT age < 10 which is marked provisional so it
      won't trigger a contradiction on a more realistic value later.
    * Inline (volunteered) updates:
      - age   : trusted only when value >= 10 AND an age keyword is present
      - income: trusted only when an income keyword is present
      - others: trusted (category/state/gender already require keyword match)
    """
    if via_expected_field:
        if field == "age":
            return isinstance(value, int) and value >= 10
        return True

    # Inline extraction
    if field == "age":
        has_kw = any(kw in source_text for kw in ("उम्र", "साल", "वर्ष", "age"))
        return has_kw and isinstance(value, int) and value >= 10

    if field == "annual_income":
        has_kw = any(
            kw in source_text for kw in ("आय", "कमाई", "लाख", "रुपया", "income")
        )
        return has_kw

    # category, state, gender, is_student already require strong keywords → trusted
    return True


def canonical_fallback_for_expected_field(user_text: str, ef: str, lang_name: str):
    """
    If deterministic parse failed, try LLM forced-choice mapping.
    Returns a dict like {"gender": "female"} or {} if unsure.
    """
    if ef == "gender":
        res = llm_classify_enum(user_text, "gender", ["male", "female"], lang_name)
        if res["confidence"] >= 0.5 and res["value"]:
            return {"gender": res["value"]}

    if ef == "category":
        res = llm_classify_enum(
            user_text, "category", ["SC", "ST", "OBC", "General", "EWS"], lang_name
        )
        if res["confidence"] >= 0.6 and res["value"]:
            return {"category": res["value"]}

    if ef == "is_student":
        res = llm_classify_enum(user_text, "is_student", [True, False], lang_name)
        if res["confidence"] >= 0.6 and (res["value"] is True or res["value"] is False):
            return {"is_student": res["value"]}

    # For choice(1/2/3) we handle in RECOMMEND stage (below), not here.
    return {}


def llm_classify_enum(text: str, field: str, options, lang_name: str):
    """
    Forced-choice classification to canonical values.
    Returns: {"value": <one of options> or None, "confidence": float 0..1}
    """
    sys = (
        "You are a strict classifier.\n"
        "Return ONLY valid JSON, no extra text.\n"
        'Schema: {"value": <one of OPTIONS or null>, "confidence": <number between 0 and 1>}\n'
        "If unsure, set value=null and confidence<0.6.\n"
    )

    # Add field-specific hints (helps a LOT for noisy Hindi STT)
    hint = ""
    if field == "gender":
        hint = 'Hints: male synonyms: "पुरुष","लड़का","आदमी". female synonyms: "महिला","लड़की","औरत".\n'
    elif field == "category":
        hint = (
            'Hints: SC synonyms: "एससी","दलित". ST synonyms: "एसटी","जनजाति". '
            'OBC synonyms: "ओबीसी","पिछड़ा". General synonyms: "जनरल","सामान्य". '
            'EWS synonyms: "ईडब्ल्यूएस".\n'
        )
    elif field == "is_student":
        hint = 'Hints: yes: "हाँ","हां","जी","हाँ जी". no: "नहीं","नही","ना".\n'
    elif field == "choice":
        hint = 'Hints: 1 synonyms: "एक","पहला". 2 synonyms: "दो","दू","दूसरा". 3 synonyms: "तीन","तीसरा".\n'

    prompt = (
        f"Field: {field}\n"
        f"OPTIONS: {options}\n"
        f"Language: {lang_name}\n"
        f"{hint}"
        f"Text: {text}\n"
        "Return JSON now."
    )

    # temperature=0.0 for deterministic enum classification (FIX #7)
    out = ollama_chat_extract(
        [{"role": "system", "content": sys}, {"role": "user", "content": prompt}]
    )
    data = _safe_json_loads(out) or {}

    val = data.get("value", None)
    conf = data.get("confidence", 0.0)
    try:
        conf = float(conf)
    except Exception:
        conf = 0.0

    if val not in options:
        val = None

    return {"value": val, "confidence": conf}


# ----------------------------
# MAIN
# ----------------------------
def process_turn(user_text: str, lang_name: str, memory: dict):
    if memory is None:
        memory = {}
    logger.info("TURN | stage=%s | text=%s", memory.get("stage"), user_text[:80])
    logger.debug("PROFILE: %s", memory.get("profile"))
    memory.setdefault("stage", "INTAKE")
    memory.setdefault("profile", {})
    memory.setdefault("pending_confirm", None)
    memory.setdefault("expected_field", None)
    memory.setdefault("goal", None)
    memory.setdefault("last_results", None)
    memory.setdefault("selected_scheme", None)
    memory.setdefault("field_retry_count", {})  # BUG #14 FIX
    memory.setdefault(
        "profile_trusted", {}
    )  # trust level per field — see _is_trusted_extraction
    # --- trace setup (per turn) ---
    trace = _trace_reset(memory)
    trace.append(f"stage={memory.get('stage')}")

    def set_stage(s: str):
        memory["stage"] = s
        trace.append(f"stage={s}")

    def ret(text: str):
        _trace_finalize(memory)
        return (text, memory)

    profile = memory["profile"]
    # BUG #6 FIX: store original text as goal BEFORE normalization
    original_text = user_text
    user_text = normalize_hi(user_text)

    def detect_inline_profile_update(text: str):
        upd = {}

        # age update — require keyword + minimum realistic age for inline updates.
        # A bare "1" or "5" without an age keyword is noise/test, not a real age.
        if ("उम्र" in text) or ("साल" in text) or ("वर्ष" in text):
            a = parse_age(text)
            if a is not None and a >= 10:
                upd["age"] = a
            elif a is not None:
                logger.info(
                    "Inline age %d skipped: below minimum realistic age (10) "
                    "for unsolicited inline extraction.",
                    a,
                )

        # income update
        if (
            ("आय" in text)
            or ("कमाई" in text)
            or ("लाख" in text)
            or ("₹" in text)
            or ("रुप" in text)
        ):
            inc = parse_income(text)
            if inc is not None:
                upd["annual_income"] = inc

        # category update
        if (
            ("श्रेणी" in text)
            or ("कैटेगरी" in text)
            or ("ओबीसी" in text)
            or ("एससी" in text)
            or ("एसटी" in text)
            or ("ईडब्ल्यूएस" in text)
            or ("जनरल" in text)
            or ("सामान्य" in text)
        ):
            c = parse_category(text)
            if c:
                upd["category"] = c

        # gender update
        if ("लिंग" in text) or ("महिला" in text) or ("पुरुष" in text):
            g = parse_gender(text)
            if g:
                upd["gender"] = g

        # student update
        if ("छात्र" in text) or ("स्टूडेंट" in text):
            yn = parse_yes_no(text)
            if yn is not None:
                upd["is_student"] = yn

        # state update (only if strong hint words exist)
        if (
            ("राज्य" in text)
            or ("में रहता" in text)
            or ("से हूँ" in text)
            or ("से हूं" in text)
        ):
            st = parse_state(text)
            if st:
                upd["state"] = st

        return upd

    # BUG #6 FIX: store original (pre-normalized) text as goal for better retrieval
    if memory["goal"] is None and memory["stage"] in ["INTAKE", "PROFILE_COLLECTION"]:
        memory["goal"] = original_text
        trace.append("goal=set")

    # 1) pending confirm has highest priority
    if memory["pending_confirm"]:
        pc = memory["pending_confirm"]
        t = user_text.lower()

        if "हाँ" in t or "हा" in t or "जी" in t or "yes" in t:
            profile[pc["field"]] = pc["new"]
            memory["pending_confirm"] = None
            # User explicitly confirmed the new value → always trusted
            memory.setdefault("profile_trusted", {})[pc["field"]] = True
            trace.append(f"pending_confirm=yes field={pc['field']} (trusted=True)")
            return ret("ठीक है, मैंने अपडेट कर दिया।")

        if "नहीं" in t or "मत" in t or "no" in t:
            memory["pending_confirm"] = None
            trace.append(f"pending_confirm=no field={pc['field']}")
            return ret("ठीक है, मैं पहले वाला मान ही रखूँगा।")

        trace.append("pending_confirm=unclear")
        return ret("कृपया सिर्फ 'हाँ' या 'नहीं' में बताइए।")

    # BUG #1 FIX: skip inline profile update during RECOMMEND and CONFIRM_SUBMIT.
    # In those stages "एक/दो/तीन" means a scheme choice, NOT age=1/2/3.
    # TRUST FIX: also skip for noise/short inputs that carry no profile signal.
    _noise_input = _is_noise_input(user_text)
    _skip_inline = (
        memory.get("stage") in ("RECOMMEND", "CONFIRM_SUBMIT") or _noise_input
    )
    if _noise_input and not memory.get("expected_field"):
        logger.info(
            "Noise/short input %r — skipping unprompted profile extraction.", user_text
        )
        trace.append("noise_input=skipping_inline_extraction")
    inline_updates = {} if _skip_inline else detect_inline_profile_update(user_text)

    if inline_updates:
        trace.append(f"inline_update_detected={','.join(inline_updates.keys())}")
        profile_trusted = memory.setdefault("profile_trusted", {})

        # Separate non-conflicting updates from conflicts
        safe = {}
        first_conflict = None
        for k, v in inline_updates.items():
            if k in profile and profile[k] != v:
                if first_conflict is None:
                    first_conflict = (k, v)
            else:
                safe[k] = v

        # Apply non-conflicting updates + assign trust level
        if safe:
            profile.update(safe)
            trace.append(f"inline_update_applied={','.join(safe.keys())}")
            for k, v in safe.items():
                trusted = _is_trusted_extraction(
                    k, v, user_text, via_expected_field=False
                )
                profile_trusted[k] = trusted
                logger.info("Inline field persisted: %s=%s trusted=%s", k, v, trusted)

        if first_conflict:
            k, v = first_conflict
            old_is_trusted = profile_trusted.get(k, False)
            if old_is_trusted:
                # Old value was reliably collected — ask before overwriting
                memory["pending_confirm"] = {"field": k, "old": profile[k], "new": v}
                trace.append(
                    f"contradiction field={k} old={profile[k]} new={v} (trusted_conflict)"
                )
                return ret(
                    f"आपने पहले {field_label(k)} {profile[k]} बताया था, अभी {v} कहा। "
                    f"क्या मैं {v} अपडेट कर दूँ? (हाँ/नहीं)"
                )
            else:
                # Old value came from a noise/low-confidence input — silently overwrite
                logger.info(
                    "Silent overwrite of untrusted inline field: %s: %s → %s",
                    k,
                    profile[k],
                    v,
                )
                trace.append(
                    f"silent_overwrite field={k} old={profile[k]} new={v} (old_untrusted)"
                )
                profile[k] = v
                trusted = _is_trusted_extraction(
                    k, v, user_text, via_expected_field=False
                )
                profile_trusted[k] = trusted

        # After update, recompute recommendations
        memory["expected_field"] = None
        memory["last_results"] = None  # force fresh retrieval after profile change
        set_stage("READY")

    # ------------------------------------------------------------------
    # STEP-5: selection + submit flow (stage handlers)
    # ------------------------------------------------------------------

    # BUG #2 + #3 FIX: on DONE, reset goal and last_results so new query starts fresh
    if memory.get("stage") == "DONE":
        memory["goal"] = original_text  # new query becomes new goal
        memory["last_results"] = None
        memory["expected_field"] = None
        memory["field_retry_count"] = {}
        set_stage("PROFILE_COLLECTION")  # fall through to retrieval, not RECOMMEND

    # --- Handle submit confirmation stage ---
    if memory.get("stage") == "CONFIRM_SUBMIT":
        memory["expected_field"] = None  # prevent profile prompts here
        yn = parse_yes_no(user_text)
        trace.append("confirm_submit=seen")

        if yn is None:
            trace.append("confirm_submit=ask_yes_no")
            return ret("क्या आप आवेदन सबमिट करना चाहते हैं? (हाँ/नहीं)")

        if yn is False:
            set_stage("RECOMMEND")
            trace.append("confirm_submit=no")
            return ret("ठीक है। आप किस योजना की जानकारी चाहते हैं? (1/2/3)")

        # yn True -> submit
        selected = memory.get("selected_scheme")
        if not selected:
            set_stage("RECOMMEND")
            trace.append("confirm_submit=yes_but_no_selected_scheme")
            return ret("मुझे आपकी चुनी हुई योजना नहीं मिल रही। कृपया 1/2/3 चुनिए।")

        trace.append("tool=submit_application")
        tracking_id = save_application(profile, selected)
        trace.append(f"tracking_id={tracking_id}")
        set_stage("DONE")
        return ret(
            f"✅ आपका आवेदन सबमिट कर दिया गया है। ट्रैकिंग आईडी: {tracking_id}\n"
            "आप चाहें तो दूसरी योजना भी देख सकते हैं (1/2/3)।"
        )

    # --- Handle scheme selection stage ---
    if memory.get("stage") == "RECOMMEND":
        memory["expected_field"] = None  # prevent profile prompts here

        ranked = memory.get("last_results")  # [(r,e,tag), ...]
        if not ranked:
            # if nothing stored, fall back to recompute recommendations
            set_stage("READY")
            trace.append("recommend=no_cached_results_fallback_ready")
        else:
            choice = parse_choice(user_text, max_n=min(3, len(ranked)))

            # Canonical forced-choice fallback for selection
            if choice is None:
                res = llm_classify_enum(user_text, "choice", [1, 2, 3], lang_name)
                if res["confidence"] >= 0.6 and res["value"]:
                    choice = int(res["value"])

            if choice is None:
                trace.append("select=invalid")
                return ret("कृपया 1/2/3 में से चुनिए।")

            r, e, tag = ranked[choice - 1]
            memory["selected_scheme"] = r
            set_stage("CONFIRM_SUBMIT")
            trace.append(f"select={choice}")
            trace.append(f"selected_scheme={r.get('scheme_id')}")

            docs = r.get("documents_hi", [])
            docs_text = " , ".join(docs) if docs else "दस्तावेज़ जानकारी उपलब्ध नहीं"

            reply = (
                f"{r['name_hi']}\n"
                f"- कैसे आवेदन करें: {r.get('apply_hi','जानकारी उपलब्ध नहीं')}\n"
                f"- जरूरी दस्तावेज़: {docs_text}\n\n"
                "क्या आप इस योजना के लिए आवेदन सबमिट करना चाहते हैं? (हाँ/नहीं)"
            )
            return ret(reply)

    # ------------------------------------------------------------------
    # PROFILE COLLECTION (deterministic parsing)
    # ------------------------------------------------------------------

    extracted = {}
    ef = memory.get("expected_field")

    if ef == "state":
        v = parse_state(user_text)
        if v:
            extracted["state"] = v
    elif ef == "age":
        v = parse_age(user_text)
        if v is not None:
            extracted["age"] = v
    elif ef == "annual_income":
        v = parse_income(user_text)
        if v is not None:
            extracted["annual_income"] = v
    elif ef == "category":
        v = parse_category(user_text)
        if v:
            extracted["category"] = v
    elif ef == "is_student":
        v = parse_yes_no(user_text)
        if v is not None:
            extracted["is_student"] = v
    elif ef == "gender":
        v = parse_gender(user_text)
        if v:
            extracted["gender"] = v

    # If expected field not parsed, ask again (NO LLM fallback)
    # if not extracted and ef is not None:
    #     trace.append(f"parse_failed expected_field={ef}")
    #     trace.append(f"ask_field={ef}")
    #     return ret(ask_for_field(ef))

    # BUG #14 FIX: track retries per field — skip after 3 failed attempts
    if not extracted and ef is not None:
        retry_counts = memory.setdefault("field_retry_count", {})
        retry_counts[ef] = retry_counts.get(ef, 0) + 1
        if retry_counts[ef] <= 3:
            extra2 = canonical_fallback_for_expected_field(user_text, ef, lang_name)
            if extra2:
                extracted.update(extra2)
                retry_counts[ef] = 0  # reset on success
            else:
                trace.append(
                    f"parse_failed expected_field={ef} retry={retry_counts[ef]}"
                )
                return ret(ask_for_field(ef))
        else:
            # After 3 failures, skip this optional field and move on
            logger.warning("Skipping field '%s' after 3 failed parse attempts.", ef)
            memory["expected_field"] = None
            retry_counts[ef] = 0
            trace.append(f"field_skipped={ef}")

    # If ef is None, allow optional LLM extraction (validated hard).
    # Skip entirely for noise inputs — LLM cannot extract meaningful data from
    # a bare "1", "test", or single syllable.
    if not extracted and ef is None and not _is_noise_input(user_text):
        trace.append("tool=llm_extract_profile")
        llm_data = llm_extract_profile(user_text, lang_name) or {}

        if "state" in llm_data:
            st = parse_state(str(llm_data["state"]))
            if st:
                extracted["state"] = st

        if "age" in llm_data:
            try:
                a = int(llm_data["age"])
                if 1 <= a <= 120:
                    extracted["age"] = a
            except Exception:
                pass

        if "annual_income" in llm_data:
            try:
                inc = int(llm_data["annual_income"])
                if 1000 <= inc <= 10**9:
                    extracted["annual_income"] = inc
            except Exception:
                pass

        if "category" in llm_data:
            c = parse_category(str(llm_data["category"]))
            if c:
                extracted["category"] = c

    # Contradiction check — only challenge values that were previously TRUSTED.
    # Untrusted old values (from noise/low-context inputs) are silently overwritten.
    profile_trusted = memory.setdefault("profile_trusted", {})
    for k, v in list(extracted.items()):
        if k in profile and profile[k] != v:
            old_is_trusted = profile_trusted.get(k, False)
            if old_is_trusted:
                memory["pending_confirm"] = {"field": k, "old": profile[k], "new": v}
                trace.append(
                    f"contradiction field={k} old={profile[k]} new={v} (trusted_conflict)"
                )
                return ret(
                    f"आपने पहले {field_label(k)} {profile[k]} बताया था, अभी {v} कहा। "
                    f"क्या मैं {v} अपडेट कर दूँ? (हाँ/नहीं)"
                )
            else:
                logger.info(
                    "Silent overwrite of untrusted field %s: %s → %s", k, profile[k], v
                )
                trace.append(
                    f"silent_overwrite field={k} old={profile[k]} new={v} (old_untrusted)"
                )

    if extracted:
        trace.append(f"profile_update={','.join(extracted.keys())}")
        # Assign trust level for each newly persisted field
        via_ef = ef is not None  # True when user was explicitly asked for this field
        for k, v in extracted.items():
            trusted = _is_trusted_extraction(k, v, user_text, via_expected_field=via_ef)
            profile_trusted[k] = trusted
            logger.info(
                "Field persisted: %s=%s via_ef=%s trusted=%s", k, v, via_ef, trusted
            )
    profile.update(extracted)

    # stage transition
    if memory["stage"] == "INTAKE":
        set_stage("PROFILE_COLLECTION")

    # ask required fields
    missing = [f for f in REQUIRED_FIELDS if f not in profile]
    if missing:
        memory["expected_field"] = missing[0]
        trace.append(f"ask_field={missing[0]}")
        return ret(ask_for_field(missing[0]))

    # ------------------------------------------------------------------
    # RECOMMENDATION
    # ------------------------------------------------------------------
    set_stage("READY")
    memory["expected_field"] = None

    if search_schemes is None:
        trace.append("retriever=missing")
        return ret("आपकी जानकारी मिल गई। अभी retriever tool सेट नहीं है।")

    query = rewrite_query(memory.get("goal") or user_text)
    trace.append(f"tool=retriever(query={query}, top_k=3)")
    results = search_schemes(query, top_k=3)
    trace.append(f"retriever.results={len(results)}")

    if not results:
        return ret(
            "मुझे अभी कोई उपयुक्त योजना नहीं मिली। आप किस तरह की मदद चाहते हैं (शिक्षा/स्वास्थ्य/घर/नौकरी)?"
        )

    msg = "आपके लिए ये योजनाएँ उपयोगी हो सकती हैं:\n"
    ranked = []

    for r in results:
        trace.append(f"tool=eligibility({r['scheme_id']})")
        e = check_eligibility(r["scheme_id"], profile)

        if e["status"] == "eligible":
            tag = "✅ पात्र"
        elif e["status"] == "not_eligible":
            tag = "❌ पात्र नहीं"
        else:
            tag = "⚠️ जानकारी चाहिए"

        ranked.append((r, e, tag))

    for i, (r, e, tag) in enumerate(ranked, 1):
        msg += f"\n{i}) {r['name_hi']} {tag}\n"
        msg += f"   - {r['summary_hi']}\n"
        if e.get("checks"):
            first = e["checks"][0]
            if first.get("explain_hi"):
                msg += f"   - कारण: {first['explain_hi']}\n"

    # BUG #4 FIX: only ask about eligibility-missing fields that aren't already collected.
    # Skip REQUIRED_FIELDS already in profile to avoid infinite collection loop.
    top_missing = ranked[0][1].get("missing_fields", []) if ranked else []
    # Filter to only truly absent fields
    top_missing = [f for f in top_missing if f not in profile]
    if top_missing:
        mfield = top_missing[0]
        memory["expected_field"] = mfield
        memory["last_results"] = (
            ranked  # cache BEFORE returning so re-entry skips retrieval
        )
        set_stage("RECOMMEND")  # go to RECOMMEND not PROFILE_COLLECTION to avoid loop
        # But we need one more field — ask it then go to RECOMMEND
        memory["stage"] = "PROFILE_COLLECTION"
        trace.append(f"eligibility.top_missing={mfield}")
        trace.append(f"ask_field={mfield}")
        return ret(
            f"{msg}\nइस योजना की पात्रता जांचने के लिए एक सवाल: {ask_for_field(mfield)}"
        )

    msg += "\nआप किस योजना की आवेदन प्रक्रिया जानना चाहते हैं? (1/2/3)"
    set_stage("RECOMMEND")
    memory["last_results"] = ranked
    return ret(msg)
