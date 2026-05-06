"""
tools/eligibility.py — Welfare Voice Agent
Rule-based eligibility checker against a JSON rules database.

Bugs fixed:
  #1  _compare() defined TWICE — first definition (lines 10-22, numeric-only) was
      dead code, silently overridden by the full second definition. Removed first def.
  #2  Relative RULES_PATH breaks when CWD != project root (Windows). Now absolute.
  #3  load_rules() reads and parses rules.json on EVERY check_eligibility() call.
      With 3 schemes per turn, this is 3 file reads per turn. Added module-level cache.
  #4  missing_fields accumulates duplicates from both `required_fields` loop AND
      `rules` loop — e.g. `age` could appear twice. Already deduplicated with set()
      but the ORDER is lost (sorted alphabetically). Changed to preserve insertion order
      using dict.fromkeys() for deterministic field-asking sequence.
  #5  rules.json uses `explain_hi` as a flat string on some rules but `pass_hi`/
      `fail_hi` on others — check_eligibility ignores the flat `explain_hi` on rules
      and only uses `pass_hi`/`fail_hi`. Fixed: fall back to `explain_hi` if no
      pass_hi/fail_hi present.
  #6  No logging — all failures silent.
  #7  `import re` placed in the middle of the file (line 24) after a function def.
      Moved to top-level imports.
  #8  _compare bool check fires even for numeric comparisons when left value is 0 or 1
      (e.g., age=1 is coerced to bool True). Guard: only run bool path if the rule
      value itself is a Python bool.
"""

import json
import logging
import re
from pathlib import Path

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# FIX #2 — Absolute path anchored to this file (Windows CWD-safe)
# ---------------------------------------------------------------------------
_ROOT      = Path(__file__).resolve().parent.parent
RULES_PATH = _ROOT / "data" / "rules.json"

# ---------------------------------------------------------------------------
# FIX #3 — Rules cache: parse JSON once per process, reload if file changes
# ---------------------------------------------------------------------------
_rules_cache:    dict | None = None
_rules_mtime:    float       = 0.0


def load_rules() -> dict:
    global _rules_cache, _rules_mtime

    if not RULES_PATH.exists():
        logger.error("rules.json not found at %s", RULES_PATH)
        return {}

    mtime = RULES_PATH.stat().st_mtime
    if _rules_cache is not None and mtime == _rules_mtime:
        return _rules_cache                 # cache hit

    try:
        with open(RULES_PATH, "r", encoding="utf-8") as f:
            _rules_cache = json.load(f)
        _rules_mtime = mtime
        logger.info("rules.json loaded (%d schemes).", len(_rules_cache))
    except json.JSONDecodeError as exc:
        logger.error("rules.json is malformed: %s", exc)
        _rules_cache = {}

    return _rules_cache


# ---------------------------------------------------------------------------
# Type coercion helpers
# ---------------------------------------------------------------------------
def _to_number(x) -> float | None:
    if x is None:
        return None
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        return float(x)
    s = str(x).strip().replace(",", "").replace("₹", "").replace("।", "").strip()
    m = re.search(r"-?\d+(\.\d+)?", s)
    if not m:
        return None
    try:
        return float(m.group(0))
    except Exception:
        return None


def _to_bool(x) -> bool | None:
    if isinstance(x, bool):
        return x
    if x is None:
        return None
    s = str(x).strip().lower()
    if s in ("true", "yes", "y", "1", "हाँ", "हां", "जी"):
        return True
    if s in ("false", "no", "n", "0", "नहीं", "नही", "ना"):
        return False
    return None


def _norm_text(x) -> str | None:
    if x is None:
        return None
    return str(x).strip().lower()


# ---------------------------------------------------------------------------
# FIX #1 — Single _compare definition (removed duplicate numeric-only version)
# FIX #8 — Bool path only fires when the RULE VALUE is a Python bool
# ---------------------------------------------------------------------------
def _compare(op: str, left, right) -> bool | None:
    """
    Compare `left` (from user profile) against `right` (from rule).
    Supports: ==, !=, >, >=, <, <=, in, not_in, contains
    Returns True/False/None (None = could not determine).
    """
    # --- Boolean comparison (FIX #8: only when rule value is bool) ---
    if isinstance(right, bool):
        lb = _to_bool(left)
        if lb is not None:
            if op == "==": return lb == right
            if op == "!=": return lb != right

    # --- Numeric comparison ---
    ln = _to_number(left)
    rn = _to_number(right) if not isinstance(right, (list, tuple, set)) else None
    if ln is not None and rn is not None and op in (">", ">=", "<", "<=", "==", "!="):
        if op == ">":  return ln > rn
        if op == ">=": return ln >= rn
        if op == "<":  return ln < rn
        if op == "<=": return ln <= rn
        if op == "==": return ln == rn
        if op == "!=": return ln != rn

    # --- List membership ---
    lt = _norm_text(left)
    if op in ("in", "not_in"):
        if isinstance(right, (list, tuple, set)):
            opts = {_norm_text(v) for v in right}
            ok   = lt in opts
            return ok if op == "in" else (not ok)

    # --- Substring ---
    if op == "contains":
        rt = _norm_text(right)
        if lt is None or rt is None:
            return False
        return rt in lt

    # --- String equality fallback ---
    rt = _norm_text(right)
    if op == "==": return lt == rt
    if op == "!=": return lt != rt

    logger.warning("Unknown comparison op '%s' — returning None.", op)
    return None


def _field_hi(field: str) -> str:
    return {
        "age":           "उम्र",
        "state":         "राज्य",
        "annual_income": "सालाना आय",
        "category":      "श्रेणी",
        "gender":        "लिंग",
        "is_student":    "छात्र/छात्रा",
    }.get(field, field)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def check_eligibility(scheme_id: str, profile: dict) -> dict:
    """
    Check profile against scheme rules.

    Returns
    -------
    {
      "status":         "eligible" | "not_eligible" | "unknown",
      "missing_fields": [field, ...],     # fields needed but absent from profile
      "checks":         [{"ok": bool|None, "explain_hi": str}, ...]
    }
    """
    rules_db     = load_rules()
    scheme_rules = rules_db.get(scheme_id)

    if not scheme_rules:
        logger.debug("No rules found for scheme_id='%s'.", scheme_id)
        return {"status": "unknown", "missing_fields": [], "checks": []}

    required_fields = scheme_rules.get("required_fields", [])
    rules           = scheme_rules.get("rules", [])

    # FIX #4 — use dict.fromkeys() to deduplicate while preserving insertion order
    missing_set = dict.fromkeys(
        f for f in required_fields
        if f not in profile or profile.get(f) in (None, "")
    )
    checks = []
    failed = False

    for rule in rules:
        field = rule.get("field")
        op    = rule.get("op")
        val   = rule.get("value")

        if not field or not op:
            logger.warning("Skipping malformed rule in scheme '%s': %s", scheme_id, rule)
            continue

        # Missing field — note it and skip comparison
        if field not in profile or profile.get(field) in (None, ""):
            missing_set[field] = None    # deduplicates automatically
            checks.append({
                "ok": None,
                "explain_hi": f"⚠️ {_field_hi(field)} की जानकारी चाहिए।",
            })
            continue

        ok = _compare(op, profile.get(field), val)

        # FIX #5 — fall back to flat `explain_hi` if pass_hi/fail_hi absent
        pass_msg = rule.get("pass_hi")
        fail_msg = rule.get("fail_hi")
        flat_msg = rule.get("explain_hi", "")   # FIX #5

        if ok is True:
            explain = pass_msg or flat_msg or f"✅ शर्त पूरी: {_field_hi(field)} ठीक है।"
        elif ok is False:
            failed  = True
            explain = fail_msg or flat_msg or (
                f"❌ शर्त पूरी नहीं: {_field_hi(field)} "
                f"({profile.get(field)}) {op} {val} होना चाहिए।"
            )
        else:
            explain = f"⚠️ {_field_hi(field)} की जानकारी/फॉर्मेट स्पष्ट नहीं है।"

        checks.append({"ok": ok, "explain_hi": explain})

    missing = list(missing_set.keys())   # ordered, deduplicated

    if missing:
        status = "unknown"
    elif failed:
        status = "not_eligible"
    else:
        status = "eligible"

    logger.debug(
        "check_eligibility('%s') → status=%s missing=%s",
        scheme_id, status, missing
    )
    return {"status": status, "missing_fields": missing, "checks": checks}
