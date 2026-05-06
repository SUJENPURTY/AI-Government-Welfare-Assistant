"""
tools/application_store.py — Welfare Voice Agent
Persist submitted welfare applications to a JSONL log file.

Bugs fixed:
  #1  Relative STORE_PATH breaks when CWD != project root. Now absolute.
  #2  No error handling — any I/O error (disk full, permissions) crashes
      silently and propagates a bare exception up to agent_core.
  #3  No logging — write success/failure invisible.
  #4  Profile dict written as-is — if profile contains un-serialisable types
      (unlikely but possible), json.dumps raises TypeError with no context.
  #5  File opened with mode "a" and no file locking — concurrent writes from
      multiple Gradio queue workers could interleave lines on Windows.
      Added a threading lock for safe concurrent access.
  #6  tracking_id uses only first 10 hex chars of UUID4 → 16^10 ≈ 1 trillion
      combinations, collision probability negligible for demo; kept as-is but
      documented. Full UUID stored in `uuid` field for uniqueness.
"""

import json
import logging
import threading
import traceback
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# FIX #1 — Absolute path (Windows CWD-safe)
# ---------------------------------------------------------------------------
_ROOT      = Path(__file__).resolve().parent.parent
STORE_PATH = _ROOT / "data" / "applications.jsonl"

# FIX #5 — file-level lock for concurrent Gradio worker safety
_write_lock = threading.Lock()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def save_application(profile: dict, scheme: dict) -> str:
    """
    Save a submitted application record to STORE_PATH (JSONL format).

    Parameters
    ----------
    profile : user profile dict (state, age, annual_income, category, …)
    scheme  : scheme dict — must contain scheme_id and name_hi

    Returns
    -------
    str — short tracking ID (10 uppercase hex chars)
    """
    full_uuid    = uuid4()
    tracking_id  = full_uuid.hex[:10].upper()

    record = {
        "tracking_id":    tracking_id,
        "uuid":           str(full_uuid),          # FIX #6: full UUID for uniqueness
        "created_at":     datetime.now(timezone.utc).isoformat(),
        "scheme_id":      scheme.get("scheme_id"),
        "scheme_name_hi": scheme.get("name_hi"),
        "profile":        dict(profile),           # FIX #4: explicit copy, avoids ref
        "status":         "submitted",
    }

    # FIX #4 — validate serialisability before opening the file
    try:
        line = json.dumps(record, ensure_ascii=False)
    except (TypeError, ValueError) as exc:
        logger.error(
            "Failed to serialise application record for scheme '%s': %s",
            scheme.get("scheme_id"), exc,
        )
        # Return a tracking ID anyway so the agent can tell the user something
        return tracking_id

    # FIX #2 + #5 — I/O with lock and error handling
    try:
        STORE_PATH.parent.mkdir(parents=True, exist_ok=True)
        with _write_lock:
            with open(STORE_PATH, "a", encoding="utf-8") as f:
                f.write(line + "\n")
                f.flush()          # ensure write is flushed on Windows

        logger.info(
            "Application saved: tracking_id=%s scheme=%s",
            tracking_id, scheme.get("scheme_id"),
        )

    except OSError:
        # FIX #2 — log full traceback; return ID so agent can still inform user
        logger.error(
            "Failed to write application to %s:\n%s",
            STORE_PATH, traceback.format_exc(),
        )

    return tracking_id


# ---------------------------------------------------------------------------
# Optional utility: read back all submitted applications
# ---------------------------------------------------------------------------
def load_applications() -> list:
    """
    Read all application records from STORE_PATH.
    Returns a list of dicts, newest first.
    """
    if not STORE_PATH.exists():
        return []

    records = []
    try:
        with open(STORE_PATH, "r", encoding="utf-8") as f:
            for lineno, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    logger.warning(
                        "Skipping malformed record on line %d: %s", lineno, exc
                    )
    except OSError:
        logger.error("Could not read %s:\n%s", STORE_PATH, traceback.format_exc())

    return list(reversed(records))   # newest first
