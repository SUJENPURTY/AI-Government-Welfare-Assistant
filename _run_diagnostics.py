"""
Full diagnostic script for Welfare-Voice-Agent.
Run with: conda run -n welfare-voice python _run_diagnostics.py
"""
import sys, os, json, traceback, time
sys.stdout.reconfigure(encoding="utf-8")

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)  # ensure CWD = project root

PASS = "PASS"
FAIL = "FAIL"
WARN = "WARN"
results = []

def check(label, fn):
    try:
        msg = fn()
        results.append((PASS, label, msg or ""))
        print(f"  [PASS] {label}: {msg or 'OK'}")
    except Exception as e:
        results.append((FAIL, label, str(e)))
        print(f"  [FAIL] {label}: {e}")
        traceback.print_exc()

def warn(label, fn):
    try:
        msg = fn()
        results.append((WARN if msg else PASS, label, msg or ""))
        print(f"  [{'WARN' if msg else 'PASS'}] {label}: {msg or 'OK'}")
    except Exception as e:
        results.append((FAIL, label, str(e)))
        print(f"  [FAIL] {label}: {e}")

print("\n" + "="*60)
print("  WELFARE VOICE AGENT — DIAGNOSTIC REPORT")
print("="*60)

# ── 1. Python version ────────────────────────────────────────
print("\n[1] Python / Environment")
check("Python >= 3.10", lambda: f"{sys.version.split()[0]}" if sys.version_info >= (3,10) else (_ for _ in ()).throw(RuntimeError(f"Need 3.10+, got {sys.version}")))
check("CWD = project root", lambda: f"{ROOT}" if os.path.exists(os.path.join(ROOT, "app.py")) else (_ for _ in ()).throw(RuntimeError("app.py not found in CWD")))

# ── 2. Core imports ──────────────────────────────────────────
print("\n[2] Core Library Imports")
check("gradio", lambda: __import__("gradio").__version__)
check("fastapi", lambda: __import__("fastapi").__version__)
check("uvicorn", lambda: __import__("uvicorn").__version__)
check("numpy", lambda: __import__("numpy").__version__)
check("requests", lambda: __import__("requests").__version__)
check("python-dotenv", lambda: __import__("dotenv").__version__ if hasattr(__import__("dotenv"), "__version__") else "ok")

# ── 3. Speech imports ────────────────────────────────────────
print("\n[3] Speech Library Imports")
check("faster_whisper", lambda: __import__("faster_whisper") and "ok")
check("ctranslate2", lambda: f"v{__import__('ctranslate2').__version__}")
check("gtts", lambda: __import__("gtts") and "ok")
check("soundfile", lambda: __import__("soundfile").__version__)
check("av (PyAV)", lambda: __import__("av").__version__)

# ── 4. ML imports ────────────────────────────────────────────
print("\n[4] ML Library Imports")
check("torch", lambda: __import__("torch").__version__)
check("sentence_transformers", lambda: __import__("sentence_transformers").__version__)
check("transformers", lambda: __import__("transformers").__version__)
check("faiss", lambda: __import__("faiss") and "ok")

# ── 5. CUDA / GPU detection ──────────────────────────────────
print("\n[5] CUDA / GPU Detection")
import ctranslate2
check("CTranslate2 CUDA devices", lambda: f"{ctranslate2.get_cuda_device_count()} device(s)")
import torch
warn("PyTorch CUDA (expected False — CPU-only install)", lambda: None if not torch.cuda.is_available() else "PyTorch CUDA is available (unexpected)")
check("CTranslate2 CUDA >= 1", lambda: "OK" if ctranslate2.get_cuda_device_count() >= 1 else (_ for _ in ()).throw(RuntimeError("No CUDA device in CTranslate2")))

# ── 6. Project module imports ────────────────────────────────
print("\n[6] Project Module Imports")
check("speech.py imports", lambda: __import__("speech") and "ok")
check("llm_backends.py imports", lambda: __import__("llm_backends") and "ok")

# tools
import importlib.util
def load_tool(name, path):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "tools", path))
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

check("tools/eligibility.py imports", lambda: load_tool("eligibility", "eligibility.py") and "ok")
check("tools/application_store.py imports", lambda: load_tool("application_store", "application_store.py") and "ok")
check("tools/retriever.py imports", lambda: load_tool("retriever", "retriever.py") and "ok")

# ── 7. Data files ────────────────────────────────────────────
print("\n[7] Data Files")
data_files = {
    "schemes.jsonl": "data/schemes.jsonl",
    "rules.json":    "data/rules.json",
    "faiss.index":   "data/faiss.index",
    "meta.json":     "data/meta.json",
}
for label, rel in data_files.items():
    path = os.path.join(ROOT, rel)
    check(label, lambda p=path, l=rel: f"{os.path.getsize(p)} bytes" if os.path.exists(p) else (_ for _ in ()).throw(FileNotFoundError(f"{l} missing")))

# ── 8. Ollama connectivity ───────────────────────────────────
print("\n[8] Ollama Connectivity")
import requests as req

def check_ollama_version():
    r = req.get("http://localhost:11434/api/version", timeout=(3, 5))
    return f"HTTP {r.status_code} — {r.json().get('version','?')}"

def check_ollama_models():
    r = req.get("http://localhost:11434/api/tags", timeout=(3, 5))
    models = [m["name"] for m in r.json().get("models", [])]
    return ", ".join(models)

def check_ollama_generate():
    r = req.post("http://localhost:11434/api/generate",
                 json={"model": "gemma3:latest", "prompt": "say hi", "stream": False},
                 timeout=(5, 30))
    r.raise_for_status()
    return f"HTTP {r.status_code} — response length {len(r.json().get('response',''))}"

check("Ollama /api/version", check_ollama_version)
check("Ollama /api/tags (model list)", check_ollama_models)
warn("Ollama gemma3 generate test", check_ollama_generate)

# ── 9. Preload endpoint test ─────────────────────────────────
print("\n[9] Ollama Preload Endpoint Test")
def check_preload_generate():
    r = req.post("http://localhost:11434/api/generate",
                 json={"model": "gemma3:latest", "prompt": "", "keep_alive": -1, "stream": False},
                 timeout=(5, 30))
    return f"HTTP {r.status_code}"

def check_preload_chat_empty():
    r = req.post("http://localhost:11434/api/chat",
                 json={"model": "gemma3:latest", "messages": [], "stream": False},
                 timeout=(5, 10))
    return f"HTTP {r.status_code} — {'OK' if r.status_code == 200 else 'FAIL (empty messages not supported)'}"

check("/api/generate with empty prompt (correct preload)", check_preload_generate)
warn("/api/chat with empty messages (current code - expect 500)", check_preload_chat_empty)

# ── 10. FAISS retriever functional test ─────────────────────
print("\n[10] FAISS Retriever Functional Test")
def test_retriever():
    sys.path.insert(0, ROOT)
    from tools.retriever import search_schemes
    t0 = time.time()
    results_r = search_schemes("छात्रवृत्ति चाहिए", top_k=3)
    elapsed = time.time() - t0
    if not results_r:
        raise RuntimeError("No results returned")
    top = results_r[0]
    return f"{len(results_r)} results in {elapsed:.2f}s — top: {top['scheme_id']} (score={top['score']})"

check("search_schemes('छात्रवृत्ति चाहिए')", test_retriever)

def test_retriever_housing():
    from tools.retriever import search_schemes
    results_r = search_schemes("घर बनाने की योजना", top_k=3)
    ids = [r["scheme_id"] for r in results_r]
    return f"results: {ids}"

check("search_schemes('घर बनाने की योजना')", test_retriever_housing)

# ── 11. Eligibility functional test ─────────────────────────
print("\n[11] Eligibility Functional Test")
def test_eligibility_eligible():
    from tools.eligibility import check_eligibility
    profile = {"age": 25, "state": "Bihar", "annual_income": 150000, "category": "OBC", "is_student": True}
    r = check_eligibility("nsp", profile)
    return f"status={r['status']} missing={r['missing_fields']}"

def test_eligibility_missing():
    from tools.eligibility import check_eligibility
    profile = {"state": "Bihar"}
    r = check_eligibility("nsp", profile)
    return f"status={r['status']} missing={r['missing_fields']}"

def test_eligibility_bool_fix():
    from tools.eligibility import check_eligibility
    # Bug #8: age=1 should NOT be coerced to bool True
    profile = {"age": 1, "state": "Bihar"}
    r = check_eligibility("pmsby", profile)  # pmsby requires age 18-70
    assert r["status"] in ("not_eligible", "unknown"), f"Expected not_eligible/unknown, got {r['status']}"
    return f"age=1 correctly handled: status={r['status']}"

check("check_eligibility (eligible path)", test_eligibility_eligible)
check("check_eligibility (missing fields)", test_eligibility_missing)
check("check_eligibility (bool coerce fix: age=1)", test_eligibility_bool_fix)

# ── 12. Application store test ───────────────────────────────
print("\n[12] Application Store Test")
def test_app_store():
    from tools.application_store import save_application, load_applications
    profile = {"age": 25, "state": "Bihar", "category": "OBC"}
    scheme  = {"scheme_id": "test_diag", "name_hi": "डायग्नोस्टिक टेस्ट योजना"}
    tid = save_application(profile, scheme)
    assert len(tid) == 10, f"tracking_id length wrong: {len(tid)}"
    apps = load_applications()
    assert any(a["tracking_id"] == tid for a in apps), "Record not found after save"
    return f"tracking_id={tid}"

check("save_application + load_applications", test_app_store)

# ── 13. STT module test (no audio — cold load check) ─────────
print("\n[13] STT Module Load Test")
def test_speech_import():
    import speech
    return f"device={speech._DEVICE} compute={speech._COMPUTE_TYPE} model_size={speech._MODEL_SIZE}"

def test_tts_to_file():
    import speech, os
    path = speech.tts_to_file("परीक्षण", "hi")
    if not path or not os.path.exists(path):
        raise RuntimeError("TTS returned no file")
    size = os.path.getsize(path)
    return f"file={os.path.basename(path)} size={size} bytes"

check("speech.py CUDA auto-detect", test_speech_import)
warn("tts_to_file('परीक्षण', 'hi') [requires internet]", test_tts_to_file)

# ── 14. app.py syntax check ──────────────────────────────────
print("\n[14] app.py Syntax Check")
import ast
def check_app_syntax():
    with open(os.path.join(ROOT, "app.py"), encoding="utf-8") as f:
        src = f.read()
    ast.parse(src)
    # Check for known issue patterns
    issues = []
    if "lambda: None" in src:
        issues.append("lambda: None used for audio clear (should be gr.update)")
    if "demo.queue()" not in src:
        issues.append("demo.queue() missing")
    if 'type="messages"' not in src:
        issues.append("Chatbot type='messages' missing")
    if issues:
        return "WARNINGS: " + "; ".join(issues)
    return "Syntax OK, no known patterns detected"

check("app.py syntax + pattern check", check_app_syntax)

# ── 15. agent_core.py syntax check ──────────────────────────
print("\n[15] agent_core.py Syntax Check")
def check_agent_syntax():
    with open(os.path.join(ROOT, "agent_core.py"), encoding="utf-8") as f:
        src = f.read()
    ast.parse(src)
    issues = []
    if "_skip_inline" not in src:
        issues.append("BUG#1 fix (_skip_inline guard) missing")
    if "original_text" not in src:
        issues.append("BUG#6 fix (original_text for goal) missing")
    if "field_retry_count" not in src:
        issues.append("BUG#14 fix (retry counter) missing")
    return ("WARNINGS: " + "; ".join(issues)) if issues else "All critical fixes present"

check("agent_core.py syntax + fix verification", check_agent_syntax)

# ── Summary ──────────────────────────────────────────────────
print("\n" + "="*60)
print("  SUMMARY")
print("="*60)
passed = [r for r in results if r[0] == PASS]
warned = [r for r in results if r[0] == WARN]
failed = [r for r in results if r[0] == FAIL]
print(f"\n  PASS: {len(passed)}  WARN: {len(warned)}  FAIL: {len(failed)}")
if failed:
    print("\n  FAILURES:")
    for _, label, msg in failed:
        print(f"    ✗ {label}: {msg}")
if warned:
    print("\n  WARNINGS:")
    for _, label, msg in warned:
        print(f"    ⚠ {label}: {msg}")
print()
