"""Genuine Groq check for AgriMind AI - makes REAL requests with your FREE Groq key (6 short calls, free tier).

Run it on your computer (or in Render's Shell) after setting GROQ_API_KEY:
    cd backend
    Windows:      set GROQ_API_KEY=gsk_...      then   python scripts\\groq_check.py
    Linux/macOS:  GROQ_API_KEY=gsk_... python scripts/groq_check.py
It uses a temporary database (your real data is untouched), prints PASS/FAIL per step and writes
backend/groq_check_report.md. The key is never printed or written to the report.
"""
import json
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("AGRIMIND_STORE", tempfile.mkdtemp(prefix="agrimind_groqcheck_"))
os.environ.setdefault("EMBEDDING_BACKEND", "tfidf")  # same keyword retrieval as the deployed lite build

from app import core, llm, rag  # noqa: E402

core.init_db()
for k in ("llm_provider", "groq_base_url", "groq_model", "groq_api_key", "llm_timeout"):
    core.set_setting(k, None)  # use the environment / defaults only
core.set_setting("llm_provider", "groq")
KEY = core.get_setting("groq_api_key")
if not KEY:
    sys.exit("GROQ_API_KEY is not set. Create a free key at https://console.groq.com/keys, then run:\n"
             "  set GROQ_API_KEY=gsk_...   (Windows)   or   export GROQ_API_KEY=gsk_...   (Linux/macOS)")
MODEL = core.get_setting("groq_model")
results = []


def step(name, fn):
    t0 = time.perf_counter()
    try:
        detail = fn()
        results.append({"step": name, "ok": True, "seconds": round(time.perf_counter() - t0, 2), "detail": detail})
        print(f"PASS  {name}")
        if detail:
            print("      " + json.dumps(detail, ensure_ascii=False)[:600])
    except Exception as e:  # noqa: BLE001
        msg = str(e).replace(KEY, "***")
        results.append({"step": name, "ok": False, "seconds": round(time.perf_counter() - t0, 2), "error": msg})
        print(f"FAIL  {name}: {msg}")


print(f"Groq base URL: {core.get_setting('groq_base_url')}   model: {MODEL}   key: set (hidden)\n")
rag.store.load()
rag.seed_demo_documents()


def models():
    m = llm.list_models()
    if m.get("error"):
        raise RuntimeError(m["error"])
    if MODEL not in m["models"]:
        raise RuntimeError(f"{MODEL} is NOT available to this key. Available: {', '.join(m['models'])}")
    return {"model_available": True, "models_on_this_key": len(m["models"])}


def connection():
    t = llm.connection_test()
    if not t["ok"]:
        raise RuntimeError(f"{t.get('kind')}: {t.get('error')}")
    return {"answer": t["text"], "latency_s": round(t["latency_ms"] / 1000, 2), "usage": t["usage"], "limits": t.get("rate_limits")}


def agri_question():
    r = rag.answer("How should I manage late blight in tomato during the monsoon in Karnataka?", "en")
    if r.get("fallback"):
        raise RuntimeError(r.get("error"))
    if not r["citations"]:
        raise RuntimeError("no sources retrieved")
    return {"answer": r["text"], "sources": [c["title"] for c in r["citations"]],
            "groundedness": r["grounding"].get("groundedness"), "latency_s": round(r["latency_ms"] / 1000, 2), "usage": r["usage"]}


def follow_up():
    q1 = "What is the recommended spacing for ragi transplanting?"
    a1 = rag.answer(q1, "en")
    if a1.get("fallback"):
        raise RuntimeError(a1.get("error"))
    hist = [{"role": "user", "content": q1}, {"role": "assistant", "content": a1["text"]}]
    a2 = rag.answer("And how many seedlings per hill?", "en", history=hist)
    if a2.get("fallback"):
        raise RuntimeError(a2.get("error"))
    return {"follow_up_answer": a2["text"]}


def invalid_key():
    core.set_setting("groq_api_key", "gsk_thisIsNotARealKey000000000000000000000000000000")
    try:
        llm.generate("s", [{"role": "user", "content": "hi"}], max_tokens=50)
        raise RuntimeError("an invalid key was accepted")
    except llm.LLMUnavailable as e:
        if e.kind != "auth":
            raise RuntimeError(f"expected an auth error, got {e.kind}: {e}")
        return {"reported_as": e.kind, "message": str(e)}
    finally:
        core.set_setting("groq_api_key", None)


def unknown_model():
    core.set_setting("groq_model", "no-such-model-agrimind")
    try:
        llm.generate("s", [{"role": "user", "content": "hi"}], max_tokens=50)
        raise RuntimeError("an unknown model was accepted")
    except llm.LLMUnavailable as e:
        if e.kind != "model":
            raise RuntimeError(f"expected a model error, got {e.kind}: {e}")
        return {"reported_as": e.kind, "message": str(e)}
    finally:
        core.set_setting("groq_model", None)


step("1. API key works and the model is available on the free tier", models)
step("2. Admin connection test (real request)", connection)
step("3. Real agricultural question with RAG and citations", agri_question)
step("4. Follow-up question uses conversation history", follow_up)
step("5. Invalid API key is reported clearly", invalid_key)
step("6. Unknown model is reported clearly", unknown_model)

passed = sum(r["ok"] for r in results)
print(f"\n{passed}/{len(results)} steps passed")
lines = [f"# Groq check - {time.strftime('%Y-%m-%d %H:%M')}", "", f"Model: `{MODEL}` - {passed}/{len(results)} steps passed", ""]
for r in results:
    lines.append(f"## {'PASS' if r['ok'] else 'FAIL'} - {r['step']} ({r['seconds']} s)")
    lines.append("```json\n" + json.dumps(r.get("detail") or {"error": r.get("error")}, indent=2, ensure_ascii=False).replace(KEY, "***") + "\n```")
(ROOT / "groq_check_report.md").write_text("\n".join(lines), encoding="utf-8")
print(f"Report: {ROOT / 'groq_check_report.md'}")
sys.exit(0 if passed == len(results) else 1)
