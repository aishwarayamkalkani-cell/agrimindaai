"""LIVE Groq tests: real requests to api.groq.com with your free key (about 5 short calls).

Skipped unless GROQ_API_KEY is set:
    GROQ_API_KEY=gsk_... python -m pytest -q tests/test_groq_live.py
"""
import os
import re

import pytest

from app import core, llm, rag

KEY = os.environ.get("GROQ_API_KEY", "").strip()
MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-20b")
pytestmark = pytest.mark.skipif(not KEY or KEY.startswith("your_"), reason="GROQ_API_KEY not set - live Groq tests skipped")


@pytest.fixture(scope="module")
def ready():
    core.init_db()
    for k, v in (("llm_provider", "groq"), ("groq_base_url", "https://api.groq.com/openai/v1"), ("groq_api_key", KEY),
                 ("groq_model", MODEL), ("llm_timeout", "60")):
        core.set_setting(k, v)
    rag.store.load()
    rag.seed_demo_documents()
    yield
    for k in ("llm_provider", "groq_base_url", "groq_api_key", "groq_model", "llm_timeout"):
        core.set_setting(k, None)


def test_live_model_is_available(ready):
    m = llm.list_models()
    assert not m.get("error"), m.get("error")
    assert MODEL in m["models"], f"{MODEL} is not available to this key: {m['models']}"


def test_live_connection_test(ready):
    t = llm.connection_test()
    assert t["ok"], t.get("error")
    assert t["key_valid"] and t["model_available"] and t["text"] and t["usage"]["total_tokens"] > 0


def test_live_agricultural_rag_answer(ready):
    r = rag.answer("How should I manage late blight in tomato during the monsoon?", "en")
    assert not r.get("fallback"), r.get("error")
    assert r["provider"] == "groq" and len(r["text"]) > 80 and r["citations"]
    assert re.search(r"\[\d\]", r["text"]), "expected [n] citations in the answer"


def test_live_invalid_key_is_reported(ready):
    core.set_setting("groq_api_key", "gsk_thisIsNotARealKey000000000000000000000000000000")
    try:
        with pytest.raises(llm.LLMUnavailable) as e:
            llm.generate("s", [{"role": "user", "content": "hi"}], max_tokens=50)
        assert e.value.kind == "auth" and "thisIsNotARealKey" not in str(e.value)
    finally:
        core.set_setting("groq_api_key", KEY)


def test_live_unknown_model_is_reported(ready):
    core.set_setting("groq_model", "no-such-model-agrimind")
    try:
        with pytest.raises(llm.LLMUnavailable) as e:
            llm.generate("s", [{"role": "user", "content": "hi"}], max_tokens=50)
        assert e.value.kind == "model"
    finally:
        core.set_setting("groq_model", MODEL)
