"""Automated tests for the Groq integration (offline).

A local HTTP server imitates Groq's OpenAI-compatible API (same paths, JSON shapes, status codes, error bodies,
x-ratelimit headers and "Please try again in 7.5s" rate-limit messages), and the app talks to it through the real
`openai` client. No real Groq requests are made here: the genuine checks are tests/test_groq_live.py and
scripts/groq_check.py, which run only when GROQ_API_KEY is set.
"""
import json
import logging
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from fastapi.testclient import TestClient

from app import core, evaluation, llm, main, rag

KEY = "gsk_TESTKEY0123456789abcdefSECRET"
MODEL = "openai/gpt-oss-20b"
ACTIVE = [MODEL, "openai/gpt-oss-120b", "llama-3.1-8b-instant", "llama-3.3-70b-versatile"]
RL_HEADERS = {"x-ratelimit-limit-requests": "1000", "x-ratelimit-remaining-requests": "999",
              "x-ratelimit-reset-requests": "1m26.4s", "x-ratelimit-limit-tokens": "8000",
              "x-ratelimit-remaining-tokens": "7740", "x-ratelimit-reset-tokens": "1.95s"}


def tpm_429(wait="7.5s"):
    return (429, {"error": {"message": f"Rate limit reached for model `{MODEL}` in organization `org_test` service tier "
                                       f"`on_demand` on tokens per minute (TPM): Limit 8000, Used 7900, Requested 900. "
                                       f"Please try again in {wait}. Need more tokens? Upgrade to Dev Tier today at "
                                       "https://console.groq.com/settings/billing",
                            "type": "tokens", "code": "rate_limit_exceeded"}}, {}, 0)


class FakeGroq(BaseHTTPRequestHandler):
    script: list = []          # queued (status, body, headers, delay) overrides
    requests: list = []

    def log_message(self, *a):
        pass

    def _send(self, status, body, headers=None, delay=0):
        if delay:
            time.sleep(delay)
        data = json.dumps(body).encode()
        try:
            self.send_response(status)
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _authorised(self):
        if self.headers.get("Authorization") != f"Bearer {KEY}":
            self._send(401, {"error": {"message": "Invalid API Key", "type": "invalid_request_error", "code": "invalid_api_key"}})
            return False
        return True

    def do_GET(self):
        if not self._authorised():
            return
        if self.path.endswith("/openai/v1/models"):
            data = [{"id": m, "object": "model", "owned_by": "Groq", "active": True, "context_window": 131072} for m in ACTIVE]
            data.append({"id": "retired-model", "object": "model", "active": False})
            return self._send(200, {"object": "list", "data": data})
        self._send(404, {"error": {"message": "Unknown request URL", "type": "invalid_request_error", "code": "unknown_url"}})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeGroq.requests.append({"path": self.path, "auth": self.headers.get("Authorization"), "body": body})
        if FakeGroq.script:
            status, payload, headers, delay = FakeGroq.script.pop(0)
            return self._send(status, payload, headers, delay)
        if not self._authorised():
            return
        if body["model"] == "old-decommissioned-model":
            return self._send(400, {"error": {"message": "The model `old-decommissioned-model` has been decommissioned and is no longer supported.",
                                              "type": "invalid_request_error", "code": "model_decommissioned"}})
        if body["model"] not in ACTIVE:
            return self._send(404, {"error": {"message": f"The model `{body['model']}` does not exist or you do not have access to it.",
                                              "type": "invalid_request_error", "code": "model_not_found"}})
        system, user = body["messages"][0]["content"], body["messages"][-1]["content"]
        if "fact-checking judge" in system:
            n = len(re.findall(r"^\d+\. ", user, re.M))
            text = json.dumps({"verdicts": [{"claim": i + 1, "verdict": "supported" if i == 0 else "unsupported"} for i in range(n)]})
        elif "SOURCES:" in user:
            srcs = re.findall(r"\[(\d+)\] \(from: [^\n]*\)\n(?:\[[^\]]*\]\n)?([^\n]+)", user)
            text = " ".join(f"{s.strip()} [{n}]" for n, s in srcs[:2])
        else:
            text = "Groq says: test the soil first so fertiliser matches what the crop actually needs."
        self._send(200, {"id": "chatcmpl-test", "object": "chat.completion", "created": 1, "model": body["model"],
                         "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "logprobs": None,
                                      "finish_reason": "stop"}],
                         "usage": {"queue_time": 0.02, "prompt_tokens": 120, "prompt_time": 0.01, "completion_tokens": 140,
                                   "completion_time": 0.1, "total_tokens": 260,
                                   "completion_tokens_details": {"reasoning_tokens": 100}},
                         "system_fingerprint": "fp_test", "x_groq": {"id": "req_test"}}, RL_HEADERS)


@pytest.fixture(scope="module")
def server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), FakeGroq)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}/openai/v1"
    srv.shutdown()


@pytest.fixture(scope="module")
def client(server):
    with TestClient(main.app) as c:
        core.set_setting("llm_provider", "groq")
        core.set_setting("groq_base_url", server)  # set directly: the admin API only accepts https URLs
        core.set_setting("groq_api_key", KEY)
        core.set_setting("groq_model", MODEL)
        core.set_setting("llm_timeout", "5")
        yield c
        for k in ("llm_provider", "groq_base_url", "groq_api_key", "groq_model", "llm_timeout"):
            core.set_setting(k, None)


@pytest.fixture(scope="module")
def admin(client):
    r = client.post("/api/auth/register", json={"name": "Admin", "email": "admin@groq.in", "password": "Secret123!"})
    core.execute("UPDATE users SET role='admin' WHERE email='admin@groq.in'")
    return {"Authorization": f"Bearer {r.json()['token']}"}


@pytest.fixture(autouse=True)
def reset(monkeypatch):
    FakeGroq.script, FakeGroq.requests = [], []
    sleeps = []
    monkeypatch.setattr(llm, "_sleep", sleeps.append)
    yield sleeps


# ---------------------------------------------------------------- request format
def test_defaults_point_to_groq_free_tier():
    assert core.DEFAULTS["groq_base_url"] == "https://api.groq.com/openai/v1"
    assert core.DEFAULTS["groq_model"] == "openai/gpt-oss-20b"
    assert core.DEFAULTS["llm_provider"] in ("groq",) and "xai_api_key" not in core.DEFAULTS
    assert core.SECRET_KEYS == {"groq_api_key", "data_gov_api_key"}


def test_request_shape_usage_and_rate_limits(client):
    r = llm.generate("SYS", [{"role": "user", "content": "q1"}, {"role": "assistant", "content": "a1"}, {"role": "user", "content": "q2"}])
    req = FakeGroq.requests[-1]
    assert req["path"] == "/openai/v1/chat/completions" and req["auth"] == f"Bearer {KEY}"
    b = req["body"]
    assert b["model"] == MODEL and [m["role"] for m in b["messages"]] == ["system", "user", "assistant", "user"]
    assert b["reasoning_effort"] == "low" and b["include_reasoning"] is False and b["max_completion_tokens"] == 1500
    assert "max_tokens" not in b
    assert r["provider"] == "groq" and r["text"].startswith("Groq says")
    assert r["usage"] == {"prompt_tokens": 120, "completion_tokens": 140, "total_tokens": 260, "reasoning_tokens": 100}
    assert r["rate_limits"]["remaining-tokens"] == "7740" and r["rate_limits"]["limit-requests"] == "1000"
    assert r["retries"] == 0 and r["finish_reason"] == "stop"


def test_non_reasoning_model_gets_no_reasoning_params(client):
    core.set_setting("groq_model", "llama-3.1-8b-instant")
    try:
        llm.generate("s", [{"role": "user", "content": "x"}])
        b = FakeGroq.requests[-1]["body"]
        assert "reasoning_effort" not in b and "include_reasoning" not in b
    finally:
        core.set_setting("groq_model", MODEL)


# ---------------------------------------------------------------- rate limits (429)
def test_tpm_429_waits_the_time_groq_asks_for(client, reset):
    FakeGroq.script = [tpm_429("7.5s"), tpm_429("1.2s")]
    r = llm.generate("s", [{"role": "user", "content": "hello"}])
    assert r["retries"] == 2 and reset == [7.5, 1.2] and len(FakeGroq.requests) == 3


def test_retry_after_header_wins(client, reset):
    FakeGroq.script = [(429, {"error": {"message": "Rate limit reached", "type": "tokens", "code": "rate_limit_exceeded"}},
                        {"retry-after": "3"}, 0)]
    assert llm.generate("s", [{"role": "user", "content": "x"}])["retries"] == 1 and reset == [3.0]


def test_rate_limit_exhausted_reports_limit(client, reset):
    FakeGroq.script = [tpm_429("2s")] * 4
    with pytest.raises(llm.LLMUnavailable) as e:
        llm.generate("s", [{"role": "user", "content": "x"}])
    assert e.value.kind == "rate_limit" and "429" in str(e.value) and "tokens per minute" in str(e.value)
    assert len(reset) == llm.MAX_RETRIES


def test_daily_limit_fails_fast_without_waiting(client, reset):
    msg = (f"Rate limit reached for model `{MODEL}` in organization `org_test` service tier `on_demand` on requests per day "
           "(RPD): Limit 1000, Used 1000, Requested 1. Please try again in 1m26.4s.")
    FakeGroq.script = [(429, {"error": {"message": msg, "type": "requests", "code": "rate_limit_exceeded"}}, {}, 0)]
    with pytest.raises(llm.LLMUnavailable) as e:
        llm.generate("s", [{"role": "user", "content": "x"}])
    assert e.value.kind == "rate_limit" and "requests per day" in str(e.value) and "86 s" in str(e.value)
    assert reset == [] and len(FakeGroq.requests) == 1 and e.value.retry_after == pytest.approx(86.4)


def test_request_too_large_413(client, reset):
    FakeGroq.script = [(413, {"error": {"message": "Request too large for model on tokens per minute (TPM): Limit 8000, Requested 9500",
                                        "type": "tokens", "code": "rate_limit_exceeded"}}, {}, 0)]
    with pytest.raises(llm.LLMUnavailable) as e:
        llm.generate("s", [{"role": "user", "content": "x"}])
    assert e.value.kind == "too_large" and reset == []


def test_server_errors_retry(client):
    FakeGroq.script = [(503, {"error": {"message": "Service Unavailable"}}, {}, 0), (498, {"error": {"message": "capacity"}}, {}, 0)]
    assert llm.generate("s", [{"role": "user", "content": "x"}])["retries"] == 2


# ---------------------------------------------------------------- invalid key / unavailable model
def test_invalid_key_no_retry_and_key_never_leaks(client, caplog):
    bad = "gsk_WRONGkey99887766554433secret"
    core.set_setting("groq_api_key", bad)
    caplog.set_level(logging.DEBUG)
    try:
        with pytest.raises(llm.LLMUnavailable) as e:
            llm.generate("s", [{"role": "user", "content": "x"}])
        assert e.value.kind == "auth" and "401" in str(e.value) and len(FakeGroq.requests) == 1
        assert bad not in str(e.value) and "console.groq.com/keys" in str(e.value)
        m = llm.list_models()
        assert m["kind"] == "auth" and bad not in json.dumps(m)
    finally:
        core.set_setting("groq_api_key", KEY)
    assert bad not in caplog.text and KEY not in caplog.text


def test_unknown_and_decommissioned_model(client):
    for name in ("no-such-model", "old-decommissioned-model"):
        core.set_setting("groq_model", name)
        try:
            with pytest.raises(llm.LLMUnavailable) as e:
                llm.generate("s", [{"role": "user", "content": "x"}])
            assert e.value.kind == "model" and name in str(e.value)
        finally:
            core.set_setting("groq_model", MODEL)


def test_empty_answer_when_output_limit_hit(client):
    FakeGroq.script = [(200, {"id": "x", "object": "chat.completion", "created": 1, "model": MODEL,
                              "choices": [{"index": 0, "message": {"role": "assistant", "content": ""}, "finish_reason": "length"}],
                              "usage": {"prompt_tokens": 10, "completion_tokens": 600, "total_tokens": 610}}, {}, 0)]
    with pytest.raises(llm.LLMUnavailable) as e:
        llm.generate("s", [{"role": "user", "content": "x"}])
    assert e.value.kind == "length"


def test_timeout_network_and_missing_key(client, server):
    core.set_setting("llm_timeout", "0.4")
    FakeGroq.script = [(200, {}, {}, 1.0)] * 4
    try:
        with pytest.raises(llm.LLMUnavailable) as e:
            llm.generate("s", [{"role": "user", "content": "x"}])
        assert e.value.kind == "timeout"
    finally:
        core.set_setting("llm_timeout", "5")
    core.set_setting("groq_base_url", "http://127.0.0.1:9/openai/v1")
    try:
        with pytest.raises(llm.LLMUnavailable) as e:
            llm.generate("s", [{"role": "user", "content": "x"}])
        assert e.value.kind == "network"
    finally:
        core.set_setting("groq_base_url", server)
    core.set_setting("groq_api_key", None)
    old = core.DEFAULTS["groq_api_key"]; core.DEFAULTS["groq_api_key"] = ""
    try:
        with pytest.raises(llm.LLMUnavailable) as e:
            llm.generate("s", [{"role": "user", "content": "x"}])
        assert e.value.kind == "config" and "GROQ_API_KEY" in str(e.value)
    finally:
        core.DEFAULTS["groq_api_key"] = old
        core.set_setting("groq_api_key", KEY)


def test_list_models_only_active(client):
    m = llm.list_models()["models"]
    assert MODEL in m and "retired-model" not in m


# ---------------------------------------------------------------- admin connection test
def test_connection_test_ok(client, admin):
    t = client.post("/api/admin/settings/test", headers=admin).json()
    assert t["ok"] and t["key_valid"] and t["model_available"] and t["provider"] == "groq" and t["label"] == "Groq"
    assert t["model"] == MODEL and t["usage"]["total_tokens"] == 260 and t["rate_limits"]["limit-tokens"] == "8000"
    assert MODEL in t["available_models"] and KEY not in json.dumps(t)
    assert FakeGroq.requests[-1]["body"]["max_completion_tokens"] == 600   # a real request was made


def test_connection_test_invalid_key(client, admin):
    core.set_setting("groq_api_key", "gsk_invalidINVALIDinvalid0000")
    try:
        t = client.post("/api/admin/settings/test", headers=admin).json()
        assert not t["ok"] and t["kind"] == "auth" and t["key_valid"] is False and "gsk_invalidINVALID" not in json.dumps(t)
    finally:
        core.set_setting("groq_api_key", KEY)


def test_connection_test_model_not_available(client, admin):
    core.set_setting("groq_model", "grok-4-1-fast-reasoning")
    try:
        t = client.post("/api/admin/settings/test", headers=admin).json()
        assert not t["ok"] and t["kind"] == "model" and t["key_valid"] is True and t["model_available"] is False
        assert MODEL in t["error"] and not FakeGroq.requests  # no completion attempted with a missing model
    finally:
        core.set_setting("groq_model", MODEL)


def test_connection_test_rate_limited(client, admin, reset):
    FakeGroq.script = [tpm_429("2s")] * 4
    t = client.post("/api/admin/settings/test", headers=admin).json()
    assert not t["ok"] and t["kind"] == "rate_limit" and t["key_valid"] is True and t["retry_after"] == 2.0


# ---------------------------------------------------------------- settings, secrets, migration
def test_settings_never_expose_key(client, admin):
    for path in ("/api/admin/settings", "/api/health", "/api/admin/stats", "/api/dashboard"):
        assert KEY not in client.get(path, headers=admin).text
    s = client.get("/api/admin/settings", headers=admin).json()
    assert s["settings"]["groq_api_key_set"] is True and "groq_api_key" not in s["settings"]
    assert s["provider"]["provider"] == "groq" and s["provider"]["model"] == MODEL and s["provider"]["reasoning_effort"] == "low"
    r = client.put("/api/admin/settings", headers=admin, json={"groq_api_key": "", "groq_model": MODEL})
    assert r.json()["settings"]["groq_api_key_set"] and KEY not in r.text
    assert client.put("/api/admin/settings", headers=admin, json={"llm_provider": "xai"}).status_code == 400
    assert client.put("/api/admin/settings", headers=admin, json={"groq_base_url": "http://evil.example/v1"}).status_code == 400
    assert client.put("/api/admin/settings", headers=admin, json={"groq_reasoning_effort": "max"}).status_code == 400
    ok = client.put("/api/admin/settings", headers=admin, json={"groq_reasoning_effort": "medium", "llm_max_tokens": "2000"})
    assert ok.status_code == 200 and ok.json()["settings"]["llm_max_tokens"] == "2000"
    client.put("/api/admin/settings", headers=admin, json={"groq_reasoning_effort": None, "llm_max_tokens": None})
    assert KEY not in client.get("/api/admin/queries", headers=admin).text


def test_old_xai_and_gemini_installs_migrate_to_groq(client):
    for k, v in (("llm_provider", "xai"), ("xai_api_key", "xai-oldkey"), ("xai_model", "grok-4"), ("gemini_api_key", "old")):
        core.execute("INSERT OR REPLACE INTO settings(key,value) VALUES(?,?)", (k, v))
    core.init_db()
    assert core.row("SELECT value FROM settings WHERE key='llm_provider'")["value"] == "groq"
    for k in ("xai_api_key", "xai_model", "gemini_api_key"):
        assert core.row("SELECT * FROM settings WHERE key=?", (k,)) is None
    core.set_setting("llm_provider", "groq")


# ---------------------------------------------------------------- RAG chat, history, fallback
def test_chat_rag_with_groq_and_history(client, admin):
    r1 = client.post("/api/chat", headers=admin, json={"message": "How do I manage late blight in tomato?"}).json()
    m = r1["message"]
    assert m["meta"]["provider"] == "groq" and not m["meta"]["fallback"]
    assert re.search(r"\[\d\]", m["content"]) and m["citations"]
    assert m["meta"]["grounding"]["groundedness"] == 1.0 and m["meta"]["usage"]["reasoning_tokens"] == 100
    sent = FakeGroq.requests[-1]["body"]["messages"]
    assert "SOURCES:" in sent[-1]["content"] and "[1] (from:" in sent[-1]["content"]
    assert "agricultural extension advisor" in sent[0]["content"]          # agricultural context kept
    # second turn in the same conversation: the earlier question and answer are sent to Groq
    client.post("/api/chat", headers=admin, json={"message": "And which fungicide?", "conversation_id": r1["conversation_id"]})
    sent2 = FakeGroq.requests[-1]["body"]["messages"]
    assert [x["role"] for x in sent2] == ["system", "user", "assistant", "user"]
    assert "late blight in tomato" in sent2[1]["content"] and sent2[2]["content"] == m["content"]


def test_history_budget_keeps_recent_turns():
    hist = []
    for i in range(10):
        hist += [{"role": "user", "content": f"question {i}"}, {"role": "assistant", "content": f"answer {i} " + "x" * 3000}]
    t = rag.trim_history(hist)
    assert t[-1]["content"].startswith("answer 9") and len(t[-1]["content"]) <= rag.HISTORY_MSG_CHARS + 2
    assert sum(len(m["content"]) for m in t) <= rag.HISTORY_CHARS + rag.HISTORY_MSG_CHARS
    assert 2 <= len(t) <= rag.HISTORY_TURNS
    short = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]
    assert rag.trim_history(short) == short and rag.trim_history(None) == []


def test_groq_failure_falls_back_to_retrieval(client, admin):
    FakeGroq.script = [tpm_429("1s")] * 4
    r = client.post("/api/chat", headers=admin, json={"message": "What is SRI in rice?"})
    m = r.json()["message"]
    assert r.status_code == 200 and m["meta"]["fallback"] and "429" in m["content"] and m["citations"]


def test_soil_summary_and_advisor_use_groq(client, admin):
    s = client.post("/api/soil/analyse", headers=admin, json={"N": 250, "P": 20, "K": 200, "ph": 6.5, "oc": 0.6, "ec": 0.5}).json()
    assert s["summary_source"].startswith("groq:")
    a = client.post("/api/farming/advisor", headers=admin, json={"question": "When should I sow ragi in Mandya?"}).json()
    assert a["provider"] == "groq" and a["answer"]


# ---------------------------------------------------------------- metrics, lab, evaluation
def test_citation_metrics():
    hits = rag.store.search("PMFBY premium kharif", 3)
    sent = next(c for c in rag.split_claims(hits[0]["text"]) if not c.startswith("[") and c.endswith("."))
    good = f"{sent[:-1]} [1]."
    m = evaluation.citation_metrics(good + " Something unrelated about cricket scores in Mumbai today. [2] Also invented. [9]", hits)
    assert m["n_citations"] == 3 and m["citation_validity"] == round(2 / 3, 4)
    assert m["citation_correctness"] == round(1 / 3, 4)
    assert evaluation.citation_metrics("No citations at all here.", hits)["citation_validity"] is None
    after = evaluation.citation_metrics(sent + " [1] Cricket scores in Mumbai were high today. [2]", hits)
    assert after["citation_correctness"] == 0.5


def test_lab_comparison_all_metrics(client, admin):
    r = client.post("/api/lab/compare", headers=admin, json={"question": "How much water can drip irrigation save?",
                                                             "reference": "Drip saves 30–60% water.", "judge": True}).json()
    res = r["results"]
    for m in ("baseline", "engineered", "rag"):
        x = res[m]
        for k in ("answer_relevance", "groundedness", "unsupported_rate", "latency_ms", "semantic_similarity", "faithfulness"):
            assert x[k] is not None, (m, k)
        assert x["usage"]["total_tokens"] == 260 and x["judge_usage"]["total_tokens"] == 260
    assert res["rag"]["citation_validity"] == 1.0 and res["baseline"]["citation_validity"] is None
    assert res["rag"]["groundedness"] > res["baseline"]["groundedness"]


def test_generation_eval_summary(client):
    s, per = evaluation.generation_eval(n=2, judge=False)
    assert s["llm"]["provider"] == "groq" and s["rag"]["total_tokens"] == 260 and s["rag"]["reasoning_tokens"] == 100
    assert s["rag"]["citation_rate"] == 1.0 and s["baseline"]["citation_rate"] == 0.0 and s["judge"] is False
    assert len(per) == 2 and per[0]["rag"]["total_tokens"] == 260
