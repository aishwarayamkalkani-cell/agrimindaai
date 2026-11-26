# AgriMind AI – automated test results

Run: 2026-11-26 IST · Python 3.13.18 · lite build (`backend/requirements.txt`, as deployed on Render) · provider Groq

```
tests/test_api.py::test_health_and_seed PASSED
tests/test_api.py::test_auth_rules PASSED
tests/test_api.py::test_upload_search_delete PASSED
tests/test_api.py::test_pdf_ingestion PASSED
tests/test_api.py::test_chat_without_llm_falls_back PASSED
tests/test_api.py::test_chat_rag_with_llm PASSED
tests/test_api.py::test_conversation_isolation PASSED
tests/test_api.py::test_lab_compare_and_generation_eval PASSED
tests/test_api.py::test_retrieval_eval PASSED
tests/test_api.py::test_disease_prediction PASSED
tests/test_api.py::test_soil_crop_fertiliser_irrigation PASSED
tests/test_api.py::test_market_csv_import PASSED
tests/test_api.py::test_admin PASSED
tests/test_api.py::test_sentence_transformer_path SKIPPED (could not...)
tests/test_groq.py::test_defaults_point_to_groq_free_tier PASSED
tests/test_groq.py::test_request_shape_usage_and_rate_limits PASSED
tests/test_groq.py::test_non_reasoning_model_gets_no_reasoning_params PASSED
tests/test_groq.py::test_tpm_429_waits_the_time_groq_asks_for PASSED
tests/test_groq.py::test_retry_after_header_wins PASSED
tests/test_groq.py::test_rate_limit_exhausted_reports_limit PASSED
tests/test_groq.py::test_daily_limit_fails_fast_without_waiting PASSED
tests/test_groq.py::test_request_too_large_413 PASSED
tests/test_groq.py::test_server_errors_retry PASSED
tests/test_groq.py::test_invalid_key_no_retry_and_key_never_leaks PASSED
tests/test_groq.py::test_unknown_and_decommissioned_model PASSED
tests/test_groq.py::test_empty_answer_when_output_limit_hit PASSED
tests/test_groq.py::test_timeout_network_and_missing_key PASSED
tests/test_groq.py::test_list_models_only_active PASSED
tests/test_groq.py::test_connection_test_ok PASSED
tests/test_groq.py::test_connection_test_invalid_key PASSED
tests/test_groq.py::test_connection_test_model_not_available PASSED
tests/test_groq.py::test_connection_test_rate_limited PASSED
tests/test_groq.py::test_settings_never_expose_key PASSED
tests/test_groq.py::test_old_xai_and_gemini_installs_migrate_to_groq PASSED
tests/test_groq.py::test_chat_rag_with_groq_and_history PASSED
tests/test_groq.py::test_history_budget_keeps_recent_turns PASSED
tests/test_groq.py::test_groq_failure_falls_back_to_retrieval PASSED
tests/test_groq.py::test_soil_summary_and_advisor_use_groq PASSED
tests/test_groq.py::test_citation_metrics PASSED
tests/test_groq.py::test_lab_comparison_all_metrics PASSED
tests/test_groq.py::test_generation_eval_summary PASSED
tests/test_groq_live.py::test_live_model_is_available SKIPPED (GROQ_...)
tests/test_groq_live.py::test_live_connection_test SKIPPED (GROQ_API...)
tests/test_groq_live.py::test_live_agricultural_rag_answer SKIPPED (...)
tests/test_groq_live.py::test_live_invalid_key_is_reported SKIPPED (...)
tests/test_groq_live.py::test_live_unknown_model_is_reported SKIPPED
tests/test_lite.py::test_lite_mode_never_loads_sentence_transformer PASSED
tests/test_lite.py::test_render_env_selects_keyword_search PASSED
tests/test_lite.py::test_onnx_disease_model_predicts_samples PASSED
tests/test_lite.py::test_district_stats_compact_and_correct PASSED

44 passed, 6 skipped
```

* Full build (`requirements-full.txt`): **45 passed, 5 skipped** (the extra pass is the Sentence-Transformer test).
* Skipped: `tests/test_groq_live.py` (5 tests) needs `GROQ_API_KEY` and internet access to api.groq.com; the
  Sentence-Transformer test is skipped in the lite build, which does not install it.
* **Live Groq requests have not been made in this run**: the build machine cannot reach api.groq.com. Run
  `python scripts/groq_check.py` (or `test-groq-windows.bat`) with your free key to verify a real response.

## End-to-end run (server started exactly as on Render, Groq stand-in server)

* 46/46 feature checks passed (auth, disease, crop, soil, fertiliser, irrigation, district statistics, keyword search,
  RAG chat through the Groq client, uploads, evaluation, lab, admin) + 160 concurrent mixed requests.
* Admin connection test: key valid, model `openai/gpt-oss-20b` available, rate-limit headers reported.
* The API key appeared in no API response and no server log line.
* Memory: about 200 MB after startup, **334 MB peak** with 8–16 parallel requests (Render free limit 512 MB).
