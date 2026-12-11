"""AppTest tests for the dashboard's input mode and run-button integration.

The integration test sets BAYENGINE_FAKE_LLM=1 so the pipeline runs with the
offline fake clients (bayengine/fakes.py) — no network, no keys.
"""

import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

DASHBOARD = str(Path(__file__).parent.parent / "dashboard.py")


@pytest.fixture
def at(monkeypatch):
    monkeypatch.chdir(Path(DASHBOARD).parent)  # dashboard reads eval_full.json from cwd
    app = AppTest.from_file(DASHBOARD, default_timeout=120)
    app.run()
    assert not app.exception, f"dashboard raised: {app.exception}"
    return app


class TestInputModeElements:
    def test_two_prompt_text_areas_present(self, at):
        labels = [t.label for t in at.text_area]
        assert any("Prompt A" in label for label in labels)
        assert any("Prompt B" in label for label in labels)

    def test_file_uploader_present(self, at):
        uploaders = at.get("file_uploader")
        assert uploaders, "queries file uploader not found"

    def test_run_button_present(self, at):
        assert any("Run Evaluation" in b.label for b in at.button)


class TestRunIntegration:
    def test_click_run_triggers_pipeline_and_renders_report(self, at, monkeypatch):
        monkeypatch.setenv("BAYENGINE_FAKE_LLM", "1")

        run_button = next(b for b in at.button if "Run Evaluation" in b.label)
        run_button.click()
        at.run()
        assert not at.exception, f"run raised: {at.exception}"

        # Pipeline actually ran and produced a fresh report in session state.
        fresh = at.session_state["fresh_report"]
        assert fresh.judge_model == "gpt-5.2"        # fake judge, not a real API
        assert fresh.leader == "A"                   # fake target favors prompt A
        # A wins every trial, so the expected-loss rule stops early at n=3
        # instead of judging all 5 sample queries — pipeline behavior intact.
        assert fresh.stopped_early and fresh.stop_at_n == 3
        assert fresh.n_queries_judged == 3

        # The report view rendered from the fresh run's data:
        infos = [i.value for i in at.info]
        assert any("leads with" in v for v in infos), "verdict banner missing"
        # Two report views now exist (saved-run tab + fresh run) — the fresh
        # one carries the fake run's config names.
        captions = " ".join(c.value for c in at.caption)
        assert "prompt A" in captions
        # Chart, metrics, and table rendered for the fresh run too.
        assert len(at.get("plotly_chart")) >= 2      # saved view + fresh view
        assert len([m for m in at.metric if "P(A beats B)" in m.label]) >= 2
        assert len(at.table) >= 2

    def test_no_credentials_and_no_fake_flag_shows_error(self, at, monkeypatch):
        monkeypatch.delenv("BAYENGINE_FAKE_LLM", raising=False)
        # Simulate a keyless environment: block .env loading and clear vars.
        for var in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY",
                    "OPENROUTER_API_KEY", "GEMINI_API_KEY"):
            monkeypatch.delenv(var, raising=False)
        import run_eval
        # dashboard.py does `from run_eval import load_dotenv` at exec time,
        # and AppTest re-execs the script on .run() — patching the source
        # module is enough.
        monkeypatch.setattr(run_eval, "load_dotenv", lambda *a, **k: None)

        run_button = next(b for b in at.button if "Run Evaluation" in b.label)
        run_button.click()
        at.run()
        errors = " ".join(e.value for e in at.error)
        assert "No API credentials" in errors
