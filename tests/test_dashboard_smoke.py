"""Dashboard smoke tests verifying all pages on SYNTHETIC fixture and empty DB."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.make_synthetic_fixture import generate_synthetic_fixture  # noqa: E402
from storage.repository import BenchmarkRepository, VALID_EXPORT_TABLES  # noqa: E402


def _run_app_on_page(page_label: str, db_path: Path, source_mode: str) -> AppTest:
    os.environ["ZEROTRACE_DB_PATH"] = str(db_path)
    os.environ["ZEROTRACE_UI_SOURCE"] = source_mode
    try:
        at = AppTest.from_file(str(ROOT_DIR / "app.py"), default_timeout=15)
        at.run()
        assert not at.exception, f"Initial load exception: {at.exception}"
        at.sidebar.radio[0].set_value(page_label).run()
        assert not at.exception, f"Page '{page_label}' exception: {at.exception}"
        return at
    finally:
        os.environ.pop("ZEROTRACE_DB_PATH", None)
        os.environ.pop("ZEROTRACE_UI_SOURCE", None)


def test_dashboard_pages_on_synthetic_fixture(tmp_path: Path):
    synth_db = tmp_path / "SYNTHETIC_test.db"
    generate_synthetic_fixture(db_path=synth_db, raw_dir=tmp_path / "raw")

    for page_name in [
        "Overview",
        "Run Experiment",
        "Before vs After",
        "Output Inspector",
        "History & Export",
    ]:
        at = _run_app_on_page(page_name, synth_db, "SYNTHETIC")
        error_texts = [e.value for e in at.error]
        assert any("SYNTHETIC" in msg for msg in error_texts), (
            f"Page '{page_name}' did not display visible SYNTHETIC warning banner!"
        )

    # Verify CSV export works across all tables when synthetic requested
    repo = BenchmarkRepository(synth_db)
    for tbl in VALID_EXPORT_TABLES:
        csv_txt = repo.export_table_csv(tbl, include_synthetic=True)
        assert len(csv_txt.splitlines()) >= 2


def test_dashboard_empty_state_shows_exact_command(tmp_path: Path):
    empty_db = tmp_path / "empty_real.db"
    at = _run_app_on_page("Overview", empty_db, "Real Results")
    all_md = "\n".join(m.value for m in at.markdown)
    assert "python run_benchmark.py --config all --n 30 --reps 3" in all_md
    assert "#080F20" in all_md and "Space Grotesk" in all_md and "backdrop-filter" in all_md
    assert not at.error


def test_dashboard_pages_on_real_db_when_present():
    real_db = ROOT_DIR / "results" / "zerotrace.db"
    if not real_db.exists():
        return
    repo = BenchmarkRepository(real_db)
    if not repo.list_runs(include_synthetic=False):
        return
    for page_name in [
        "Overview",
        "Run Experiment",
        "Before vs After",
        "Output Inspector",
        "History & Export",
    ]:
        at = _run_app_on_page(page_name, real_db, "Real Results")
        error_texts = [e.value for e in at.error]
        assert not any("SYNTHETIC" in msg for msg in error_texts), (
            f"Real DB unexpectedly showed SYNTHETIC warning on '{page_name}'"
        )
