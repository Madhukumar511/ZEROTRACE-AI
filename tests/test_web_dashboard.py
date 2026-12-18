"""Automated tests for the ZEROTRACE FastAPI web dashboard and API routes."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.make_synthetic_fixture import generate_synthetic_fixture  # noqa: E402
from server import app  # noqa: E402
from storage.repository import VALID_EXPORT_TABLES  # noqa: E402


def test_web_dashboard_serves_index_and_static():
    client = TestClient(app)
    res = client.get("/")
    assert res.status_code == 200
    assert "ZEROTRACE" in res.text

    css = client.get("/static/styles.css")
    assert css.status_code == 200
    assert "--bg-primary" in css.text

    js = client.get("/static/app.js")
    assert js.status_code == 200
    assert "renderOverview" in js.text


def test_web_dashboard_api_on_synthetic_fixture(tmp_path: Path):
    synth_db = tmp_path / "SYNTHETIC_test.db"
    generate_synthetic_fixture(db_path=synth_db, raw_dir=tmp_path / "raw")

    os.environ["ZEROTRACE_DB_PATH"] = str(synth_db)
    try:
        client = TestClient(app)

        ov = client.get("/api/overview?source=synthetic")
        assert ov.status_code == 200
        ov_data = ov.json()
        assert ov_data["is_synthetic"] is True
        assert ov_data["active_runs_count"] > 0
        assert ov_data["multi"]["sweet_spot_winner"] is not None

        comp = client.get("/api/comparison?source=synthetic")
        assert comp.status_code == 200
        comp_data = comp.json()
        assert comp_data["selected_candidate"] is not None
        assert len(comp_data["power_traces"]) > 0

        ins = client.get("/api/inspector?source=synthetic")
        assert ins.status_code == 200
        assert len(ins.json()["records"]) > 0

        hist = client.get("/api/history?source=synthetic")
        assert hist.status_code == 200
        assert len(hist.json()["runs"]) > 0

        for tbl in VALID_EXPORT_TABLES:
            exp = client.get(f"/api/export/{tbl}?source=synthetic")
            assert exp.status_code == 200
            assert len(exp.text.splitlines()) >= 2
    finally:
        os.environ.pop("ZEROTRACE_DB_PATH", None)


def test_web_dashboard_empty_db(tmp_path: Path):
    empty_db = tmp_path / "empty_real.db"
    os.environ["ZEROTRACE_DB_PATH"] = str(empty_db)
    try:
        client = TestClient(app)
        ov = client.get("/api/overview?source=real")
        assert ov.status_code == 200
        assert ov.json()["total_runs_count"] == 0
    finally:
        os.environ.pop("ZEROTRACE_DB_PATH", None)
