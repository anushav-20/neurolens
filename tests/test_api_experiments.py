import pytest
from fastapi.testclient import TestClient

from neurolens.api import app as api
from neurolens.experiments.report import build_report, table
from neurolens.experiments.runner import ExperimentConfig, run_experiment
from neurolens.experiments.tracker import Tracker


@pytest.fixture(scope="module")
def client():
    return TestClient(api.app)


def test_health_and_index(client):
    assert client.get("/api/health").json()["status"] == "ok"
    assert "NeuroLens" in client.get("/").text


def test_image_endpoints(client):
    body = {"index": 3, "noise": 0.0}
    p = client.post("/api/image/predict", json=body).json()
    assert len(p["probabilities"]) == 10 and abs(sum(p["probabilities"]) - 1) < 1e-4
    e = client.post("/api/image/explain", json={**body, "methods": ["saliency", "gradcam"]}).json()
    assert set(e["maps"]) == {"saliency", "gradcam"} and len(e["maps"]["gradcam"]) == 8
    u = client.post("/api/image/uncertainty", json=body).json()
    assert 0 <= u["confidence"] <= 1


def test_validation_errors(client):
    assert client.post("/api/image/predict", json={"index": 10**6}).status_code == 404
    assert client.post("/api/image/predict", json={"index": -1}).status_code == 422
    assert client.post("/api/image/explain", json={"index": 0, "methods": ["nope"]}).status_code == 422
    assert client.post("/api/experiments/run", json={"modality": "audio"}).status_code == 422
    assert client.post("/api/text/explain", json={"text": ""}).status_code == 422


def test_text_explain_flags_sentiment_word(client):
    r = client.post("/api/text/explain", json={"text": "the movie was really good"}).json()
    assert r["prediction"] == "positive"
    assert r["tokens"][int(max(range(len(r["tokens"])), key=lambda i: abs(r["integrated_gradients"][i])))] == "good"


def test_patching_endpoint(client):
    r = client.get("/api/text/patching").json()
    assert len(r["patch_recovery"]) == 2 and len(r["patch_recovery"][0]) == 4


def test_tracker_and_runner(tmp_path):
    tr = Tracker("t", root=tmp_path)
    rows = run_experiment(ExperimentConfig("tabular", ["small"], [0], 3), tr)
    assert rows[0]["architecture"] == "small" and len(tr.load()) == 1


def test_report_rendering():
    md = build_report("T", [("A", "body")])
    assert md.startswith("# T") and "## A" in md
    assert "| a |" in table([{"a": 1.0}], ["a"])
