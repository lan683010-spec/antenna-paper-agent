"""Tests for the minimal local Web Console UI and HFSS window supervision toggle."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

import antenna_agent.http_api as http_api
from antenna_agent.cli import main as cli_main
from antenna_agent.solve.live_adapter import LiveSolveAdapter
from antenna_agent.solve.policy import SolvePolicy


def test_ui_index_and_hfss_window_mode_toggle(tmp_path: Path):
    app = http_api.create_app(tmp_path)
    client = TestClient(app)

    # 1. Root serves minimal HTML console with HFSS window mode UI
    home = client.get("/")
    assert home.status_code == 200
    assert "text/html" in home.headers["content-type"]
    assert "前台监督建模" in home.text
    assert "non_graphical=false" in home.text

    # 2. Default state is headless (background)
    state0 = client.get("/v1/ui/state").json()
    assert state0["ok"] is True
    assert state0["settings"]["hfss_non_graphical"] is True
    assert state0["settings"]["hfss_window_mode"] == "headless"
    assert "plugins" in state0["environment"]

    # 3. Toggle to foreground graphical supervision mode
    state1 = client.post("/v1/ui/settings", json={"hfss_non_graphical": False}).json()
    assert state1["settings"]["hfss_non_graphical"] is False
    assert state1["settings"]["hfss_window_mode"] == "graphical"

    health = client.get("/health").json()
    assert health["hfss_non_graphical"] is False
    assert health["hfss_window_mode"] == "graphical"

    # 4. Toggle back to background headless mode
    state2 = client.post("/v1/ui/settings", json={"hfss_non_graphical": True}).json()
    assert state2["settings"]["hfss_non_graphical"] is True
    assert state2["settings"]["hfss_window_mode"] == "headless"


def test_ui_llm_settings_secret_stays_in_session_until_clear(tmp_path: Path):
    app = http_api.create_app(tmp_path)
    client = TestClient(app)
    fake_secret = "sk-test-never-leak-1234567890"

    # Reject literal key in api_key_env
    bad = client.post("/v1/ui/settings", json={"llm_api_key_env": fake_secret})
    assert bad.status_code == 400

    # Reject /chat/completions suffix in base_url
    bad_url = client.post(
        "/v1/ui/settings",
        json={"llm_base_url": "https://open.bigmodel.cn/api/paas/v4/chat/completions"},
    )
    assert bad_url.status_code == 400

    # Valid update with a locally saved key
    resp = client.post(
        "/v1/ui/settings",
        json={
            "llm_provider": "openai_compatible",
            "llm_base_url": "https://open.bigmodel.cn/api/paas/v4",
            "llm_model": "glm-4-flash",
            "llm_api_key_env": "ZHIPU_API_KEY",
            "api_key": fake_secret,
        },
    )
    assert resp.status_code == 200
    assert fake_secret not in resp.text
    body = resp.json()
    assert body["settings"]["api_key_configured"] is True
    assert body["settings"]["api_key_source"] == "memory"

    store_path = Path(os.environ["ANTENNA_AGENT_KEY_STORE"])
    assert fake_secret not in store_path.read_text(encoding="utf-8")
    blank = client.post("/v1/ui/settings", json={"api_key": "   "})
    assert blank.status_code == 200
    assert app.state.ui_store.get_runtime_api_key() == fake_secret

    # Clear only the saved key. A later store must not load it back.
    cleared = client.post("/v1/ui/settings", json={"clear_memory_api_key": True})
    assert cleared.status_code == 200
    assert fake_secret not in cleared.text
    assert fake_secret not in store_path.read_text(encoding="utf-8")
    assert cleared.json()["settings"]["api_key_source"] in {"env", "none"}
    reloaded = tmp_path / "reloaded"
    reloaded.mkdir()
    assert http_api.create_app(reloaded).state.ui_store.get_runtime_api_key() in {None, ""}


def test_session_keys_are_absent_from_disk_and_fresh_sessions(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir()
    app = http_api.create_app(ws)
    client = TestClient(app)
    page = client.get("/")
    assert page.status_code == 200
    assert "当前会话" in page.text
    assert "绝不落盘" not in page.text

    zhipu = "sk-test-zhipu-persist-0001"
    deepseek = "sk-test-deepseek-persist-0002"
    first = client.post(
        "/v1/ui/settings",
        json={
            "llm_provider": "openai_compatible",
            "llm_base_url": "https://open.bigmodel.cn/api/paas/v4",
            "llm_model": "glm-4-flash",
            "llm_api_key_env": "ZHIPU_API_KEY",
            "api_key": zhipu,
        },
    )
    assert first.status_code == 200 and zhipu not in first.text
    second = client.post(
        "/v1/ui/settings",
        json={
            "llm_provider": "deepseek",
            "llm_base_url": "https://api.deepseek.com",
            "llm_model": "deepseek-chat",
            "llm_api_key_env": "DEEPSEEK_API_KEY",
            "api_key": deepseek,
        },
    )
    assert second.status_code == 200 and deepseek not in second.text

    store_path = Path(os.environ["ANTENNA_AGENT_KEY_STORE"])
    stored = store_path.read_text(encoding="utf-8")
    assert zhipu not in stored and deepseek not in stored
    for path in ws.rglob("*"):
        if path.is_file():
            assert zhipu.encode() not in path.read_bytes()
            assert deepseek.encode() not in path.read_bytes()

    restarted = http_api.create_app(ws)
    assert restarted.state.ui_store.get_runtime_api_key() is None
    assert restarted.state.ui_store.public_dict()["llm_model"] == "deepseek-chat"
    switched = TestClient(restarted).post(
        "/v1/ui/settings",
        json={"llm_api_key_env": "ZHIPU_API_KEY"},
    )
    assert switched.status_code == 200
    assert zhipu not in switched.text and deepseek not in switched.text
    profile = switched.json()["settings"]
    assert profile["llm_provider"] == "openai_compatible"
    assert profile["llm_base_url"] == "https://open.bigmodel.cn/api/paas/v4"
    assert profile["llm_model"] == "glm-4-flash"
    assert restarted.state.ui_store.get_runtime_api_key() is None

    cleared = TestClient(restarted).post("/v1/ui/settings", json={"clear_memory_api_key": True})
    assert cleared.status_code == 200
    remaining = store_path.read_text(encoding="utf-8")
    assert zhipu not in remaining
    assert deepseek not in remaining
    assert restarted.state.ui_store.get_runtime_api_key() is None


def test_shared_key_file_merges_stale_instances_and_does_not_restore_deleted_keys(tmp_path: Path):
    path = Path(os.environ["ANTENNA_AGENT_KEY_STORE"])
    first = http_api.create_app(tmp_path, secret_store_path=path).state.ui_store
    second = http_api.create_app(tmp_path, secret_store_path=path).state.ui_store
    zhipu, deepseek = "sk-review-zhipu-1234", "sk-review-deepseek-5678"

    first.update(api_key=zhipu)
    second.update(llm_api_key_env="DEEPSEEK_API_KEY", api_key=deepseek)
    assert first.get_runtime_api_key() == zhipu
    assert second.get_runtime_api_key() == deepseek
    first.update(clear_memory_api_key=True)
    before = path.read_bytes()
    second.update(hfss_non_graphical=False, api_key="  ")
    assert path.read_bytes() == before
    second.update(llm_model="deepseek-reasoner")
    assert zhipu.encode() not in path.read_bytes()
    restarted = http_api.create_app(tmp_path).state.ui_store
    assert restarted.get_runtime_api_key() is None
    assert restarted.hfss_non_graphical is True
    assert restarted.public_dict()["llm_model"] == "deepseek-reasoner"


def test_shared_key_file_serializes_simultaneous_writes(tmp_path: Path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    stores = [http_api.create_app(tmp_path).state.ui_store for _ in range(2)]
    start = Barrier(2)

    def save(index, env_name):
        start.wait(timeout=5)
        stores[index].update(llm_api_key_env=env_name, api_key=f"sk-review-concurrent-{index}")

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(save, 0, "ZHIPU_API_KEY")
        second = pool.submit(save, 1, "DEEPSEEK_API_KEY")
        first.result(timeout=15)
        second.result(timeout=15)
    assert stores[0].get_runtime_api_key() == "sk-review-concurrent-0"
    assert stores[1].get_runtime_api_key() == "sk-review-concurrent-1"


def test_key_store_failed_commit_and_corrupt_file_are_safe(tmp_path: Path, monkeypatch):
    path = Path(os.environ["ANTENNA_AGENT_KEY_STORE"])
    app = http_api.create_app(tmp_path)
    client = TestClient(app)
    original = "sk-review-original-1234"
    assert client.post("/v1/ui/settings", json={"api_key": original}).status_code == 200
    before = path.read_bytes()
    attempted = "sk-review-attempted-5678"

    def fail_commit(*_args):
        raise PermissionError(attempted)

    with monkeypatch.context() as patch:
        patch.setattr(app.state.ui_store, "_save_secret_store", fail_commit)
        failed = client.post("/v1/ui/settings", json={
            "api_key": attempted, "llm_api_key_env": "DEEPSEEK_API_KEY", "hfss_non_graphical": False,
        })
        assert failed.status_code == 400 and attempted not in failed.text
        rejected_clear = client.post("/v1/ui/settings", json={"clear_memory_api_key": True})
        assert rejected_clear.status_code == 400 and original not in rejected_clear.text
    assert app.state.ui_store.get_runtime_api_key() == original
    assert app.state.ui_store.hfss_non_graphical is True
    assert path.read_bytes() == before

    corrupt = b"\xff broken key file"
    path.write_bytes(corrupt)
    restarted = TestClient(http_api.create_app(tmp_path))
    assert restarted.get("/v1/ui/state").status_code == 200
    failed = restarted.post("/v1/ui/settings", json={"api_key": attempted})
    assert failed.status_code == 400 and attempted not in failed.text
    assert path.read_bytes() == corrupt


def test_key_input_is_absent_from_validation_errors_and_public_fields(tmp_path: Path):
    app = http_api.create_app(tmp_path)
    client = TestClient(app)
    key = "sk-review-never-echo-22"
    for route, payload in [
        ("settings", {"api_key": [key]}),
        ("settings", [key]),
        ("settings", {"api_key": key, "llm_model": key}),
        ("settings", {"api_key": key, "llm_provider": key}),
        ("settings", {"api_key": key, "llm_base_url": f"https://example.org/v1/{key}"}),
        ("settings", {"llm_base_url": f"https://example.org/v1?key={key}"}),
        ("detect-api", {"api_key": {"input": key}}),
    ]:
        response = client.post(f"/v1/ui/{route}", json=payload)
        assert response.status_code in {400, 422}
        assert key not in response.text

    def fail_detection(_key):
        raise RuntimeError(key)

    app.state.detect_api_fn = fail_detection
    failed = client.post("/v1/ui/detect-api", json={"api_key": key})
    assert failed.status_code == 400 and key not in failed.text

    app.state.detect_api_fn = lambda _key: {
        "cleaned_key": key,
        "provider": "openai_compatible",
        "base_url": "https://open.bigmodel.cn/api/paas/v4",
        "api_key_env": "ZHIPU_API_KEY",
        "provider_label": "智谱",
        "model": "glm-4-flash",
        "models": ["glm-4-flash", key, "glm-4-air"],
        "unexpected": {"value": key},
        "note": key,
    }
    detected = client.post("/v1/ui/detect-api", json={"api_key": key})
    assert detected.status_code == 200 and key not in detected.text
    assert "unexpected" not in detected.json()["detection"]
    assert detected.json()["detection"]["models"] == ["glm-4-flash", "glm-4-air"]
    response = client.post("/v1/ui/settings", json={"llm_model": key})
    assert response.status_code == 400 and key not in response.text
    assert key not in client.get("/v1/ui/state").text
    assert key not in client.get("/").text


def test_saved_profiles_restore_detected_models_and_keep_runtime_configs_separate(
    tmp_path: Path,
):
    from antenna_agent.ui.settings import UISettingsStore

    env_path = Path(os.environ["ANTENNA_AGENT_KEY_STORE"])
    path = env_path.with_name("explicit.json")
    store = UISettingsStore(tmp_path, secret_store_path=path)
    zhipu, deepseek = "sk-review-models-zhipu-1234", "sk-review-models-deepseek-5678"
    store.update(api_key=zhipu, provider_label="智谱测试", models=["glm-4-air", "glm-4-flash"])
    previous, previous_key, _ = store.prepare_llm_run(tmp_path)
    store.update(llm_api_key_env="DEEPSEEK_API_KEY", api_key=deepseek, hfss_non_graphical=False)
    current, current_key, _ = store.prepare_llm_run(tmp_path)
    assert previous_key == zhipu and current_key == deepseek
    assert previous != current
    for rel, expected in [(previous, "ZHIPU_API_KEY"), (current, "DEEPSEEK_API_KEY")]:
        raw = (tmp_path / rel).read_text(encoding="utf-8")
        assert zhipu not in raw and deepseek not in raw
        assert json.loads(raw)["api_key_env"] == expected
    assert env_path.exists() is False

    restarted = http_api.create_app(tmp_path, secret_store_path=path).state.ui_store
    assert restarted.get_runtime_api_key() is None
    assert restarted.hfss_non_graphical is True
    with pytest.raises(ValueError, match="单独清除"):
        restarted.update(llm_api_key_env="ZHIPU_API_KEY", clear_memory_api_key=True)
    zhipu_settings = restarted.update(llm_api_key_env="ZHIPU_API_KEY")
    assert restarted.get_runtime_api_key() is None
    assert zhipu_settings["llm_provider_label"] == "智谱测试"
    assert zhipu_settings["llm_available_models"] == ["glm-4-air", "glm-4-flash"]
    assert restarted.update(llm_base_url="https://example.org/v1")[
        "llm_available_models"
    ] == ["glm-4-flash"]
    assert not {"workspace", "hfss_non_graphical"} & json.loads(path.read_text(encoding="utf-8")).keys()


def test_previous_store_format_and_cross_instance_runtime_routing(tmp_path: Path):
    path = Path(os.environ["ANTENNA_AGENT_KEY_STORE"])
    path.parent.mkdir()
    old_key, other_key = "sk-review-legacy-primary", "sk-review-legacy-secondary"
    path.write_text(json.dumps({
        "schema_version": 1,
        "llm": {
            "provider": "openai_compatible",
            "base_url": "https://example.org/v1",
            "api_key_env": "CUSTOM_API_KEY",
            "model": "custom-chat",
            "context_window_tokens": 128000,
            "max_output_tokens": 4096,
            "request_timeout_seconds": 60,
        },
        "keys": {"CUSTOM_API_KEY": old_key, "OPENAI_API_KEY": other_key},
        "provider_label": "Custom",
        "models": ["custom-chat", "custom-chat-lite"],
    }), encoding="utf-8")
    first = http_api.create_app(tmp_path).state.ui_store
    second = http_api.create_app(tmp_path).state.ui_store
    assert first.get_runtime_api_key() is None
    assert old_key not in path.read_text() and other_key not in path.read_text()
    assert first.public_dict()["llm_available_models"] == ["custom-chat", "custom-chat-lite"]

    next_key = "sk-review-legacy-replacement"
    second.update(llm_base_url="https://api.example.net/v1", llm_model="custom-next", api_key=next_key)
    rel, key, model = first.prepare_llm_run(tmp_path)
    config = json.loads((tmp_path / rel).read_text(encoding="utf-8"))
    assert key is None
    assert second.get_runtime_api_key() == next_key
    assert model == config["model"] == "custom-next"
    assert config["base_url"] == "https://api.example.net/v1"
    assert first.public_dict()["llm_base_url"] == config["base_url"]
    other_settings = first.update(llm_api_key_env="OPENAI_API_KEY")
    assert other_settings["llm_base_url"] == "https://api.openai.com/v1"
    assert first.get_runtime_api_key() is None


def test_key_path_defaults_and_workspace_override_guard(tmp_path: Path, monkeypatch):
    from antenna_agent.ui.settings import UISettingsStore, default_saved_key_path

    isolated = Path(os.environ["ANTENNA_AGENT_KEY_STORE"])
    local = isolated.parent / "LocalAppData"
    home = isolated.parent / "home"
    monkeypatch.setenv("LOCALAPPDATA", str(local))
    monkeypatch.setattr(Path, "home", lambda: home)
    assert default_saved_key_path() == isolated
    monkeypatch.delenv("ANTENNA_AGENT_KEY_STORE")
    expected = local if os.name == "nt" else home / ".local" / "share"
    assert default_saved_key_path() == expected / "AntennaAgent" / "saved_llm_keys.json"
    monkeypatch.delenv("LOCALAPPDATA")
    assert default_saved_key_path() == home / ".local/share/AntennaAgent/saved_llm_keys.json"
    with pytest.raises(ValueError, match="工作区以外"):
        UISettingsStore(tmp_path, secret_store_path=tmp_path / "unexpected.json")
    assert not (tmp_path / "unexpected.json").exists()


def test_pipeline_run_inherits_ui_hfss_window_mode(tmp_path: Path, monkeypatch):
    captured: list[dict[str, Any]] = []

    def fake_pipeline(workspace, *, config=None, config_path=None):
        captured.append(dict(config or {}))
        return {"ok": True, "hfss_solved": False, "stages": []}

    monkeypatch.setattr(http_api, "run_production_pipeline", fake_pipeline)
    app = http_api.create_app(tmp_path)
    client = TestClient(app)

    # Flip UI toggle to foreground graphical supervision
    assert client.post("/v1/ui/settings", json={"hfss_non_graphical": False}).status_code == 200

    # Pipeline inherits non_graphical=False from UI toggle
    r1 = client.post("/v1/pipeline-run", json={"config": {"case_id": "C02"}})
    assert r1.status_code == 200
    assert captured[-1]["non_graphical"] is False
    assert r1.json()["hfss_window_mode"] == "graphical"

    # Explicit request override hfss_non_graphical=True wins over UI toggle
    r2 = client.post(
        "/v1/pipeline-run",
        json={"config": {"case_id": "C02"}, "hfss_non_graphical": True},
    )
    assert r2.status_code == 200
    assert captured[-1]["non_graphical"] is True
    assert r2.json()["hfss_window_mode"] == "headless"

    # Explicit config["non_graphical"] wins over both
    r3 = client.post(
        "/v1/pipeline-run",
        json={"config": {"case_id": "C02", "non_graphical": True}, "hfss_non_graphical": False},
    )
    assert r3.status_code == 200
    assert captured[-1]["non_graphical"] is True


def test_ui_offline_demo_and_mock_agent_run(tmp_path: Path):
    app = http_api.create_app(tmp_path)
    client = TestClient(app)

    demo = client.post("/v1/ui/offline-demo", json={})
    assert demo.status_code == 200
    assert demo.json()["ok"] is True

    agent = client.post(
        "/v1/ui/agent-run",
        json={
            "case_id": "EngineeringDemo",
            "question": "What is the operating frequency?",
            "mode": "mock",
            "max_model_requests": 4,
            "max_tool_calls": 6,
        },
    )
    assert agent.status_code == 200
    data = agent.json()
    assert data["mode"] == "mock"
    assert data["case_id"] == "EngineeringDemo"


def test_cli_modeling_build_graphical_and_headless_flags(tmp_path: Path, capsys):
    repo_root = Path(__file__).resolve().parents[1]
    cfg_src = repo_root / "config" / "examples" / "cases" / "EngineeringDemo" / "dipole_plan.json"
    dest_cfg = tmp_path / "dipole_plan.json"
    dest_cfg.write_text(cfg_src.read_text(encoding="utf-8"), encoding="utf-8")

    code1 = cli_main(
        [
            "modeling-build",
            "--workspace",
            str(tmp_path),
            "--config",
            "dipole_plan.json",
            "--output-rel",
            "out/graphical_test.aedt",
            "--dry-run",
            "--graphical",
        ]
    )
    out1 = json.loads(capsys.readouterr().out)
    assert code1 == 0
    assert out1["non_graphical"] is False
    assert out1["hfss_window_mode"] == "graphical"

    code2 = cli_main(
        [
            "modeling-build",
            "--workspace",
            str(tmp_path),
            "--config",
            "dipole_plan.json",
            "--output-rel",
            "out/headless_test.aedt",
            "--dry-run",
            "--headless",
        ]
    )
    out2 = json.loads(capsys.readouterr().out)
    assert code2 == 0
    assert out2["non_graphical"] is True
    assert out2["hfss_window_mode"] == "headless"


def test_live_solve_adapter_forwards_non_graphical(tmp_path: Path):
    work = tmp_path / "work.aedt"
    work.write_text("dummy", encoding="utf-8")
    seen: list[tuple[str, dict[str, Any]]] = []

    def fake_runner(*, operation: str, payload: dict[str, Any], **_kwargs: Any) -> dict[str, Any]:
        seen.append((operation, dict(payload)))
        if operation == "validate_solve_ready":
            return {
                "status": "ok",
                "hfss_solved": False,
                "result": {"model_verified": True, "setup_verified": True},
            }
        return {"status": "ok", "result": {"ok": True, "state": "running", "analyze_called": True}}

    policy = SolvePolicy(allow_live_analyze=True, allow_readonly_precheck=True)
    adapter = LiveSolveAdapter(policy=policy, workspace=tmp_path, bridge_runner=fake_runner)
    res = adapter.submit(
        {
            "mode": "live",
            "solve_authorized": True,
            "design_name": "D1",
            "setup_name": "S1",
            "aedt_version": "2024.2",
            "work_copy_rel": "work.aedt",
            "work_copy_sha256": "abc",
            "non_graphical": False,
        },
        action_id="act_1",
    )
    assert res["ok"] is True
    assert seen[-1][0] == "submit_analyze"
    assert seen[-1][1]["non_graphical"] is False


def test_ui_retrieve_defaults_to_keyword_and_vector_is_explicit(tmp_path: Path):
    import base64

    app = http_api.create_app(tmp_path)
    client = TestClient(app)
    text = "Section 1. Microstrip patch antenna at 5.8 GHz with patch length L = 12.4 mm."
    uploaded = client.post(
        "/v1/ui/upload-paper",
        json={
            "filename": "retrieve_probe.txt",
            "content_base64": base64.b64encode(text.encode("utf-8")).decode(),
            "case_id": "RetrieveProbe",
            "build_vector": False,
        },
    )
    assert uploaded.status_code == 200
    assert uploaded.json()["vector_built"] is False

    default = client.post(
        "/v1/ui/retrieve",
        json={"case_id": "RetrieveProbe", "query": "5.8 GHz patch length"},
    )
    assert default.status_code == 200
    body = default.json()
    assert body["method"] == "keyword"
    assert body["status"] == "ok"
    assert len(body["hits"]) >= 1
    assert "12.4" in json.dumps(body["hits"], ensure_ascii=False)

    missing = client.post(
        "/v1/ui/retrieve",
        json={"case_id": "RetrieveProbe", "query": "5.8 GHz", "method": "vector"},
    )
    assert missing.status_code == 400
    assert "sk-" not in missing.text


def test_ui_plugin_installer_requires_explicit_consent(tmp_path: Path):
    import time

    from antenna_agent.ui.installer import PluginInstallerManager

    executed: list[tuple[str, bool]] = []

    def fake_exec(ws, plugin, use_mirror, job):
        executed.append((plugin, use_mirror))
        job.append_log(f"mock installed {plugin}")

    app = http_api.create_app(tmp_path)
    app.state.plugin_installer._executor = fake_exec
    client = TestClient(app)

    # Without explicit consent, installation must be refused
    refused = client.post(
        "/v1/ui/plugins/install",
        json={"plugin": "pyaedt", "consent": False},
    )
    assert refused.status_code == 400
    assert executed == []

    # Unknown plugin refused
    bad = client.post(
        "/v1/ui/plugins/install",
        json={"plugin": "unknown_tool", "consent": True},
    )
    assert bad.status_code == 400

    # With consent=True, background job runs and records logs
    ok = client.post(
        "/v1/ui/plugins/install",
        json={"plugin": "embedding_e5", "consent": True, "use_china_mirror": True},
    )
    assert ok.status_code == 200
    for _ in range(30):
        jobs = client.get("/v1/ui/plugins/jobs").json()["jobs"]
        if jobs["embedding_e5"]["status"] != "running":
            break
        time.sleep(0.05)
    assert jobs["embedding_e5"]["status"] == "succeeded"
    assert executed == [("embedding_e5", True)]
    assert isinstance(app.state.plugin_installer, PluginInstallerManager)


def test_ui_folder_picker_and_custom_plugin_target_dir(tmp_path: Path):
    app = http_api.create_app(tmp_path)
    picked = tmp_path / "picked_dir"
    picked.mkdir()

    app.state.pick_folder_fn = lambda *, title, initial_dir=None: str(picked)
    client = TestClient(app)

    r1 = client.post("/v1/ui/pick-folder", json={"title": "choose"})
    assert r1.status_code == 200
    assert r1.json() == {"ok": True, "cancelled": False, "path": str(picked)}

    app.state.pick_folder_fn = lambda *, title, initial_dir=None: None
    r2 = client.post("/v1/ui/pick-folder", json={"title": "choose"})
    assert r2.status_code == 200
    assert r2.json() == {"ok": True, "cancelled": True, "path": None}

    # Docling must refuse non-ASCII custom path
    bad_docling = client.post(
        "/v1/ui/plugins/install",
        json={"plugin": "docling", "consent": True, "target_dir": str(tmp_path / "中文路径")},
    )
    assert bad_docling.status_code == 400
    assert "纯英文" in bad_docling.json()["detail"]


def test_ui_detect_api_key_and_cost_tracking(tmp_path: Path):
    from antenna_agent.ui.autodetect import detect_and_probe_api_key, estimate_usage_cost

    # Unit check: Zhipu key auto-detection with mocked /models probe
    fake_zhipu = "0123456789abcdef0123456789abcdef.AbCdEfGhIj1234"
    det = detect_and_probe_api_key(
        fake_zhipu,
        probe_fn=lambda url, key: (
            "bigmodel.cn" in url,
            ["glm-4-plus", "glm-4-flash", "embedding-3"],
        ),
    )
    assert det["provider"] == "openai_compatible"
    assert det["model"] == "glm-4-flash"
    assert "embedding-3" not in det["models"]
    assert det["pricing"]["is_free"] is True

    # Unit check: generic sk- key probes DeepSeek vs SiliconFlow
    det2 = detect_and_probe_api_key(
        "sk-test-deepseek-key-123456",
        probe_fn=lambda url, key: ("deepseek.com" in url, ["deepseek-chat", "deepseek-reasoner"]),
    )
    assert det2["provider"] == "deepseek"
    assert det2["model"] == "deepseek-chat"

    # Unit check: honest cost estimation
    paid = estimate_usage_cost("deepseek-chat", {"prompt_tokens": 10000, "completion_tokens": 2000})
    assert paid["known"] is True and paid["is_free"] is False
    assert abs(paid["cost_cny"] - 0.036) < 1e-6

    unk = estimate_usage_cost("my-custom-unknown-model", {"prompt_tokens": 500, "completion_tokens": 100})
    assert unk["known"] is False and unk["cost_cny"] is None

    # HTTP route /v1/ui/detect-api never echoes raw secret & updates settings
    app = http_api.create_app(tmp_path)
    app.state.detect_api_fn = lambda k: det
    client = TestClient(app)

    resp = client.post("/v1/ui/detect-api", json={"api_key": fake_zhipu})
    assert resp.status_code == 200
    assert fake_zhipu not in resp.text
    body = resp.json()
    assert body["settings"]["llm_model"] == "glm-4-flash"
    assert body["settings"]["api_key_source"] == "memory"

    assert app.state.ui_store.get_runtime_api_key() == fake_zhipu
    restarted = http_api.create_app(tmp_path)
    assert restarted.state.ui_store.get_runtime_api_key() is None
    assert fake_zhipu not in client.get("/v1/ui/state").text

    # Reset usage endpoint
    rst = client.post("/v1/ui/usage/reset", json={})
    assert rst.status_code == 200
    assert rst.json()["session_usage"]["estimated_cost_cny"] == 0.0


def test_agentic_auto_budget_planner_and_ui_features(tmp_path: Path):
    from antenna_agent.ui.autodetect import plan_agentic_budget

    light = plan_agentic_budget("工作频率是多少？")
    assert light["tier"] == "light" and light["max_model_requests"] == 4

    std = plan_agentic_budget("请查找贴片尺寸以及工作频段并给出引用")
    assert std["tier"] == "standard" and std["max_model_requests"] == 6

    deep = plan_agentic_budget("请查找贴片尺寸与基板参数，并用微带公式估算对比误差和优化建议")
    assert deep["tier"] == "deep" and deep["max_model_requests"] == 10

    app = http_api.create_app(tmp_path)
    client = TestClient(app)
    html = client.get("/").text
    assert "自动判断 (Agentic)" in html
    assert "免费 API 获取指引" in html
    assert "上传论文 PDF" in html
    assert "NVIDIA NIM" in html
    assert "offline-demo" not in html
    assert "agentMode" not in html
    assert "tab-pipeline" not in html
    assert "tab-audit" not in html


def test_ui_upload_paper_pdf_and_nvidia_gemini_autodetect(tmp_path: Path):
    import base64

    from antenna_agent.ui.autodetect import detect_and_probe_api_key

    # Auto-detect NVIDIA NIM & Google Gemini keys
    nv = detect_and_probe_api_key(
        "nvapi-test-1234567890",
        probe_fn=lambda url, key: ("nvidia.com" in url, ["deepseek-ai/deepseek-v3.2", "meta/llama-3.3-70b-instruct"]),
    )
    assert nv["provider"] == "openai_compatible"
    assert "nvidia.com" in nv["base_url"]
    assert nv["model"] == "deepseek-ai/deepseek-v3.2"

    gm = detect_and_probe_api_key(
        'GEMINI_API_KEY="AIzaSyTestKey123456789012345678901234"',
        probe_fn=lambda url, key: (
            "googleapis.com" in url and key.startswith("AIzaSy"),
            ["models/chat-bison-001", "models/embedding-001", "models/gemini-2.5-flash", "models/gemini-2.5-pro"],
        ),
    )
    assert "googleapis.com" in gm["base_url"]
    assert gm["model"] == "gemini-2.5-flash"
    assert "chat-bison-001" not in gm["models"]
    assert all(not m.startswith("models/") for m in gm["models"])

    # Explicit provider_hint="gemini" succeeds even for non-AIza relay/custom keys
    gm_hint = detect_and_probe_api_key(
        "custom-gemini-key-xyz",
        provider_hint="gemini",
        probe_fn=lambda url, key: (False, []),
    )
    assert gm_hint["provider_key"] == "gemini"
    assert gm_hint["model"] == "gemini-flash-lite-latest"

    # Gemini wire request body sanitizes unsupported JSON schema keywords without mutating TOOL_SCHEMAS
    from antenna_agent.agent.tools import TOOL_SCHEMAS
    from antenna_agent.llm.client import DeepSeekClient
    from antenna_agent.llm.config import DeepSeekConfig

    gem_cfg = DeepSeekConfig(
        provider="openai_compatible",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        api_key_env="GEMINI_API_KEY",
        model="models/gemini-2.5-flash",
        thinking="disabled",
        stream=False,
        request_timeout_seconds=30.0,
        max_retries=1,
        max_model_requests=4,
        max_tool_calls=6,
        max_http_attempts=4,
        max_output_tokens=2048,
        context_window_tokens=128000,
        token_safety_margin=2048,
        allow_unverified_limits=True,
    )
    gem_client = DeepSeekClient(gem_cfg, api_key="AIzaSyDummy")
    wire_body = gem_client.build_request_body(
        messages=[{"role": "user", "content": "hi"}],
        tools=TOOL_SCHEMAS,
    )
    assert wire_body["model"] == "gemini-2.5-flash"
    wire_tools_str = json.dumps(wire_body["tools"])
    assert "additionalProperties" not in wire_tools_str
    assert "minLength" not in wire_tools_str
    # Original TOOL_SCHEMAS must remain intact for local validator
    assert "additionalProperties" in json.dumps(TOOL_SCHEMAS)

    # Upload paper endpoint (.txt with Chinese filename + real C02 PDF)
    app = http_api.create_app(tmp_path)
    client = TestClient(app)

    bad = client.post(
        "/v1/ui/upload-paper",
        json={"filename": "malware.exe", "content_base64": base64.b64encode(b"abc").decode()},
    )
    assert bad.status_code == 400

    txt_payload = base64.b64encode(
        "Section 1. Microstrip patch antenna at 5.8 GHz with patch length L = 12.4 mm and S11 = -24 dB.".encode("utf-8")
    ).decode()
    up1 = client.post(
        "/v1/ui/upload-paper",
        json={"filename": "我的微带天线论文.txt", "content_base64": txt_payload, "build_vector": False},
    )
    assert up1.status_code == 200
    d1 = up1.json()
    assert d1["ok"] is True
    assert d1["chunk_count"] >= 1
    assert d1["case_id"] in d1["environment"]["indexed_cases"]

    c02_pdf = Path(__file__).resolve().parents[1] / "cases" / "C02" / "paper.pdf"
    if c02_pdf.is_file():
        pdf_b64 = base64.b64encode(c02_pdf.read_bytes()).decode()
        up2 = client.post(
            "/v1/ui/upload-paper",
            json={"filename": "C02_Patch.pdf", "content_base64": pdf_b64, "build_vector": False},
        )
        assert up2.status_code == 200
        d2 = up2.json()
        assert d2["case_id"] == "C02_Patch"
        assert d2["chunk_count"] > 10
