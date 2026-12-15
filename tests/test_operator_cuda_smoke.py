"""Opt-in integration against a committed checkout and a loopback Telegram double."""
import json
import os
from pathlib import Path
import socketserver
import ssl
import subprocess
import sys
import threading
import time

import pytest
import torch


@pytest.mark.skipif(os.getenv("GOCUBE_TEST_JOB_CUDA") != "1" or not torch.cuda.is_available(),
                    reason="requires committed checkout and explicit CUDA smoke opt-in")
def test_scratch_public_cuda(tmp_path):
    from test_offline_scratch import register

    runs = tmp_path / "runs"
    register(runs)
    raw = json.loads(Path("configs/operator/torus9-offline-scratch-8x128.json").read_text())
    raw["run_id"] = "smoke"
    cfg = raw["offline_scratch"]
    del cfg["arena"]
    cfg.update(dataset={"first": 250, "last": 250, "sources": [
        {"first": 250, "last": 250, "lineage": "historical"}]}, batch_size=2,
        max_steps=4, validate_every=2, save_every=3,
        schedule={"warmup": 1, "rates": [.001, .0003], "stage_steps": [1]})
    params = tmp_path / "job.json"
    params.write_text(json.dumps(raw))
    _run_smoke(tmp_path, params, runs, collection=False)


@pytest.mark.skipif(not os.getenv("DAOQI_TEST_INSTALLATION") or not torch.cuda.is_available(),
                    reason="committed checkout and explicit Daoqi CUDA opt-in")
@pytest.mark.parametrize("size", [9, 16])
def test_daoqi_public_cuda(tmp_path, size):
    params = tmp_path / "job.json"
    params.write_text(json.dumps({
        "schema": "gocube-operator-job-v1", "run_id": "smoke",
        "self_play": {"generate_only": True, "board_mix": {str(size): 1}, "komi": 3.5, "external_player": {
            "engine": "daoqi", "installation": os.environ["DAOQI_TEST_INSTALLATION"],
            "capacity": 4, "analysis_workers": 4}},
        "training": {"iterations": 2, "games_per_iteration": 1, "mcts_simulations": 4},
        "execution": {"workers": 1}}))
    _run_smoke(tmp_path, params, tmp_path / "runs", collection=True, size=size)


@pytest.mark.skipif(not os.getenv("DAOQI_TEST_INSTALLATION") or not torch.cuda.is_available(),
                    reason="committed checkout and explicit Daoqi CUDA opt-in")
def test_daoqi_public_arena(tmp_path):
    from test_offline_scratch import register
    runs = tmp_path / "runs"
    register(runs)
    params = tmp_path / "job.json"
    params.write_text(json.dumps({
        "schema": "gocube-operator-job-v1", "run_id": "smoke",
        "arenas": [{"id": "paired", "candidate": "historical/M250", "games": 2,
                    "mcts_simulations": 3, "execution": {"workers": 1, "games_per_worker": 2},
                    "external_player": {"engine": "daoqi", "visits": 4,
                        "installation": os.environ["DAOQI_TEST_INSTALLATION"],
                        "capacity": 4, "analysis_workers": 4}}]}))
    _run_smoke(tmp_path, params, runs, collection=False, arena=True)


def _run_smoke(tmp_path, params, runs, *, collection, arena=False, size=9):
    from gocube_golden.artifact_resolver import ArtifactResolver
    cert, key = tmp_path / "test.crt", tmp_path / "test.key"
    subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "1",
                    "-subj", "/CN=api.telegram.org", "-addext", "subjectAltName=DNS:api.telegram.org",
                    "-keyout", key, "-out", cert], check=True, stderr=subprocess.PIPE)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(cert, key)
    messages = []

    class MockTelegram(socketserver.StreamRequestHandler):
        def handle(self):
            self.connection.settimeout(5)
            assert self.rfile.readline().startswith(b"CONNECT api.telegram.org:443 ")
            while self.rfile.readline().strip():
                pass
            self.wfile.write(b"HTTP/1.1 200 OK\r\n\r\n")
            with context.wrap_socket(self.connection, server_side=True) as conn:
                with conn.makefile("rb") as stream:
                    assert stream.readline().startswith(b"POST /botmock/sendMessage ")
                    headers = {}
                    while True:
                        line = stream.readline().strip()
                        if not line:
                            break
                        name, value = line.split(b":", 1)
                        headers[name.lower()] = value
                    body = json.loads(stream.read(int(headers[b"content-length"])))
                    assert body["chat_id"] == "local"
                    messages.append(body["text"])
                    conn.sendall(b'HTTP/1.0 200 OK\r\n\r\n{"ok":true,"result":{"message_id":1}}')

    with socketserver.ThreadingTCPServer(("127.0.0.1", 0), MockTelegram) as server:
        proxy = "http://127.0.0.1:%d" % server.server_address[1]
        env = dict(os.environ, https_proxy=proxy, HTTPS_PROXY=proxy, no_proxy="", NO_PROXY="",
                   SSL_CERT_FILE=str(cert), GOCUBE_TELEGRAM_BOT_TOKEN="mock",
                   GOCUBE_TELEGRAM_CHAT_ID="local", AZ_ORCHESTRATOR_RUNTIME_ROOT=str(tmp_path / "runtime"))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        command = [sys.executable, "-m", "gocube_golden.orchestrator_v2.production_entrypoint",
                   "job", str(params), "--runs-root", str(runs)]
        root = runs / "torus9/orchestration/workflows/smoke"
        try:
            owner = runs / f"torus{size}/active/smoke"

            def wait_for(expected):
                deadline = time.monotonic() + 120
                while time.monotonic() < deadline:
                    state = json.loads((root / "state.json").read_text())
                    if state["state"] != "RUNNING" and not (root / "runtime/controller.json").exists():
                        break
                    time.sleep(.2)
                assert state["state"] == expected, (root / "controller.log").read_text()

            def job(*args):
                subprocess.run(command + list(args), check=True, env=env, timeout=60)

            if not collection and not arena:
                subprocess.run(command[:4] + ["--telegram-test"], check=True, env=env, timeout=30)
                assert len(messages) == 1 and "Telegram notifications: OK" in messages.pop()
            job("--check")
            job()
            if collection:
                job("--pause")
                wait_for("PAUSED")
                job("--check")
                job("--resume")
            wait_for("COMPLETED")
            if arena:
                summary, = (runs / "torus9/evaluations").glob("*/summary.json")
                report = json.loads(summary.read_text())
                assert report["valid_games"] == 2
                assert "golden_rescore" not in report["external_comparison"]
                assert report["referee"]["id"] == "golden-2"
                return
            if collection:
                assert (owner / "runtime/heartbeats/collection.json").is_file()
                assert not (owner / "runtime/active-child.json").exists()
                shards = list((owner / "replay").glob("*.pt"))
                assert len(shards) == 2
                for path in shards:
                    shard = torch.load(path, weights_only=True, map_location="cpu")
                    game, = shard["games"]
                    assert game["komi"] == 3.5 and game["pi"].shape[1] == size * size + 1
                    assert (game["visits"].sum(1) == 3).all()
                    assert game["ownership"].shape[1] == size * size
                    assert shard["metadata"]["external_player"]["weights"]["sha256"] == game["actor_hash"]
                assert not list((owner / "checkpoints").glob("*"))
                assert len([m for m in messages if "SELF-PLAY STARTED" in m]) == 2
                return
            report = json.loads((owner / "report.json").read_text())
            assert report["optimizer_steps"] == 4
            assert ArtifactResolver(runs).checkpoint(report["best_checkpoint"]).path.is_file()
            assert (owner / "runtime/results/scratch-0.json").is_file()
            assert not (owner / "runtime/active-child.json").exists()
            assert messages
        finally:
            server.shutdown()


@pytest.mark.skipif(os.getenv("GOCUBE_TEST_JOB_CUDA") != "1" or not torch.cuda.is_available(),
                    reason="committed checkout and explicit CUDA opt-in")
def test_public_offline_v5_cuda(tmp_path):
    from test_offline_scratch import mixed_fixture
    runs = tmp_path / "runs"
    params = tmp_path / "job.json"
    params.write_text(json.dumps(mixed_fixture(runs)))
    _run_smoke(tmp_path, params, runs, collection=False)
    report = json.loads((runs / "torus9/active/smoke/report.json").read_text())
    assert report["source_updates"] == {"history": 1, "dao16": 3}
    assert len(report["test"]["by_source"]) == 2
