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
    from gocube_golden.artifact_resolver import ArtifactResolver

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
            subprocess.run(command[:4] + ["--telegram-test"], check=True, env=env, timeout=30)
            assert len(messages) == 1 and "Telegram notifications: OK" in messages.pop()
            for args in (["--check"], []):
                subprocess.run(command + args, check=True, env=env, timeout=60)
            deadline = time.monotonic() + 120
            while time.monotonic() < deadline:
                state = json.loads((root / "state.json").read_text())
                if state["state"] != "RUNNING" and not (root / "runtime/controller.json").exists():
                    break
                time.sleep(.2)
            assert state["state"] == "COMPLETED", (root / "controller.log").read_text()
            owner = runs / "torus9/active/smoke"
            report = json.loads((owner / "report.json").read_text())
            assert report["optimizer_steps"] == 4
            assert ArtifactResolver(runs).checkpoint(report["best_checkpoint"]).path.is_file()
            assert (owner / "runtime/results/scratch-0.json").is_file()
            assert not (owner / "runtime/active-child.json").exists()
            assert messages
        finally:
            server.shutdown()
