"""Inference backends, endpoint probing, benchmark tiers, queues, and embedders."""

from __future__ import annotations

import json
import re
import socket
import sys
import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, ClassVar

import pytest

from aitopsy.config import AitopsyConfig, InferenceConfig, PrivacyConfig, SinkConfig
from aitopsy.domain.backend import InferenceRequest
from aitopsy.domain.policy import PrivacyLane
from aitopsy.embedding import (
    Fts5Bm25Embedder,
    LocalOptionalEmbedder,
    OpenAIHttpEmbedder,
    lexical_search,
    resolve_embedder,
)
from aitopsy.errors import ConfigError, ExitCode, MissingDependencyError, PolicyBlockedError
from aitopsy.inference import (
    AnthropicApiBackend,
    GeminiApiBackend,
    HostAgentQueueBackend,
    ManualFileQueueBackend,
    OpenAICompatBackend,
    PullQueueWait,
    benchmark_backend,
    probe_endpoints,
    resolve_inference_backend,
)
from aitopsy.inference.cli_worker import CliDriverBackend
from aitopsy.paths import resolve_paths
from aitopsy.policy.taint import TaintLabel

SK = "sk-" + "test" * 8  # assembled at runtime (OSS hygiene gate)
CLOUD_OK = PrivacyConfig(default_lane="cloud", allow_cloud_egress=True)


class _FakeLLM(BaseHTTPRequestHandler):
    requests: ClassVar[list[dict[str, Any]]] = []

    def log_message(self, *args: Any) -> None:
        pass

    def _send(self, status: int, body: Any) -> None:
        raw = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        if self.path.endswith("/v1/models"):
            self._send(200, {"data": [{"id": "m-1"}, {"id": "m-0"}]})
        else:
            self._send(404, {})

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).requests.append({"path": self.path, "body": body})
        if self.path.endswith("/chat/completions"):
            prompt = body["messages"][-1]["content"]
            needles = re.findall(r"NEEDLE marker: (\S+)", prompt)
            content = json.dumps({"status": "ok", "sum": 42, "needles": needles})
            self._send(
                200,
                {
                    "choices": [{"message": {"content": f"```json\n{content}\n```"}}],
                    "usage": {"prompt_tokens": 900, "completion_tokens": 30},
                },
            )
        elif self.path.endswith("/embeddings"):
            data = [
                {"index": i, "embedding": [float(len(t)), 1.0, 0.0]}
                for i, t in enumerate(body["input"])
            ]
            self._send(200, {"data": list(reversed(data))})
        else:
            self._send(404, {})


@pytest.fixture()
def fake_llm() -> Iterator[str]:
    _FakeLLM.requests = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), _FakeLLM)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}/v1"
    server.shutdown()
    server.server_close()


def _request(text: str = "hello") -> InferenceRequest:
    return InferenceRequest(
        input_hash="h" * 64,
        prompt_version="t.v1",
        model_id="m-1",
        messages=({"role": "user", "content": text},),
        response_schema="{}",
    )


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


# -- OpenAI-compatible + benchmark ---------------------------------------------------
def test_openai_compat_benchmark_assigns_tiers(fake_llm: str) -> None:
    backend = OpenAICompatBackend(fake_llm, "m-1")
    assert backend.lane is PrivacyLane.LOCAL_ONLY
    canary = benchmark_backend(backend, canary=True)
    assert canary["pass"] and canary["schema_ok"] and canary["tier"] == "A"
    assert canary["needles_found"] == canary["needles_expected"]
    plain = benchmark_backend(backend)
    assert plain["pass"] and plain["tier"] == "B"
    sent = _FakeLLM.requests[-1]["body"]
    assert sent["response_format"]["type"] == "json_schema" and sent["temperature"] == 0


def test_benchmark_reports_unreachable_backend_without_raising() -> None:
    backend = OpenAICompatBackend(f"http://127.0.0.1:{_free_port()}/v1", "m", timeout_s=0.5)
    result = benchmark_backend(backend)
    assert result["pass"] is False and result["tier"] == "C"
    assert result["error"]["code"] == "backend_transient"
    assert result["error"]["exit_code"] == ExitCode.RETRYABLE


def test_probe_endpoints_is_fast_and_never_leaks_keys(
    fake_llm: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", SK)
    cfg = AitopsyConfig(inference=InferenceConfig(mode="openai_compat", endpoint=fake_llm))
    started = time.monotonic()
    found = probe_endpoints(cfg, timeout_s=0.3, include_standard=False)
    assert time.monotonic() - started < 3.0
    http = [e for e in found if e["kind"] == "openai_compat"]
    assert http == [
        {
            "kind": "openai_compat",
            "name": "configured",
            "endpoint": fake_llm,
            "lane": "local_only",
            "reachable": True,
            "models": ["m-0", "m-1"],
            "openai_compatible": True,
        }
    ]
    keys = {e["env"]: e["present"] for e in found if e["kind"] == "api_key"}
    assert keys["ANTHROPIC_API_KEY"] is True
    assert SK not in json.dumps(found)
    closed = AitopsyConfig(
        inference=InferenceConfig(
            mode="openai_compat", endpoint=f"http://127.0.0.1:{_free_port()}/v1"
        )
    )
    entry = probe_endpoints(closed, include_standard=False)[0]
    assert entry["reachable"] is False and entry["models"] == []


# -- airlock on remote inference ----------------------------------------------------
@pytest.mark.parametrize(
    "factory",
    [
        lambda p: OpenAICompatBackend("https://api.example.com/v1", "m", privacy=p),
        lambda p: AnthropicApiBackend("m", base_url="https://api.example.com", privacy=p),
        lambda p: GeminiApiBackend("m", base_url="https://api.example.com", privacy=p),
    ],
)
def test_airlock_blocks_secrets_and_private_data_before_remote_inference(factory: Any) -> None:
    backend = factory(CLOUD_OK)
    assert backend.lane is PrivacyLane.CLOUD
    with pytest.raises(PolicyBlockedError) as secret:
        backend.complete(_request(f"use key {SK} please"))
    assert secret.value.details["rule"] == "airlock.residual_secret"
    assert secret.value.exit_code == ExitCode.POLICY
    with pytest.raises(PolicyBlockedError) as private:
        backend.complete(_request("clean text"), label=TaintLabel(PrivacyLane.PRIVATE, "p1"))
    assert private.value.details["rule"] == "taint.lane_downgrade"
    with pytest.raises(PolicyBlockedError) as disabled:
        factory(PrivacyConfig()).complete(_request("clean text"))
    assert disabled.value.details["rule"] == "airlock.cloud_disabled"


def test_cloud_allowlist_restricts_destination_hosts() -> None:
    privacy = PrivacyConfig(
        default_lane="cloud", allow_cloud_egress=True, cloud_allowlist=["models.example.org"]
    )
    backend = OpenAICompatBackend("https://api.example.com/v1", "m", privacy=privacy)
    with pytest.raises(PolicyBlockedError) as exc:
        backend.complete(_request("clean text"))
    assert exc.value.details["rule"] == "airlock.host_not_allowlisted"


# -- resolution, CLI allowlist, pull queues ------------------------------------------
def test_resolve_inference_backend_modes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    paths = resolve_paths(state_dir=tmp_path / "state")
    with pytest.raises(ConfigError):
        resolve_inference_backend(AitopsyConfig(), paths)
    compat = AitopsyConfig(
        inference=InferenceConfig(mode="openai_compat", endpoint="http://127.0.0.1:9/v1")
    )
    assert isinstance(resolve_inference_backend(compat, paths), OpenAICompatBackend)
    pull = AitopsyConfig(inference=InferenceConfig(mode="work_pull"))
    assert isinstance(resolve_inference_backend(pull, paths), HostAgentQueueBackend)
    manual = AitopsyConfig(inference=InferenceConfig(mode="work_pull", worker="manual"))
    assert isinstance(resolve_inference_backend(manual, paths), ManualFileQueueBackend)
    cloud = AitopsyConfig(inference=InferenceConfig(mode="cloud", worker="anthropic", model="m"))
    assert isinstance(resolve_inference_backend(cloud, paths), AnthropicApiBackend)
    with pytest.raises(PolicyBlockedError):
        CliDriverBackend("bash")
    with pytest.raises(PolicyBlockedError):
        CliDriverBackend("/usr/bin/claude")
    monkeypatch.setenv("PATH", str(tmp_path / "empty-bin"))
    cli = AitopsyConfig(inference=InferenceConfig(mode="cli_driver", worker="claude"))
    with pytest.raises(MissingDependencyError) as missing:
        resolve_inference_backend(cli, paths)
    assert missing.value.exit_code == ExitCode.DEPENDENCY


@pytest.mark.parametrize("cls", [HostAgentQueueBackend, ManualFileQueueBackend])
def test_pull_queue_round_trip_with_sanitized_packs(cls: type, tmp_path: Path) -> None:
    paths = resolve_paths(state_dir=tmp_path / "state")
    backend = cls(paths)
    request = _request(f"token is {SK}")
    with pytest.raises(PullQueueWait) as wait:
        backend.complete(request)
    assert wait.value.exit_code == ExitCode.RETRYABLE
    pack_path = Path(wait.value.details["path"])
    assert pack_path.exists() and SK not in pack_path.read_text(encoding="utf-8")
    if cls is ManualFileQueueBackend:
        assert pack_path.parent.parent == paths.state_dir / "work_queue"
    with pytest.raises(PullQueueWait):  # re-enqueue is idempotent
        backend.complete(request)
    assert len(backend.pending()) == 1
    claimed = backend.claim("agent-1")
    assert claimed[0]["claimed_by"] == "agent-1" and backend.pending() == []
    backend.submit(claimed[0]["pack_id"], {"status": "ok"})
    assert backend.complete(request).payload == {"status": "ok"}


# -- embedders ----------------------------------------------------------------------
def test_fts5_embedder_is_deterministic_normalized_and_semantic() -> None:
    emb = Fts5Bm25Embedder(64)
    a, b, c = emb.embed(["sqlite wal checkpoint", "sqlite wal checkpoint", "banana bread"])
    assert a == b and len(a) == 64
    assert abs(sum(x * x for x in a) - 1.0) < 1e-6
    near = emb.embed_one("sqlite wal mode checkpoint")
    dot = lambda u, v: sum(x * y for x, y in zip(u, v, strict=True))  # noqa: E731
    assert dot(a, near) > dot(c, near)
    assert emb.fingerprint() == Fts5Bm25Embedder(64).fingerprint()
    assert emb.fingerprint() != Fts5Bm25Embedder(64).fit(["x y"]).fingerprint()
    docs = ["the wal file grows", "nothing relevant", "wal checkpoint wal"]
    assert lexical_search("wal checkpoint", docs)[0][0] == 2
    assert isinstance(resolve_embedder(AitopsyConfig()), Fts5Bm25Embedder)


def test_http_embedder_and_resolution(fake_llm: str) -> None:
    cfg = AitopsyConfig(
        sink=SinkConfig(
            options={
                "embedder": "openai_http",
                "embedding_endpoint": fake_llm,
                "embedding_model": "e-1",
            }
        )
    )
    embedder = resolve_embedder(cfg)
    assert isinstance(embedder, OpenAIHttpEmbedder)
    local = TaintLabel(PrivacyLane.LOCAL_ONLY, "p1")
    assert embedder.embed(["ab", "abcd"], label=local) == [[2.0, 1.0, 0.0], [4.0, 1.0, 0.0]]
    assert embedder.dimensions == 3
    with pytest.raises(PolicyBlockedError) as unlabeled:  # provenance is mandatory
        embedder.embed(["ab"])
    assert unlabeled.value.details["rule"] == "embedder.label_required"
    remote = OpenAIHttpEmbedder("https://api.example.com/v1", "e-1", privacy=CLOUD_OK)
    with pytest.raises(PolicyBlockedError):
        remote.embed([f"secret {SK}"], label=TaintLabel(PrivacyLane.CLOUD))


def test_local_embedder_missing_dependency_exits_3(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("sentence_transformers", "fastembed"):
        monkeypatch.setitem(sys.modules, name, None)
    with pytest.raises(MissingDependencyError) as exc:
        LocalOptionalEmbedder()
    assert exc.value.exit_code == ExitCode.DEPENDENCY
    assert "uv sync --extra local-embed" in exc.value.message
    cfg = AitopsyConfig(sink=SinkConfig(options={"embedder": "local"}))
    with pytest.raises(MissingDependencyError):
        resolve_embedder(cfg)
