"""Wave 5B: parsed-origin allowlists, redirect refusal, and fail-closed embedders."""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, ClassVar

import pytest

from aitopsy.config import AitopsyConfig, InferenceConfig, PrivacyConfig, SinkConfig
from aitopsy.domain.policy import PrivacyLane
from aitopsy.embedding import Fts5Bm25Embedder, OpenAIHttpEmbedder, embed_texts, resolve_embedder
from aitopsy.errors import ConfigError, PolicyBlockedError
from aitopsy.inference.http_guard import matches_entry, parse_origin
from aitopsy.inference.openai_compat import egress_gate, endpoint_lane, http_json
from aitopsy.policy.taint import TaintLabel

TOKEN = "tok-" + "Z9" * 10
CLOUD_OK = PrivacyConfig(default_lane="cloud", allow_cloud_egress=True)
LOCAL = TaintLabel(PrivacyLane.LOCAL_ONLY, "proj-a")


class _Hop(BaseHTTPRequestHandler):
    seen: ClassVar[list[dict[str, Any]]] = []
    target: ClassVar[str] = ""

    def log_message(self, *args: Any) -> None:
        pass

    def _go(self) -> None:
        # Drain request body before replying; on BSD/macOS closing a socket with unread
        # POST bytes sends TCP RST (Errno 54) before the client can read the 302 status.
        raw_len = self.headers.get("Content-Length")
        if raw_len:
            try:
                length = int(raw_len)
            except ValueError:
                length = 0
            if length > 0:
                self.rfile.read(length)
        type(self).seen.append({"path": self.path, "auth": self.headers.get("Authorization")})
        if self.path.startswith("/hop"):
            self.send_response(302)
            self.send_header("Location", type(self).target + "/landing")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        raw = json.dumps({"data": [{"index": 0, "embedding": [1.0, 0.0]}]}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    do_GET = do_POST = _go


@pytest.fixture()
def servers() -> Iterator[tuple[str, str]]:
    _Hop.seen = []
    started = []
    for _ in range(2):
        server = ThreadingHTTPServer(("127.0.0.1", 0), _Hop)
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, daemon=True).start()
        started.append(server)
    urls = [f"http://127.0.0.1:{s.server_address[1]}" for s in started]
    _Hop.target = urls[1]
    yield urls[0], urls[1]
    for server in started:
        server.shutdown()
        server.server_close()


def test_origin_parsing_and_strict_allowlist_matching() -> None:
    origin = parse_origin("HTTPS://API.Example.COM.:443/v1/../v1/chat")
    assert (origin.scheme, origin.host, origin.port, origin.path) == (
        "https", "api.example.com", 443, "/v1/chat",
    )  # fmt: skip
    for bad in ("ftp://api.example.com", "https://user:pw@api.example.com", "https://a b.com",
                "https://api.example.com\\@evil.test", "https://:99"):  # fmt: skip
        with pytest.raises(ConfigError):
            parse_origin(bad)
    entry = "https://api.example.com/v1"
    assert matches_entry("https://api.example.com/v1/embeddings", entry)
    assert not matches_entry("https://api.example.com/v10", entry)  # segment boundary
    assert not matches_entry("https://api.example.com.evil.test/v1", entry)
    assert not matches_entry("http://api.example.com/v1", entry)  # scheme differs
    assert not matches_entry("https://api.example.com:8443/v1", entry)  # port differs
    assert not matches_entry("https://api.example.com@evil.test/v1", entry)
    assert matches_entry("https://eu.api.example.com/x", "api.example.com")  # bare host
    assert not matches_entry("https://notapi.example.com/x", "api.example.com")


def test_private_backend_matches_parsed_origin_not_string_prefix() -> None:
    privacy = PrivacyConfig(private_backend="https://gpu.example.com/v1")
    assert endpoint_lane("https://gpu.example.com/v1/chat", privacy) is PrivacyLane.PRIVATE
    for spoof in (
        "https://gpu.example.com.attacker.test/v1",
        "https://gpu.example.com@attacker.test/v1",
        "https://gpu.example.com/v10",
        "http://gpu.example.com/v1",
    ):
        assert endpoint_lane(spoof, privacy) is PrivacyLane.CLOUD, spoof
    bare = PrivacyConfig(private_backend="gpu.example.com")
    assert endpoint_lane("https://gpu.example.com:9000/x", bare) is PrivacyLane.PRIVATE
    assert endpoint_lane("https://sub.gpu.example.com/x", bare) is PrivacyLane.CLOUD
    assert endpoint_lane("http://[::1]:8000/v1") is PrivacyLane.LOCAL_ONLY


def test_cloud_allowlist_uses_origins_and_refuses_unlabeled_when_required() -> None:
    privacy = PrivacyConfig(
        default_lane="cloud", allow_cloud_egress=True, cloud_allowlist=["https://api.example.com/v1"]
    )
    label = TaintLabel(PrivacyLane.CLOUD)
    ok = egress_gate(
        destination="https://api.example.com/v1/x", lane=PrivacyLane.CLOUD,
        payload={"t": "clean"}, label=label, privacy=privacy,
    )  # fmt: skip
    assert ok is not None and ok.clean
    with pytest.raises(PolicyBlockedError) as spoofed:
        egress_gate(
            destination="https://api.example.com.evil.test/v1/x", lane=PrivacyLane.CLOUD,
            payload={"t": "clean"}, label=label, privacy=privacy,
        )  # fmt: skip
    assert spoofed.value.details["rule"] == "airlock.host_not_allowlisted"
    with pytest.raises(PolicyBlockedError) as missing:
        egress_gate(
            destination="http://127.0.0.1:1/x", lane=PrivacyLane.LOCAL_ONLY,
            payload={}, privacy=privacy, require_label=True,
        )  # fmt: skip
    assert missing.value.details["rule"] == "airlock.label_required"


def test_redirects_are_refused_and_credentials_never_replayed(servers: tuple[str, str]) -> None:
    origin, other = servers
    with pytest.raises(PolicyBlockedError) as exc:
        http_json("GET", f"{origin}/hop", headers={"Authorization": f"Bearer {TOKEN}"})
    assert exc.value.details["rule"] == "http.redirect_refused" and exc.value.exit_code == 6
    assert [s["path"] for s in _Hop.seen] == ["/hop"]  # the other origin was never contacted
    embedder = OpenAIHttpEmbedder(f"{origin}/hop", "e-1")
    with pytest.raises(PolicyBlockedError):
        embedder.embed(["text"], label=LOCAL)
    assert all(s["path"].startswith("/hop") for s in _Hop.seen)
    assert other  # second server only ever existed as the redirect target


def test_embedders_require_labels_and_gate_their_own_destination(servers: tuple[str, str]) -> None:
    origin, _ = servers
    embedder = OpenAIHttpEmbedder(origin, "e-1")
    assert embedder.lane is PrivacyLane.LOCAL_ONLY
    assert embed_texts(embedder, ["a"], label=LOCAL) == [[1.0, 0.0]]
    with pytest.raises(PolicyBlockedError) as unlabeled:
        embed_texts(embedder, ["a"], label=None)
    assert unlabeled.value.details["rule"] == "embedder.label_required"
    with pytest.raises(PolicyBlockedError) as private:  # private text to a local_only server
        embed_texts(embedder, ["a"], label=TaintLabel(PrivacyLane.PRIVATE, "proj-a"))
    assert private.value.details["rule"] == "taint.lane_downgrade"
    cloud = OpenAIHttpEmbedder("https://api.example.com/v1", "e-1", privacy=CLOUD_OK)
    with pytest.raises(PolicyBlockedError) as downgrade:
        embed_texts(cloud, ["a"], label=LOCAL, privacy=CLOUD_OK)
    assert downgrade.value.details["rule"] == "taint.lane_downgrade"
    local = Fts5Bm25Embedder(16)
    assert len(embed_texts(local, ["x"], label=TaintLabel(PrivacyLane.PRIVATE, "p"))[0]) == 16
    assert local.embed(["x"], label=LOCAL) == local.embed(["x"])
    with pytest.raises(ConfigError):
        OpenAIHttpEmbedder("https://user:pw@api.example.com/v1", "e-1")


class _LegacyCloudEmbedder:
    embedder_id = "legacy"
    lane = "cloud"
    dimensions = 2

    def fingerprint(self) -> str:
        return "legacy"

    def embed(self, texts: list[str]) -> list[list[float]]:
        raise AssertionError("must never be called without a label-aware ABI")


def test_label_unaware_plugin_embedders_cannot_egress() -> None:
    with pytest.raises(PolicyBlockedError) as exc:
        embed_texts(_LegacyCloudEmbedder(), ["a"], label=TaintLabel(PrivacyLane.CLOUD),
                    privacy=CLOUD_OK)  # fmt: skip
    assert exc.value.details["rule"] == "embedder.label_unsupported"


def test_routes_never_inherit_the_inference_endpoint() -> None:
    options = {"embedder": "openai_http", "embedding_model": "e-1"}
    inference = InferenceConfig(mode="openai_compat", endpoint="http://127.0.0.1:8000/v1")
    legacy = AitopsyConfig(inference=inference, sink=SinkConfig(options=options))
    assert isinstance(resolve_embedder(legacy), OpenAIHttpEmbedder)  # legacy [sink] only
    with pytest.raises(ConfigError, match="never inherit"):
        resolve_embedder(legacy, options=options, inherit_inference_endpoint=False)
    from aitopsy.config import SinkRouteConfig

    routed = AitopsyConfig(
        inference=inference,
        sink=SinkConfig(options=options),
        sink_routes=[SinkRouteConfig(route_id="r1", kind="qdrant", options=options)],
    )
    with pytest.raises(ConfigError):
        resolve_embedder(routed)
