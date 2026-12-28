"""Remote egress guards: explicit withdrawal, isolated-open refusal, S3 exact origin,
Azure SAS redaction, and the HTTP server/client boundary (redirects, Host/Origin, 413,
unauthenticated non-loopback start, endpoint forms)."""

from __future__ import annotations

import argparse
import json
import sys
import threading
import types
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from aitopsy.config import AitopsyConfig, config_from_mapping
from aitopsy.errors import PolicyBlockedError, UsageError
from aitopsy.inference.http_guard import parse_origin
from aitopsy.inference.openai_compat import BackendTransientError
from aitopsy.remote import client as rclient
from aitopsy.remote import s3_backend
from aitopsy.remote.azure_backend import AzureBlobMirrorBackend, _strip_query
from aitopsy.remote.client import AitopsyHttpBackend, authorize_sync_endpoint, push_lane
from aitopsy.remote.server import make_remote_server
from aitopsy.remote.store import ServerLaneStore

GEN = "a" * 64
AT = "@"  # userinfo URLs built at runtime: the release hygiene scan reads emails
SAS = "sv=2024-05-04&ss=b&sp=rwdl&sig=SUPERSECRETSIG%3D"


class FakeBackend:
    """A remote with one machine; records what the client asked of it."""

    def __init__(self, status: str = "active") -> None:
        self.calls: list[tuple[str, str]] = []
        self.status = status

    def list_machines(self) -> list[dict[str, Any]]:
        self.calls.append(("list", ""))
        return [{"machine": "laptop-a", "status": self.status, "generation": GEN}]

    def upload_generation(self, machine: str, generation: str, data: bytes) -> dict[str, Any]:
        self.calls.append(("upload", machine))
        return {}

    def withdraw_machine(self, machine: str) -> dict[str, Any]:
        self.calls.append(("withdraw", machine))
        return {"machine": machine, "status": "withdrawn"}

    def download_generation(self, machine: str, generation: str) -> bytes:
        raise AssertionError("not used")


# -- --withdraw ---------------------------------------------------------------------------


@pytest.mark.parametrize("status", ["active", "withdrawn"])
@pytest.mark.parametrize("dry_run", [False, True])
def test_absent_machine_needs_explicit_withdraw(
    tmp_path: Path, status: str, dry_run: bool
) -> None:
    be = FakeBackend(status)
    with pytest.raises(UsageError, match="--withdraw") as err:
        push_lane(AitopsyConfig(), tmp_path, machine="laptop-a", backend=be, dry_run=dry_run)
    assert err.value.details["machine"] == "laptop-a"
    assert ("withdraw", "laptop-a") not in be.calls

    res = push_lane(
        AitopsyConfig(), tmp_path, machine="laptop-a", backend=be, dry_run=dry_run,
        withdraw=True,
    )
    action = "would_withdraw" if dry_run else "withdrawn"
    assert res["machines"] == [{"machine": "laptop-a", "action": action}]
    assert (("withdraw", "laptop-a") in be.calls) is (not dry_run)


def test_withdraw_needs_machine_and_an_absent_one(tmp_path: Path) -> None:
    be = FakeBackend()
    with pytest.raises(UsageError, match="--machine"):
        push_lane(AitopsyConfig(), tmp_path, backend=be, withdraw=True)
    assert be.calls == []
    here = tmp_path / "open" / "laptop-a"
    here.mkdir(parents=True)
    (here / ".telemetry.manifest.json").write_text("{}", encoding="utf-8")
    with pytest.raises(UsageError, match="still exists locally"):
        push_lane(AitopsyConfig(), tmp_path, machine="laptop-a", backend=be, withdraw=True)
    assert ("withdraw", "laptop-a") not in be.calls


def test_unknown_remote_machine_needs_no_withdraw(tmp_path: Path) -> None:
    be = FakeBackend()
    res = push_lane(AitopsyConfig(), tmp_path, machine="other-box", backend=be)
    assert res["machines"] == []
    assert ("withdraw", "other-box") not in be.calls


def test_run_push_forwards_cli_flags(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    seen: dict[str, Any] = {}
    monkeypatch.setattr(rclient, "push_lane", lambda *a, **kw: seen.update(kw) or {})
    ctx = types.SimpleNamespace(config=AitopsyConfig())
    rclient.run_push(argparse.Namespace(root=str(tmp_path)), ctx)
    assert seen["withdraw"] is False and seen["allow_isolated_open"] is False
    rclient.run_push(
        argparse.Namespace(root=str(tmp_path), withdraw=True, allow_isolated_open=True), ctx
    )
    assert seen["withdraw"] is True and seen["allow_isolated_open"] is True


# -- --allow-isolated-open ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("transcripts", "named"),
    [
        ({"isolated": "open"}, ["isolated", "unknown_workspace", "tool_paths"]),
        ({"isolated": "hidden", "unknown_workspace": "open"}, ["unknown_workspace"]),
        ({"isolated": "skip", "tool_paths": "open"}, ["tool_paths"]),
        ({"isolated": "hidden", "unknown_model": "open"}, ["unknown_model"]),
    ],
)
def test_open_push_refused_while_isolation_is_open(
    tmp_path: Path, transcripts: dict[str, str], named: list[str]
) -> None:
    cfg = config_from_mapping({"transcripts": transcripts})
    be = FakeBackend()
    with pytest.raises(UsageError, match="--allow-isolated-open") as err:
        push_lane(cfg, tmp_path, lane="open", backend=be)
    assert err.value.details["open_isolation_modes"] == named
    assert be.calls == []  # refused before contacting the remote
    with pytest.raises(UsageError):
        push_lane(cfg, tmp_path, lane="open", backend=be, dry_run=True)

    assert push_lane(cfg, tmp_path, lane="open", backend=be, allow_isolated_open=True)
    assert push_lane(cfg, tmp_path, lane="private", backend=FakeBackend())  # not open/


def test_open_push_allowed_when_isolation_is_closed(tmp_path: Path) -> None:
    for mode in ("skip", "hidden"):
        cfg = config_from_mapping({"transcripts": {"isolated": mode}})
        assert push_lane(cfg, tmp_path, lane="open", backend=FakeBackend())["machines"] == []


# -- S3: path-style + exact-origin before-send ---------------------------------------------


def _req(url: str) -> Any:
    return types.SimpleNamespace(url=url)


def test_s3_before_send_guard_pins_scheme_host_port() -> None:
    guard = s3_backend._exact_origin_guard(parse_origin("https://s3.example.com"))
    guard(request=_req("https://s3.example.com/bkt/aitopsy/key"))
    guard(request=_req("https://S3.EXAMPLE.COM:443/bkt/key?x-id=PutObject"))
    for bad in (
        "https://bkt.s3.example.com/key",  # virtual-hosted rewrite
        "http://s3.example.com/bkt/key",  # scheme downgrade
        "https://s3.example.com:8443/bkt/key",  # port drift
        "https://s3.us-west-2.amazonaws.com/bkt/key",  # region redirect
        f"https://user:pw{AT}s3.example.com/bkt/key",  # userinfo form
        "not a url",
    ):
        with pytest.raises(PolicyBlockedError) as err:
            guard(request=_req(bad))
        assert err.value.details["rule"] == "sync.s3_origin_drift"


def test_s3_client_uses_path_style_and_registers_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    made: dict[str, Any] = {}

    class Config:
        def __init__(self, **kw: Any) -> None:
            made["config"] = kw

    class Events:
        def __init__(self) -> None:
            self.handlers: list[tuple[str, Any]] = []

        def register(self, name: str, fn: Any) -> None:
            self.handlers.append((name, fn))

    def client(service: str, **kw: Any) -> Any:
        made["client"] = (service, kw)
        made["events"] = Events()
        meta = types.SimpleNamespace(
            endpoint_url=kw.get("endpoint_url", "https://s3.amazonaws.com"),
            events=made["events"],
        )
        return types.SimpleNamespace(meta=meta)

    boto3 = types.ModuleType("boto3")
    boto3.client = client  # type: ignore[attr-defined]
    bc = types.ModuleType("botocore")
    bc_config = types.ModuleType("botocore.config")
    bc_config.Config = Config  # type: ignore[attr-defined]
    bc_utils = types.ModuleType("botocore.utils")
    bc_utils.get_environ_proxies = lambda url: {}  # type: ignore[attr-defined]
    for name, mod in (("boto3", boto3), ("botocore", bc), ("botocore.config", bc_config),
                      ("botocore.utils", bc_utils)):
        monkeypatch.setitem(sys.modules, name, mod)

    s3_backend._create_boto3_client(endpoint_url="http://127.0.0.1:9000", bucket="bkt")
    assert made["config"]["s3"] == {"addressing_style": "path"}
    (name, guard), = made["events"].handlers
    assert name == "before-send.s3"
    guard(request=_req("http://127.0.0.1:9000/bkt/k"))
    with pytest.raises(PolicyBlockedError):
        guard(request=_req("http://bkt.127.0.0.1:9000/k"))


def test_s3_guard_refusal_is_not_reported_as_transient() -> None:
    class Client:
        def list_objects_v2(self, **_kw: Any) -> Any:
            raise PolicyBlockedError("drift", details={"rule": "sync.s3_origin_drift"})

    be = s3_backend.S3MirrorBackend("bkt", client=Client())
    with pytest.raises(PolicyBlockedError):
        be.list_machines()


def test_s3_unresolvable_endpoint_fails_closed() -> None:
    with pytest.raises(PolicyBlockedError):
        s3_backend._install_origin_guard(types.SimpleNamespace(), "")


# -- Azure: SAS never leaves through errors -------------------------------------------------


class AzureBoom(Exception):
    status_code = 403
    error_code = "AuthenticationFailed"

    def __str__(self) -> str:
        return (
            "Server failed to authenticate the request. RequestId:1 "
            f"URL: https://acct.blob.core.windows.net/c/aitopsy/x.json?{SAS}"
        )


class _Blob:
    def __init__(self, exc: BaseException) -> None:
        self.exc = exc

    def get_blob_properties(self) -> Any:
        raise self.exc

    def download_blob(self, **_kw: Any) -> Any:
        raise self.exc

    def upload_blob(self, *_a: Any, **_kw: Any) -> Any:
        raise self.exc

    def delete_blob(self) -> Any:
        raise self.exc


class _Container:
    def __init__(self, exc: BaseException) -> None:
        self.exc = exc

    def list_blobs(self, **_kw: Any) -> Any:
        raise self.exc

    def get_blob_client(self, _name: str) -> _Blob:
        return _Blob(self.exc)


def _assert_clean(err: BackendTransientError) -> None:
    text = f"{err} {json.dumps(err.details)} {err!r}"
    for leak in ("sig=", "SUPERSECRETSIG", "sv=2024", "?", "blob.core.windows.net"):
        assert leak not in text, (leak, text)
    assert err.__cause__ is None and err.__suppress_context__ is True
    assert "AzureBoom" in str(err) and "HTTP 403" in str(err)


@pytest.mark.parametrize(
    "call",
    [
        lambda be: be._list_names("aitopsy/"),
        lambda be: be._blob_exists("aitopsy/x.json"),
        lambda be: be._get_bytes("aitopsy/x.json", max_bytes=10),
        lambda be: be._put_bytes("aitopsy/x.json", b"{}"),
        lambda be: be._delete_blob("aitopsy/x.json"),
    ],
    ids=["list", "exists", "get", "put", "delete"],
)
def test_azure_errors_never_carry_the_sas(call: Any) -> None:
    be = AzureBlobMirrorBackend("ctr", container_client=_Container(AzureBoom()))
    with pytest.raises(BackendTransientError) as err:
        call(be)
    _assert_clean(err.value)
    assert err.value.details["error_code"] == "AuthenticationFailed"
    assert err.value.details["status"] == 403


def test_azure_untrusted_error_code_is_dropped() -> None:
    class Odd(AzureBoom):
        error_code = f"Bad?{SAS}"

    be = AzureBlobMirrorBackend("ctr", container_client=_Container(Odd()))
    with pytest.raises(BackendTransientError) as err:
        be._list_names("aitopsy/")
    assert err.value.details["error_code"] is None
    assert "SUPERSECRETSIG" not in str(err.value)


def test_azure_strip_query() -> None:
    assert _strip_query(f"https://acct.blob.core.windows.net/?{SAS}") == (
        "https://acct.blob.core.windows.net/"
    )
    assert _strip_query(f"https://u:p{AT}acct.blob.core.windows.net:444/x?sig=1#f") == (
        "https://acct.blob.core.windows.net:444/x"
    )


# -- HTTP server/client boundary ----------------------------------------------------------


def _serve(srv: ThreadingHTTPServer) -> str:
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{srv.server_address[1]}"


def test_client_refuses_redirects() -> None:
    class Redirect(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(302)
            self.send_header("Location", "http://198.51.100.7/steal")
            self.end_headers()

        def log_message(self, *_a: Any) -> None:
            return

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Redirect)
    try:
        be = AitopsyHttpBackend(_serve(srv), token="TOK", timeout_s=5)
        with pytest.raises(PolicyBlockedError) as err:
            be.list_machines()
        assert err.value.details["rule"] == "sync.redirect_refused"
    finally:
        srv.shutdown()
        srv.server_close()


def _status(url: str, *, method: str = "GET", headers: dict[str, str] | None = None,
            data: bytes | None = None) -> int:
    req = urllib.request.Request(url, data=data, headers=headers or {}, method=method)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=5) as resp:
            return int(resp.status)
    except urllib.error.HTTPError as exc:
        return int(exc.code)


def test_server_host_origin_and_413(tmp_path: Path) -> None:
    store = ServerLaneStore(tmp_path / "srv", lane="open")
    srv = make_remote_server(store, "127.0.0.1", 0, lane_token="TOK", max_upload_bytes=64)
    ep = _serve(srv)
    auth = {"Authorization": "Bearer TOK"}
    try:
        assert _status(f"{ep}/v1/machines", headers=auth) == 200
        assert _status(f"{ep}/v1/machines", headers={**auth, "Host": "evil.example"}) == 421
        assert _status(
            f"{ep}/v1/machines", headers={**auth, "Origin": "https://evil.example"}
        ) == 403
        assert _status(f"{ep}/v1/machines") == 401
        big = b"x" * 65
        assert _status(
            f"{ep}/v1/machines/laptop-a/generations/{GEN}", method="PUT",
            headers={**auth, "Content-Type": "application/gzip"}, data=big,
        ) == 413
    finally:
        srv.shutdown()
        srv.server_close()


def test_server_never_starts_unauthenticated_off_loopback(tmp_path: Path) -> None:
    store = ServerLaneStore(tmp_path / "srv", lane="open")
    with pytest.raises(UsageError, match="authentication required"):
        make_remote_server(store, "0.0.0.0", 0, allow_unauthenticated_loopback=True)
    with pytest.raises(UsageError, match="authentication required"):
        make_remote_server(store, "127.0.0.1", 0)


@pytest.mark.parametrize(
    "url",
    [
        f"https://user:pw{AT}sync.example.com",
        f"https://token{AT}sync.example.com",
        "https://sync.example.com/?token=abc",
        "https://sync.example.com/#frag",
        "ftp://sync.example.com",
        f"https://sync.example.com\\{AT}evil.example",
        "https://sync.example.com\x00.evil",
    ],
)
def test_sync_endpoint_forms_rejected(url: str) -> None:
    cfg = config_from_mapping({"privacy": {"allow_cloud_egress": True}})
    with pytest.raises(UsageError):
        authorize_sync_endpoint(url, lane="open", cfg=cfg)


def test_idna_endpoint_must_match_private_endpoint_exactly() -> None:
    cfg = config_from_mapping({"sync": {"private_endpoint": "https://sync.example.com"}})
    assert authorize_sync_endpoint("https://sync.example.com", lane="private", cfg=cfg)
    for lookalike in ("https://sync.ex\u0430mple.com",  # Cyrillic a
                      "https://xn--sync-example-9db.com",
                      "https://sync.example.com.evil.net"):
        with pytest.raises(PolicyBlockedError):
            authorize_sync_endpoint(lookalike, lane="private", cfg=cfg)
