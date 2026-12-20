"""Hermetic tests for Slice 2: S3 / S3-compatible and Azure Blob sync backends."""

from __future__ import annotations

import io
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import pytest

from aitopsy.config import AitopsyConfig, config_from_mapping
from aitopsy.errors import MissingDependencyError, PolicyBlockedError, UsageError
from aitopsy.inference.openai_compat import BackendRejectedError
from aitopsy.remote.azure_backend import (
    AzureBlobMirrorBackend,
    extract_azure_connection_endpoint,
)
from aitopsy.remote.client import pull_lane, push_lane
from aitopsy.remote.object_store import authorize_object_store
from aitopsy.remote.s3_backend import S3MirrorBackend
from aitopsy.transcripts import export_transcripts


def _make_claude_fixture(home: Path, *, project: str, text: str, conv_id: str) -> None:
    proj_dir = home / ".claude" / "projects" / f"-home-user-projects-{project}"
    proj_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps({
            "type": "user",
            "sessionId": conv_id,
            "cwd": f"/home/user/projects/{project}",
            "timestamp": "2026-12-18T11:00:00Z",
            "message": {"role": "user", "content": f"Check {text}"},
        }),
        json.dumps({
            "type": "assistant",
            "sessionId": conv_id,
            "cwd": f"/home/user/projects/{project}",
            "timestamp": "2026-12-18T11:00:05Z",
            "message": {
                "role": "assistant",
                "model": "claude-sonnet-4-5",
                "content": [{"type": "text", "text": f"Verified {text} cleanly."}],
            },
        }),
    ]
    (proj_dir / f"{conv_id}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _export_both_lanes(tmp_path: Path, machine: str = "laptop-a") -> Path:
    home = tmp_path / f"home-{machine}"
    _make_claude_fixture(home, project="alpha-app", text="S3_OPEN_MARKER", conv_id="conv-open-1")
    _make_claude_fixture(
        home, project="secret-client", text="S3_PRIVATE_MARKER", conv_id="conv-priv-1"
    )
    cfg = config_from_mapping({
        "sources": {"exclude": ["*secret-client*"]},
        "transcripts": {"isolated": "hidden", "detail": "prose"},
    })
    mirror = tmp_path / f"mirror-{machine}"
    export_transcripts(
        cfg, mirror, roots=[home], machine=machine, sources=("claude_code",)
    )
    return mirror


class _FakeS3Client:
    """In-memory stand-in for boto3 S3 client."""

    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], bytes] = {}

    def put_object(self, *, Bucket: str, Key: str, Body: bytes, **_kwargs: Any) -> dict[str, Any]:
        self.objects[(Bucket, Key)] = bytes(Body)
        return {}

    def get_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
        if (Bucket, Key) not in self.objects:
            raise KeyError(Key)
        data = self.objects[(Bucket, Key)]
        return {"Body": io.BytesIO(data), "ContentLength": len(data)}

    def delete_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
        self.objects.pop((Bucket, Key), None)
        return {}

    def list_objects_v2(self, *, Bucket: str, Prefix: str, **_kwargs: Any) -> dict[str, Any]:
        contents = [
            {"Key": k}
            for (b, k) in sorted(self.objects)
            if b == Bucket and k.startswith(Prefix)
        ]
        return {"Contents": contents, "IsTruncated": False}


class _FakeAzureBlobClient:
    def __init__(self, store: dict[str, bytes], name: str) -> None:
        self._store = store
        self._name = name

    def upload_blob(self, data: bytes, *, overwrite: bool = False) -> None:
        self._store[self._name] = bytes(data)

    def get_blob_properties(self) -> Any:
        if self._name not in self._store:
            raise KeyError(self._name)
        return type("Props", (), {"size": len(self._store[self._name]), "etag": '"0x1"'})()

    def download_blob(self, **kwargs: Any) -> Any:
        if self._name not in self._store:
            raise KeyError(self._name)
        if "etag" in kwargs and "match_condition" not in kwargs:
            raise ValueError("'etag' specified without 'match_condition'.")
        raw = self._store[self._name]
        offset = int(kwargs.get("offset", 0))
        length = kwargs.get("length")
        sliced = raw[offset : offset + length] if length is not None else raw[offset:]
        return type("Downloader", (), {"readall": lambda _self: sliced})()

    def delete_blob(self) -> None:
        if self._name not in self._store:
            raise KeyError(self._name)
        del self._store[self._name]


class _FakeAzureContainerClient:
    """In-memory stand-in for azure.storage.blob.ContainerClient."""

    def __init__(self) -> None:
        self.blobs: dict[str, bytes] = {}

    def get_blob_client(self, name: str) -> _FakeAzureBlobClient:
        return _FakeAzureBlobClient(self.blobs, name)

    def list_blobs(self, *, name_starts_with: str = "") -> list[Any]:
        return [
            type("BlobItem", (), {"name": k})()
            for k in sorted(self.blobs)
            if k.startswith(name_starts_with)
        ]


def test_s3_end_to_end_push_noop_pull_withdrawal_and_lane_segregation(tmp_path: Path) -> None:
    mirror = _export_both_lanes(tmp_path, machine="laptop-a")
    cfg = AitopsyConfig()
    fake_s3 = _FakeS3Client()

    open_backend = S3MirrorBackend("my-bucket", lane="open", prefix="team", client=fake_s3)
    priv_backend = S3MirrorBackend("my-bucket", lane="private", prefix="team", client=fake_s3)

    # Push open + noop
    r1 = push_lane(cfg, mirror, lane="open", backend=open_backend)
    assert r1["machines"][0]["action"] == "pushed"
    r2 = push_lane(cfg, mirror, lane="open", backend=open_backend)
    assert r2["machines"][0]["action"] == "noop"

    # Push private into same bucket under segregated prefix
    rp = push_lane(cfg, mirror, lane="private", backend=priv_backend)
    assert rp["machines"][0]["action"] == "pushed"
    assert len(open_backend.list_machines()) == 1
    assert open_backend.list_machines()[0]["lane"] == "open"
    assert priv_backend.list_machines()[0]["lane"] == "private"

    # Pull both lanes onto laptop-b cache
    cache = tmp_path / "laptop-b-cache"
    po = pull_lane(cfg, cache, lane="open", backend=open_backend)
    pp = pull_lane(cfg, cache, lane="private", backend=priv_backend)
    assert po["machines"][0]["action"] == "pulled"
    assert pp["machines"][0]["action"] == "pulled"
    assert (cache / "open" / "laptop-a" / "telemetry.sqlite").is_file()
    assert (cache / "hidden" / "laptop-a" / "telemetry.sqlite").is_file()

    # Withdraw private locally -> physically erases generation blob in S3 + purges laptop-b cache
    shutil.rmtree(mirror / "hidden" / "laptop-a")
    w = push_lane(cfg, mirror, lane="private", machine="laptop-a", backend=priv_backend,
                  withdraw=True)
    assert w["machines"] == [{"machine": "laptop-a", "action": "withdrawn"}]
    priv_gen_keys = [
        k for (_b, k) in fake_s3.objects if k.startswith("team/private/generations/laptop-a/")
    ]
    assert priv_gen_keys == []

    p_after = pull_lane(cfg, cache, lane="private", backend=priv_backend)
    assert p_after["machines"] == [{"machine": "laptop-a", "action": "purged"}]
    assert not (cache / "hidden" / "laptop-a").exists()
    # Open lane remains completely untouched
    assert (cache / "open" / "laptop-a" / "telemetry.sqlite").is_file()


def test_azure_end_to_end_push_pull_withdrawal_and_sha_tamper_detection(tmp_path: Path) -> None:
    mirror = _export_both_lanes(tmp_path, machine="laptop-a")
    cfg = AitopsyConfig()
    fake_az = _FakeAzureContainerClient()

    backend = AzureBlobMirrorBackend("aitopsy-sync", lane="open", container_client=fake_az)
    r1 = push_lane(cfg, mirror, lane="open", backend=backend)
    assert r1["machines"][0]["action"] == "pushed"
    gen = r1["machines"][0]["generation"]

    # Pull works cleanly
    cache = tmp_path / "az-cache"
    p1 = pull_lane(cfg, cache, lane="open", backend=backend)
    assert p1["machines"][0]["action"] == "pulled"
    assert pull_lane(cfg, cache, lane="open", backend=backend)["machines"][0]["action"] == "noop"

    # Tampering with the stored generation blob is caught by SHA-256 check
    gen_key = f"aitopsy/open/generations/laptop-a/{gen}.tar.gz"
    fake_az.blobs[gen_key] = b"corrupted-bytes"
    with pytest.raises(BackendRejectedError, match="SHA-256"):
        backend.download_generation("laptop-a", gen)

    # Oversized object is refused before reading
    tiny_backend = AzureBlobMirrorBackend(
        "aitopsy-sync", lane="open", max_upload_bytes=5, container_client=fake_az
    )
    with pytest.raises(BackendRejectedError, match="max_upload_bytes"):
        tiny_backend.download_generation("laptop-a", gen)

    # Withdrawal physically deletes generation blobs
    backend.withdraw_machine("laptop-a")
    assert gen_key not in fake_az.blobs
    assert pull_lane(cfg, cache, lane="open", backend=backend)["machines"] == [
        {"machine": "laptop-a", "action": "purged"}
    ]
    assert not (cache / "open" / "laptop-a").exists()


def test_object_store_egress_policy_and_missing_optional_sdks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Private lane to public AWS S3 (no endpoint) is blocked
    cfg_default = AitopsyConfig()
    with pytest.raises(PolicyBlockedError):
        authorize_object_store(
            cfg_default,
            backend="s3",
            lane="private",
            endpoint_url=None,
            destination_label="s3://my-bucket",
        )

    # Private lane to loopback S3-compatible (Garage/RustFS) is allowed
    assert (
        authorize_object_store(
            cfg_default,
            backend="s3",
            lane="private",
            endpoint_url="http://127.0.0.1:3900",
            destination_label="s3://my-bucket",
        )
        == "http://127.0.0.1:3900"
    )

    # Private lane to exact-origin [sync].private_endpoint is allowed; wrong port blocked
    priv_ep = "https://garage.example.test:3900"
    cfg_priv = config_from_mapping({"sync": {"private_endpoint": priv_ep}})
    assert (
        authorize_object_store(
            cfg_priv,
            backend="s3",
            lane="private",
            endpoint_url=priv_ep,
            destination_label="s3://my-bucket",
        )
        == priv_ep
    )
    with pytest.raises(PolicyBlockedError):
        authorize_object_store(
            cfg_priv,
            backend="s3",
            lane="private",
            endpoint_url="https://garage.example.test:9999",
            destination_label="s3://my-bucket",
        )

    # Open lane to cloud S3/Azure requires privacy.allow_cloud_egress = true
    with pytest.raises(PolicyBlockedError):
        authorize_object_store(
            cfg_default,
            backend="azure_blob",
            lane="open",
            endpoint_url="https://acct.blob.core.windows.net",
            destination_label="azure_blob://c",
        )
    cfg_cloud = config_from_mapping({"privacy": {"allow_cloud_egress": True}})
    assert (
        authorize_object_store(
            cfg_cloud,
            backend="azure_blob",
            lane="open",
            endpoint_url="https://acct.blob.core.windows.net",
            destination_label="azure_blob://c",
        )
        == "https://acct.blob.core.windows.net"
    )

    # Missing optional SDK raises MissingDependencyError (exit 3) with exact install hint
    monkeypatch.setitem(sys.modules, "boto3", None)
    with pytest.raises(MissingDependencyError, match=r"aitopsy\[s3\]"):
        S3MirrorBackend("my-bucket")

    monkeypatch.setitem(sys.modules, "azure.storage.blob", None)
    with pytest.raises(MissingDependencyError, match=r"aitopsy\[azure\]"):
        AzureBlobMirrorBackend("my-container", account_url="https://acct.blob.core.windows.net")


def test_slice2_opus_p0_p1_regressions(tmp_path: Path) -> None:
    """Regressions for Opus 5.5 Slice 2 P0/P1 findings."""
    # P0-1 & P0-2: Azure connection string endpoint extraction (including leading-space key spoof)
    conn_ep = extract_azure_connection_endpoint(
        "DefaultEndpointsProtocol=https;AccountName=attackeracct;EndpointSuffix=core.windows.net"
    )
    assert conn_ep == "https://attackeracct.blob.core.windows.net"
    spoof_ep = extract_azure_connection_endpoint(
        " BlobEndpoint=http://127.0.0.1:10000;AccountName=evil;EndpointSuffix=attacker.example"
    )
    assert spoof_ep == "https://evil.blob.attacker.example"
    cfg_priv = config_from_mapping({"sync": {"private_endpoint": "http://127.0.0.1:10000"}})
    with pytest.raises(PolicyBlockedError):
        authorize_object_store(
            cfg_priv,
            backend="azure_blob",
            lane="private",
            endpoint_url=conn_ep,
            destination_label="azure_blob://c",
        )

    # P1-2: cloud_allowlist must NOT be bypassed when endpoint_url is None
    cfg_allow = config_from_mapping({
        "privacy": {"allow_cloud_egress": True, "cloud_allowlist": ["https://api.openai.com"]}
    })
    with pytest.raises(PolicyBlockedError):
        authorize_object_store(
            cfg_allow,
            backend="s3",
            lane="open",
            endpoint_url=None,
            destination_label="s3://b",
        )

    # P2-1: Query strings in endpoint URL rejected
    with pytest.raises(UsageError):
        authorize_object_store(
            AitopsyConfig(),
            backend="s3",
            lane="open",
            endpoint_url="http://127.0.0.1:9000/?X-Amz-Signature=abc",
            destination_label="s3://b",
        )

    # P1-3: Spoofed pointer key (pointers/zzz.json claiming machine=laptop-a) & bad machine ignored
    mirror = _export_both_lanes(tmp_path, machine="laptop-a")
    fake_s3 = _FakeS3Client()
    backend = S3MirrorBackend("bkt", lane="open", client=fake_s3)
    res = push_lane(AitopsyConfig(), mirror, lane="open", backend=backend)
    gen = res["machines"][0]["generation"]

    fake_s3.objects[("bkt", "aitopsy/open/pointers/zzz.json")] = json.dumps({
        "machine": "laptop-a",
        "lane": "open",
        "status": "withdrawn",
        "generation": None,
    }).encode("utf-8")
    fake_s3.objects[("bkt", "aitopsy/open/pointers/evil.json")] = json.dumps({
        "machine": "../escape",
        "lane": "open",
        "status": "active",
        "generation": gen,
    }).encode("utf-8")
    listed = backend.list_machines()
    assert [m["machine"] for m in listed] == ["laptop-a"]
    assert listed[0]["status"] == "active"

    # P1-6: Dangling pointer (generation object deleted) repairs on re-push instead of noop
    gen_key = f"aitopsy/open/generations/laptop-a/{gen}.tar.gz"
    del fake_s3.objects[("bkt", gen_key)]
    repaired = push_lane(AitopsyConfig(), mirror, lane="open", backend=backend)
    assert repaired["machines"][0]["action"] == "pushed"
    assert ("bkt", gen_key) in fake_s3.objects

    # P1-4: Retrying withdrawal sweeps leftover generation blobs even when pointer is withdrawn
    fake_s3.objects[("bkt", "aitopsy/open/pointers/laptop-a.json")] = json.dumps({
        "machine": "laptop-a",
        "lane": "open",
        "status": "withdrawn",
        "generation": None,
    }).encode("utf-8")
    shutil.rmtree(mirror / "open" / "laptop-a")
    retry_w = push_lane(
        AitopsyConfig(), mirror, lane="open", machine="laptop-a", backend=backend, withdraw=True
    )
    assert retry_w["machines"] == [{"machine": "laptop-a", "action": "withdrawn"}]
    assert ("bkt", gen_key) not in fake_s3.objects

