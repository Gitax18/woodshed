import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.separators import OTHER
from app.separators.fake import FakeSamBackend
from app.separators.remote import RemoteSamBackend, pack_npz, unpack_npz
from app.separators.sam_audio import SamAudioSeparator
from gpu_service.server import create_app

TOKEN = "test-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}


@pytest.fixture
def client():
    return TestClient(create_app(FakeSamBackend(), token=TOKEN))


def body(seconds=1.0, sr=48000):
    audio = np.random.default_rng(0).standard_normal(int(seconds * sr)).astype(np.float32) * 0.1
    return audio, pack_npz(audio=audio, sample_rate=np.int32(sr))


def test_auth_is_required(client):
    assert client.get("/health").status_code == 401
    assert client.get("/health", headers={"Authorization": "Bearer wrong"}).status_code == 401
    health = client.get("/health", headers=AUTH).json()
    assert health["status"] == "ok" and health["sample_rate"] == 48000


def test_separate_roundtrip(client):
    audio, payload = body()
    resp = client.post("/separate", params={"description": "ukulele"}, content=payload, headers=AUTH)
    assert resp.status_code == 200
    out = unpack_npz(resp.content)
    np.testing.assert_allclose(out["target"] + out["residual"], audio, atol=1e-5)


@pytest.mark.parametrize("case,status", [("garbage", 400), ("wrong_rate", 422), ("too_long", 422), ("nan", 422)])
def test_separate_rejects_bad_input(client, case, status):
    if case == "garbage":
        payload = b"not an npz"
    elif case == "wrong_rate":
        payload = body(sr=44100)[1]
    elif case == "too_long":
        payload = pack_npz(audio=np.zeros(48000 * 121, np.float32), sample_rate=np.int32(48000))
    else:
        payload = pack_npz(audio=np.array([0.0, np.nan], np.float32), sample_rate=np.int32(48000))
    resp = client.post("/separate", params={"description": "ukulele"}, content=payload, headers=AUTH)
    assert resp.status_code == status


def test_remote_backend_through_service(client, mix):
    backend = RemoteSamBackend("http://testserver", token=TOKEN, client=client, retries=0)
    sep = SamAudioSeparator("sam", backend=backend, prompts={"ukulele": "ukulele"}, chunk_s=2.0, overlap_s=0.5)
    out = sep.separate(mix, {"ukulele"})
    np.testing.assert_allclose(out["ukulele"] + out[OTHER], mix, atol=1e-5)
    assert backend.info()["remote_model"]["backend"] == "fake"


def test_remote_backend_reports_auth_failure(client):
    backend = RemoteSamBackend("http://testserver", token="wrong", client=client, retries=0)
    with pytest.raises(Exception, match="401"):
        backend.load()
