"""Client for the SAM Audio GPU service (backend/gpu_service). Also defines the wire format.

Wire format: request and response bodies are uncompressed .npz (float32 arrays, no pickles).
  POST /separate?description=...&reranking_candidates=1&predict_spans=false
       body: npz{audio: (N,) float32 @ sample_rate, sample_rate: ()}
       -> npz{target: (N',), residual: (N',), sample_rate: ()}
  GET  /health -> {"status": "ok", "sample_rate": 48000, "model": {...}}
Auth: `Authorization: Bearer <GPU_SERVICE_TOKEN>` when the service has a token set.
"""

from __future__ import annotations

import io
import time
from typing import Any

import httpx
import numpy as np

NPZ_MEDIA_TYPE = "application/x-npz"


def pack_npz(**arrays: Any) -> bytes:
    buf = io.BytesIO()
    np.savez(buf, **{k: np.asarray(v) for k, v in arrays.items()})
    return buf.getvalue()


def unpack_npz(data: bytes) -> dict[str, np.ndarray]:
    with np.load(io.BytesIO(data), allow_pickle=False) as npz:
        return {k: npz[k] for k in npz.files}


class RemoteSamBackend:
    def __init__(self, url: str, token: str = "", *, timeout_s: float = 900.0, retries: int = 3,
                 client: httpx.Client | None = None):
        self.url = url.rstrip("/")
        self.token = token
        self.retries = retries
        self.sample_rate = 48_000
        self._client = client or httpx.Client(timeout=httpx.Timeout(timeout_s, connect=30.0))
        self._remote_info: dict[str, Any] = {}

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.token}"} if self.token else {}

    def info(self) -> dict[str, Any]:
        return {"backend": "remote", "url": self.url, **self._remote_info}

    def _request(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        last: Exception | None = None
        for attempt in range(self.retries + 1):
            try:
                resp = self._client.request(method, self.url + path, headers=self._headers(), **kwargs)
                if resp.status_code < 500:
                    resp.raise_for_status()
                    return resp
                last = httpx.HTTPStatusError(f"{resp.status_code}: {resp.text[:200]}", request=resp.request,
                                             response=resp)
            except (httpx.TransportError, httpx.TimeoutException) as err:
                last = err
            if attempt < self.retries:
                time.sleep(min(2 ** attempt, 20))  # cold starts on scale-to-zero GPUs can take a while
        raise RuntimeError(f"SAM GPU service {self.url}{path} failed after {self.retries + 1} attempts: {last}")

    def load(self) -> None:
        health = self._request("GET", "/health").json()
        self.sample_rate = int(health.get("sample_rate", 48_000))
        self._remote_info = {"remote_model": health.get("model", {})}

    def unload(self) -> None:
        pass

    def separate(self, mono: np.ndarray, description: str, *, reranking_candidates: int = 1,
                 predict_spans: bool = False) -> tuple[np.ndarray, np.ndarray]:
        body = pack_npz(audio=np.asarray(mono, dtype=np.float32), sample_rate=np.int32(self.sample_rate))
        resp = self._request(
            "POST", "/separate", content=body,
            params={"description": description, "reranking_candidates": reranking_candidates,
                    "predict_spans": str(predict_spans).lower()},
        )
        out = unpack_npz(resp.content)
        return out["target"].astype(np.float32), out["residual"].astype(np.float32)
