"""GET /api/jobs/{id}/events: job progress as Server-Sent Events (EventSource in the browser).

The worker is another process, so this polls the job row (every `poll_s`, 0.5 s) and sends what changed:

    event: progress   data: {"status": "running", "stage": "guitar", "progress": 0.42}
    event: done       data: <the job, as GET /api/jobs/{id} returns it>
    event: error      data: {"message": "..."}
    event: cancelled  data: {}

The stream ends after done/error/cancelled. A `: ping` comment every `ping_s` (15 s) keeps proxies from
closing an idle connection while a job waits in the queue.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse
from starlette.concurrency import run_in_threadpool

from .common import get_job, job_view, settings_of, store_of

router = APIRouter()


def sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, separators=(',', ':'))}\n\n"


@router.get("/api/jobs/{job_id}/events")
def job_events(request: Request, job_id: str) -> StreamingResponse:
    get_job(request, job_id)  # 404 before the stream starts
    settings, store = settings_of(request), store_of(request)

    async def stream() -> AsyncIterator[str]:
        last: tuple[Any, ...] | None = None
        last_sent = time.monotonic()
        yield "retry: 2000\n\n"
        while True:
            job = await run_in_threadpool(store.get, job_id)
            if job is None:
                yield sse("error", {"message": "The job was deleted."})
                return
            status = job["status"]
            if status == "done":
                yield sse("done", job_view(job, settings))
                return
            if status == "error":
                yield sse("error", {"message": job["error"] or "The job failed."})
                return
            if status == "cancelled":
                yield sse("cancelled", {})
                return
            snapshot = (status, job["stage"], round(job["progress"], 3))
            if snapshot != last:
                last = snapshot
                last_sent = time.monotonic()
                yield sse("progress", {"status": status, "stage": job["stage"], "progress": snapshot[2]})
            elif time.monotonic() - last_sent >= settings.ping_s:
                last_sent = time.monotonic()
                yield ": ping\n\n"
            if await request.is_disconnected():
                return
            await asyncio.sleep(settings.poll_s)

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
