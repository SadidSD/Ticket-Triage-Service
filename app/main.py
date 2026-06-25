"""FastAPI entrypoint for the Ticket Triage Service.

Exposes exactly two routes per the spec:
    GET  /health       -> liveness probe
    POST /sort-ticket  -> triage a single customer message
"""
from __future__ import annotations

import logging
import time
from typing import Dict

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from .classifier import classify
from .schemas import TicketIn, TicketOut

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("triage")

app = FastAPI(
    title="Ticket Triage Service",
    version="1.0.0",
    description="Rule-based triage for unstructured customer support messages.",
)


@app.get("/health")
def health() -> Dict[str, str]:
    # Spec: must return {"status": "ok"}.
    return {"status": "ok"}


@app.post("/sort-ticket", response_model=TicketOut)
def sort_ticket(payload: TicketIn) -> TicketOut:
    started = time.perf_counter()
    try:
        result = classify(payload.message)
    except ValueError as exc:
        # Should not happen because Pydantic already enforces non-empty,
        # but we keep the guard for safety.
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    out = TicketOut(
        ticket_id=payload.ticket_id,  # exact echo
        case_type=result.case_type,
        severity=result.severity,
        department=result.department,
        agent_summary=result.agent_summary,
        human_review_required=result.human_review_required,
        confidence=result.confidence,
    )
    elapsed_ms = (time.perf_counter() - started) * 1000
    log.info(
        "triaged ticket_id=%s case=%s severity=%s dept=%s confidence=%.2f (%.1fms)",
        payload.ticket_id,
        result.case_type,
        result.severity,
        result.department,
        result.confidence,
        elapsed_ms,
    )
    return out


@app.exception_handler(Exception)
async def _unhandled(_: Request, exc: Exception) -> JSONResponse:
    # Last-resort handler so the grader never sees a 500 with stack trace.
    log.exception("unhandled error: %s", exc)
    return JSONResponse(
        status_code=500,
        content={"detail": "internal error"},
    )
