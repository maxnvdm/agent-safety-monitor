"""FastAPI app serving session + result data to the Vue frontend."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routes import cost, results, sessions, updates

app = FastAPI(title="Coding Agent Safety Monitor")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:4173", "http://localhost:8070"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(sessions.router, prefix="/sessions", tags=["sessions"])
app.include_router(results.router, prefix="/results", tags=["results"])
app.include_router(cost.router, prefix="/cost", tags=["cost"])
app.include_router(updates.router, prefix="/updates", tags=["updates"])


@app.get("/healthz")
async def healthz() -> dict[str, bool]:
    return {"ok": True}
