import logging
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.v1 import advisor, architectures, auth, predictions, projects, requirements, simulations, what_if, recommendations, explainability, simulation, experiments
from app.core.config import get_settings
from app.core.logging import configure_logging
from app.core.security import hash_password
from app.db.base import Base
from app.db.models import User
from app.db.session import get_engine

log = logging.getLogger("adip.api")


def seed_admin(settings) -> None:
    if not (settings.admin_email and settings.admin_password):
        return
    email = settings.admin_email.lower()
    with Session(get_engine()) as db:
        if db.scalar(select(User).where(User.email == email)) is None:
            db.add(User(email=email, password_hash=hash_password(settings.admin_password), role="admin"))
            db.commit()
            log.info("created admin user %s", email)


@asynccontextmanager
async def lifespan(_: FastAPI):
    settings = get_settings()
    if settings.auto_create_tables:
        Base.metadata.create_all(get_engine())
    seed_admin(settings)
    yield


def create_app() -> FastAPI:
    configure_logging()
    settings = get_settings()
    # Interactive docs are handy in development but are not exposed in production.
    docs = None if settings.env == "prod" else "/docs"
    app = FastAPI(title="ADIP API", version="0.1.0", lifespan=lifespan, docs_url=docs, redoc_url=None, openapi_url=None if docs is None else "/openapi.json")

    app.add_middleware(
        CORSMiddleware, allow_origins=settings.cors_origins, allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"], allow_headers=["Authorization", "Content-Type"],
    )

    @app.middleware("http")
    async def guard(request: Request, call_next):
        request.state.request_id = request.headers.get("x-request-id", "")[:64] or uuid.uuid4().hex
        length = request.headers.get("content-length")
        if length and length.isdigit() and int(length) > settings.max_body_bytes:
            response = JSONResponse({"detail": "Request body too large"}, status_code=413)
        else:
            response = await call_next(request)
        response.headers["X-Request-ID"] = request.state.request_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.exception_handler(Exception)
    async def unexpected(request: Request, exc: Exception):
        # Log the details server-side; never send stack traces or internals to the client.
        log.exception("unhandled error request_id=%s", getattr(request.state, "request_id", "?"))
        return JSONResponse({"detail": "Internal server error"}, status_code=500)

    @app.get("/health", tags=["meta"])
    def health():
        return {"status": "ok"}

    for r in (auth.router, projects.router, requirements.router, architectures.router, predictions.router, advisor.router, simulations.router, simulation.router, what_if.router, recommendations.router, explainability.router, experiments.router):
        app.include_router(r, prefix="/api/v1")
    return app


app = create_app()
