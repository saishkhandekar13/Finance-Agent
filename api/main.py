from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api.config import API_TITLE, API_VERSION, FRONTEND_ORIGINS
from api.errors import PublicAPIError
from api.middleware.limits import RateLimitMiddleware, RequestLimitMiddleware
from api.routers import agents, health, jobs, rag
from api.services.history_service import initialize_history_tables

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI):
    logger.info("CORS allowed origins: %s", FRONTEND_ORIGINS)
    try:
        initialize_history_tables()
    except Exception:
        logger.exception("Could not initialize run history tables.")
    yield


app = FastAPI(title=API_TITLE, version=API_VERSION, lifespan=lifespan)
app.add_middleware(RequestLimitMiddleware)
app.add_middleware(RateLimitMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=FRONTEND_ORIGINS,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router, prefix="/api")
app.include_router(agents.router, prefix="/api")
app.include_router(rag.router, prefix="/api")
app.include_router(jobs.router, prefix="/api")


@app.exception_handler(PublicAPIError)
async def public_error_handler(_: Request, exc: PublicAPIError):
    return JSONResponse(
        status_code=exc.status_code,
        content={"detail": exc.message},
    )


@app.exception_handler(RequestValidationError)
async def validation_error_handler(_: Request, __: RequestValidationError):
    return JSONResponse(
        status_code=422,
        content={"detail": "Please check the submitted information and try again."},
    )


@app.exception_handler(Exception)
async def unexpected_error_handler(_: Request, exc: Exception):
    logger.exception("Unhandled API error.", exc_info=exc)
    return JSONResponse(
        status_code=500,
        content={"detail": "The request could not be completed. Please try again."},
    )
