"""API REST du POC : expose l'assistant RAG aux equipes produit et marketing.

Endpoints : /ask (question -> reponse augmentee), /rebuild (reconstruction de
l'index), /health (etat du service), /metadata (description de l'index).
Documentation interactive : /docs (Swagger UI).
"""

from __future__ import annotations

import json
import logging
import os
import threading
from contextlib import asynccontextmanager
from typing import Any, Callable

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, RedirectResponse

from api.schemas import (
    AskRequest,
    AskResponse,
    ErrorResponse,
    HealthResponse,
    RebuildRequest,
    RebuildResponse,
)
from src import config
from src.rag.chain import InvalidQuestionError

logger = logging.getLogger("api")


def default_assistant_loader():
    from src.rag.chain import build_assistant

    return build_assistant(config.get_settings(), config.INDEX_DIR, config.INDEX_NAME)


def default_rebuild(refresh_data: bool) -> dict[str, Any]:
    from scripts.run_pipeline import run_pipeline

    return run_pipeline(skip_fetch=not refresh_data)


def read_index_metadata() -> dict[str, Any]:
    if not config.INDEX_METADATA_PATH.exists():
        return {}
    return json.loads(config.INDEX_METADATA_PATH.read_text(encoding="utf-8"))


def create_app(
    assistant_loader: Callable[[], Any] = default_assistant_loader,
    rebuild_fn: Callable[[bool], dict[str, Any]] = default_rebuild,
    metadata_reader: Callable[[], dict[str, Any]] = read_index_metadata,
) -> FastAPI:
    rebuild_lock = threading.Lock()

    def load_assistant(app: FastAPI) -> None:
        try:
            app.state.assistant = assistant_loader()
            app.state.load_error = None
        except Exception as exc:  # le service demarre quand meme pour permettre /rebuild
            logger.warning("Assistant non charge : %s", exc)
            app.state.assistant = None
            app.state.load_error = str(exc)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        load_assistant(app)
        yield

    app = FastAPI(
        title="Puls-Events - Assistant RAG",
        version="1.0.0",
        description=(
            "POC d'assistant de recommandation d'événements culturels (Paris) "
            "basé sur Open Agenda, FAISS, LangChain et Mistral."
        ),
        lifespan=lifespan,
    )

    def get_assistant(request: Request):
        assistant = getattr(request.app.state, "assistant", None)
        if assistant is None:
            detail = getattr(request.app.state, "load_error", None) or "Index non chargé"
            raise HTTPException(status_code=503, detail=f"Assistant indisponible : {detail}")
        return assistant

    def check_admin_token(x_admin_token: str | None = Header(default=None)) -> None:
        expected = os.getenv("ADMIN_TOKEN")
        # Sans ADMIN_TOKEN configure (usage local), /rebuild reste ouvert.
        if expected and x_admin_token != expected:
            raise HTTPException(status_code=401, detail="Jeton d'administration invalide")

    @app.get("/", include_in_schema=False)
    def root():
        return RedirectResponse(url="/docs")

    @app.get("/health", response_model=HealthResponse, tags=["service"])
    def health(request: Request):
        loaded = getattr(request.app.state, "assistant", None) is not None
        return HealthResponse(
            status="ok" if loaded else "degraded",
            index_loaded=loaded,
            detail=None if loaded else getattr(request.app.state, "load_error", None),
        )

    @app.get("/metadata", tags=["service"])
    def metadata(request: Request):
        settings = config.get_settings()
        return {
            "index": metadata_reader(),
            "index_loaded": getattr(request.app.state, "assistant", None) is not None,
            "llm_model": settings.llm_model,
            "embedding_model": settings.embed_model,
            "retriever_top_k": settings.top_k,
            "city": settings.city,
            "agenda_uid": settings.agenda_uid,
        }

    @app.post(
        "/ask",
        response_model=AskResponse,
        tags=["rag"],
        responses={422: {"model": ErrorResponse}, 502: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
    )
    def ask(payload: AskRequest, assistant=Depends(get_assistant)):
        try:
            result = assistant.ask(payload.question, top_k=payload.top_k)
        except InvalidQuestionError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Erreur pendant la generation")
            raise HTTPException(status_code=502, detail=f"Erreur du service de génération : {exc}") from exc
        return AskResponse(**{k: result[k] for k in ("question", "answer", "sources", "model", "latency_ms")})

    @app.post(
        "/rebuild",
        response_model=RebuildResponse,
        tags=["rag"],
        dependencies=[Depends(check_admin_token)],
        responses={401: {"model": ErrorResponse}, 409: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
    )
    def rebuild(request: Request, payload: RebuildRequest | None = None):
        payload = payload or RebuildRequest()
        if not rebuild_lock.acquire(blocking=False):
            raise HTTPException(status_code=409, detail="Une reconstruction est déjà en cours")
        try:
            index_info = rebuild_fn(payload.refresh_data)
            load_assistant(request.app)
        except Exception as exc:
            logger.exception("Echec de la reconstruction")
            raise HTTPException(status_code=500, detail=f"Échec de la reconstruction : {exc}") from exc
        finally:
            rebuild_lock.release()
        return RebuildResponse(status="rebuilt", index=index_info)

    @app.exception_handler(ValueError)
    async def value_error_handler(_request: Request, exc: ValueError):
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    return app


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
app = create_app()
