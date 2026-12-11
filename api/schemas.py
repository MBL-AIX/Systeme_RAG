"""Schemas Pydantic des requetes et reponses de l'API (visibles dans Swagger)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, field_validator


class AskRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=3,
        max_length=500,
        description="Question de l'utilisateur en langage naturel.",
        examples=["Quels concerts de jazz à Paris cette semaine ?"],
    )
    top_k: int = Field(5, ge=1, le=10, description="Nombre maximal d'événements utilisés comme contexte.")

    @field_validator("question")
    @classmethod
    def question_not_blank(cls, value: str) -> str:
        value = value.strip()
        if len(value) < 3:
            raise ValueError("La question doit contenir au moins 3 caractères non vides.")
        return value


class Source(BaseModel):
    uid: str | None = None
    title: str | None = None
    date_range: str | None = None
    location: str | None = None
    city: str | None = None
    url: str | None = None
    score: float = Field(..., description="Score de pertinence issu de la fusion FAISS + BM25 (plus grand = plus pertinent).")


class AskResponse(BaseModel):
    question: str
    answer: str
    sources: list[Source]
    model: str
    latency_ms: int


class RebuildRequest(BaseModel):
    refresh_data: bool = Field(
        False,
        description="Si vrai, recharge d'abord les événements depuis Open Agenda avant de reconstruire l'index.",
    )


class RebuildResponse(BaseModel):
    status: str
    index: dict[str, Any]


class HealthResponse(BaseModel):
    status: str
    index_loaded: bool
    detail: str | None = None


class ErrorResponse(BaseModel):
    detail: str
