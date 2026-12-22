"""Pydantic schema for the health check endpoint."""

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Standard service health response payload."""

    status: str = Field(..., examples=["ok"])
    app_name: str = Field(..., examples=["Hybrid ML-NLP and Agentic RAG Research Assistant"])
    version: str = Field(..., examples=["0.1.0"])
    environment: str = Field(..., examples=["development"])
