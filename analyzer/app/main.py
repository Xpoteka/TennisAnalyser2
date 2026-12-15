"""Analyzer HTTP service. Pipeline stages arrive in later phases."""

from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="Tennis Analyser – analyzer")


class Health(BaseModel):
    status: Literal["UP"]
    service: Literal["analyzer"]


@app.get("/health")
def health() -> Health:
    return Health(status="UP", service="analyzer")
