import logging
from fastapi import FastAPI, HTTPException
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from app.database import engine

logger = logging.getLogger(__name__)
app = FastAPI(
    title="AgentFlow api",
    description="Intelligent Multi-Agent Orchestration Platform",
    version="0.1.0",
)


@app.get("/")
def root():
    return {
        "application": "AgentFlow",
        "version": "0.1.0",
        "message": "Welcome to AgentFlow API",
    }


@app.get("/health")
def health():
    return {"status": "ok", "service": "agentflow-api"}


@app.get("/ready")
def readiness():
    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
        return {
            "status": "ready",
            "databse": "connected",
        }   
    except SQLAlchemyError as exc:
        logger.exception("Readiness check failed: %s", exc.orig or exc)
        raise HTTPException(
            status_code=503, detail={"status": "not ready", "database": "unavailable"}
        )
