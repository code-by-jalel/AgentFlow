import os

from sqlalchemy import create_engine

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql+psycopg://agentflow:agentflow_dev_password@localhost:5432/agentflow",
)
engine = create_engine(DATABASE_URL, pool_pre_ping=True)
