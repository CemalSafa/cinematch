"""Database connection helpers shared by the ETL, the training pipeline and the app."""
import os
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

import psycopg
from dotenv import load_dotenv
from sqlalchemy import create_engine

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DSN = os.getenv("DATABASE_URL", "postgresql://cinematch:cinematch@localhost:5432/cinematch")


@contextmanager
def connect():
    """Open a psycopg connection; commit on success, roll back on error."""
    conn = psycopg.connect(DSN)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


@lru_cache(maxsize=1)
def engine():
    """A single SQLAlchemy engine, used by pandas.read_sql."""
    url = DSN.replace("postgresql://", "postgresql+psycopg://", 1)
    return create_engine(url)
