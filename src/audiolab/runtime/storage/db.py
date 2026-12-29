"""The only path component accepted by the run, model and job stores is a simple id."""

import re
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path


def identifier(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[\w-][\w.-]{0,127}", value):
        raise ValueError("Expected an identifier, not a path")
    return value


@contextmanager
def connect(home: Path, *, write=False):
    with closing(sqlite3.connect(home / "registry.sqlite3", timeout=15)) as db, db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        if write:
            db.execute("BEGIN IMMEDIATE")
        yield db


def initialize(home: Path):
    home.mkdir(parents=True, exist_ok=True)
    with connect(home) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.executescript("""
            BEGIN IMMEDIATE;
            CREATE TABLE IF NOT EXISTS models (
                id TEXT PRIMARY KEY, run TEXT NOT NULL, epoch INTEGER NOT NULL,
                sha256 TEXT NOT NULL, summary TEXT NOT NULL, created TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'draft' CHECK(status IN ('draft','published','archived')),
                is_default INTEGER NOT NULL DEFAULT 0 CHECK(is_default IN (0,1)),
                CHECK (NOT is_default OR status='published'), UNIQUE(run, epoch)
            );
            CREATE UNIQUE INDEX IF NOT EXISTS one_default ON models(is_default) WHERE is_default=1;
            CREATE TABLE IF NOT EXISTS releases(
                sequence INTEGER PRIMARY KEY, model_id TEXT NOT NULL REFERENCES models(id),
                action TEXT NOT NULL, at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS jobs(
                id TEXT PRIMARY KEY, model_id TEXT NOT NULL REFERENCES models(id),
                filename TEXT NOT NULL, audio_sha256 TEXT NOT NULL, bpm REAL NOT NULL,
                created_at TEXT NOT NULL, duration REAL NOT NULL, note_count INTEGER,
                status TEXT NOT NULL CHECK(status IN ('queued','running','completed','failed')),
                progress REAL NOT NULL, error TEXT, difficulty REAL
            );
        """)
        # Hold the write lock across inspection and migration when servers start together.
        if not any(row["name"] == "difficulty" for row in db.execute("PRAGMA table_info(jobs)")):
            db.execute("ALTER TABLE jobs ADD COLUMN difficulty REAL")
