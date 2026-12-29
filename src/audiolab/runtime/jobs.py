"""One durable local inference queue. A job pins its model id at submission."""

import fcntl
import json
import shutil
from contextlib import contextmanager
from pathlib import Path
from threading import Event, Thread
from uuid import uuid4

import soundfile as sf

from audiolab.types.charts import to_notes
from audiolab.utils.charts import chart_from_dict, chart_to_dict
from audiolab.utils.constants import AUDIO_EXTENSIONS, MAX_UPLOAD
from audiolab.utils.datasets import validate_difficulty
from audiolab.utils.files import atomic_file, ensure_space, file_hash, write_json
from audiolab.utils.log import get_logger

from .registry import Registry, now, requires_difficulty
from .storage.db import connect, identifier

log = get_logger(__name__)


class Jobs:
    def __init__(self, reg: Registry, device="cpu"):
        self.reg = reg
        self.device = device
        self.root = reg.home / "jobs"
        self.root.mkdir(exist_ok=True)
        self._stop = Event()
        self._wake = Event()

    @contextmanager
    def worker(self):
        """A crash can leave an unfinished job. Re-run only such jobs on restart."""
        with (self.root / "worker.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with connect(self.reg.home, write=True) as db:
                db.execute("UPDATE jobs SET status='queued',progress=0 WHERE status='running'")
            self._stop.clear()
            thread = Thread(target=self._run, daemon=True, name="audiolab-inference")
            thread.start()
            try:
                yield self
            finally:
                self._stop.set()
                self._wake.set()
                thread.join()

    def get(self, key: str):
        with connect(self.reg.home) as db:
            row = db.execute("SELECT * FROM jobs WHERE id=?", (identifier(key),)).fetchone()
        if row is None:
            raise LookupError("Unknown job")
        return dict(row, density=1.0)

    def list(self):
        with connect(self.reg.home) as db:
            return [
                dict(row, density=1.0)
                for row in db.execute("SELECT * FROM jobs ORDER BY created_at DESC")
            ]

    def enqueue(
        self,
        stream,
        filename: str,
        model_id: str | None,
        bpm: float = 120.0,
        *,
        difficulty: float | None = None,
    ):
        if not 30 <= bpm <= 300:
            raise ValueError("Export BPM must be between 30 and 300")
        name = Path(filename.replace(chr(92), "/")).name
        suffix = Path(name).suffix.lower()
        if not name or len(name) > 255 or suffix not in AUDIO_EXTENSIONS:
            raise ValueError("Expected WAV, MP3, OGG or FLAC")
        model = self.reg.get(model_id, published=True)
        if model["stage"] == "planner" or not model["available"]:
            raise ValueError("The requested model is not available for chart generation")
        difficulty = validate_difficulty(difficulty, required=requires_difficulty(model))
        key = uuid4().hex
        folder = self.root / key
        ensure_space(self.root, MAX_UPLOAD)
        folder.mkdir(mode=0o700)
        try:
            audio = folder / ("input" + suffix)
            with atomic_file(audio, exclusive=True) as out:
                while chunk := stream.read(1024**2):
                    if out.tell() + len(chunk) > MAX_UPLOAD:
                        raise ValueError("Audio is larger than 128 MiB")
                    out.write(chunk)
            try:
                info = sf.info(audio)
            except (ValueError, RuntimeError) as exc:
                raise ValueError("Unreadable audio") from exc
            if not (
                0 < info.duration <= 1200
                and 0 < info.channels <= 8
                and 0 < info.samplerate <= 192000
            ):
                raise ValueError("Audio must be non-empty and within 20 min, 8 channels, 192 kHz")
            checksum = file_hash(audio)
            with connect(self.reg.home, write=True) as db:
                db.execute(
                    """INSERT INTO jobs(
                        id,model_id,filename,audio_sha256,bpm,difficulty,created_at,duration,status,progress
                    ) VALUES (?,?,?,?,?,?,?,?,'queued',0)""",
                    (key, model["id"], name, checksum, bpm, difficulty, now(), info.duration),
                )
        except BaseException:
            shutil.rmtree(folder)
            raise
        self._wake.set()
        return self.get(key)

    def delete(self, key):
        job = self.get(key)
        if job["status"] not in ("completed", "failed"):
            raise ValueError("Cannot delete an active job")
        folder = self.root / identifier(key)
        with connect(self.reg.home, write=True) as db:
            if not db.execute("DELETE FROM jobs WHERE id=?", (key,)).rowcount:
                raise LookupError("Unknown job")
        if folder.is_dir() and not folder.is_symlink():
            shutil.rmtree(folder)

    def audio(self, job):
        folder = self.root / identifier(job["id"])
        path = folder / ("input" + Path(job["filename"]).suffix.lower())
        if not path.is_file() or path.is_symlink() or folder.is_symlink():
            raise FileNotFoundError("Missing job input")
        return path

    def result(self, job):
        if job["status"] != "completed":
            raise ValueError("No completed result")
        path = self.root / identifier(job["id"]) / "result.json"
        return chart_from_dict(json.loads(path.read_bytes()))

    def _run(self):
        active = None
        while not self._stop.is_set():
            self._wake.clear()
            with connect(self.reg.home, write=True) as db:
                row = db.execute(
                    "SELECT * FROM jobs WHERE status='queued' ORDER BY created_at LIMIT 1"
                ).fetchone()
                if row is not None:
                    db.execute(
                        "UPDATE jobs SET status='running',progress=0.1 WHERE id=?", (row["id"],)
                    )
            if row is None:
                self._wake.wait(timeout=2)
                continue
            key = row["id"]
            try:
                if active is None or active.item["id"] != row["model_id"]:
                    from .predict import Predictor

                    active = None
                    active = Predictor(self.reg, row["model_id"], self.device)
                audio = self.audio(row)
                if file_hash(audio) != row["audio_sha256"]:
                    raise ValueError("Uploaded audio changed after enqueue")
                chart = active(audio, difficulty=row["difficulty"])
                write_json(self.root / key / "result.json", chart_to_dict(chart))
                count = len(to_notes(chart))
                with connect(self.reg.home, write=True) as db:
                    db.execute(
                        "UPDATE jobs SET status='completed',progress=1,note_count=?,duration=? WHERE id=?",
                        (count, chart.duration, key),
                    )
            except Exception as exc:
                log.exception("Job %s failed", key)
                active = None
                error = (
                    str(exc)[:500]
                    if isinstance(exc, (ValueError, RuntimeError))
                    else type(exc).__name__
                )
                with connect(self.reg.home, write=True) as db:
                    db.execute("UPDATE jobs SET status='failed', error=? WHERE id=?", (error, key))
