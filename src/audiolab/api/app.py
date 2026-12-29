"""Local Workbench REST service. Bind to localhost, access through the frontend proxy."""

import shutil
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Event, Thread
from typing import Annotated, Literal
from urllib.parse import urlsplit

from fastapi import FastAPI, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from starlette.background import BackgroundTask

from audiolab.runtime.exports import write_phira
from audiolab.runtime.jobs import Jobs
from audiolab.runtime.registry import Registry
from audiolab.utils.charts import encode_pgr_v3
from audiolab.utils.constants import MAX_UPLOAD
from audiolab.utils.datasets import raw_collection
from audiolab.utils.files import file_hash
from audiolab.utils.log import get_logger

from .catalog import Catalog
from .presentation import lineage, model_view, preview
from .training import Operations, training_routes

log = get_logger(__name__)

_PREFIX = "/api/v1"
_LOCAL = {"localhost", "127.0.0.1", "::1"}


def _local_request(request):
    try:
        client = request.client
        if client is None:
            return False
        local = client.host in _LOCAL and request.url.hostname in _LOCAL
        test = client.host == "testclient" and request.url.hostname == "testserver"
        if not (local or test) or request.headers.get("sec-fetch-site") == "cross-site":
            return False
        if "origin" in request.headers:
            origin = urlsplit(request.headers["origin"])
            return origin.scheme in {"http", "https"} and origin.hostname in _LOCAL
        return True
    except ValueError:
        return False


def create_app(
    home: Path, device="cpu", *, datasets: Path = Path("datasets"), configs: Path = Path("configs")
):
    reg = Registry(home)
    library = Catalog(raw_collection(datasets, "phigros"), reg.home)
    jobs = Jobs(reg, device)
    tasks = Operations()

    @asynccontextmanager
    async def lifespan(app):
        stop = Event()

        def warm():
            try:
                preload_catalog()
            except (OSError, ValueError, LookupError):
                log.exception("Could not warm the original song catalog")

        def preload_catalog():
            # Avoid blocking health, jobs and training on the first read of all original charts.
            for key in library.songs:
                if stop.is_set():
                    return
                library.describe(key)
            if library.songs:
                library.all()

        with jobs.worker(), tasks.worker():
            preload = Thread(target=warm, name="audiolab-catalog", daemon=True)
            preload.start()
            try:
                yield
            finally:
                stop.set()
                preload.join()

    app = FastAPI(title="AudioLab", lifespan=lifespan)
    app.include_router(training_routes(reg, device, datasets, configs, tasks), prefix=_PREFIX)

    @app.middleware("http")
    async def local_only(request: Request, call_next):
        if not _local_request(request):
            return JSONResponse({"detail": "Local access only"}, 403)
        try:
            if int(request.headers.get("content-length", "0")) > MAX_UPLOAD + 1024**2:
                return JSONResponse({"detail": "Upload too large"}, 413)
        except ValueError:
            return JSONResponse({"detail": "Invalid content length"}, 400)
        return await call_next(request)

    @app.exception_handler(ValueError)
    async def invalid(request, exc):
        return JSONResponse({"detail": str(exc)}, 422)

    @app.exception_handler(FileNotFoundError)
    @app.exception_handler(LookupError)
    async def missing(request, exc):
        return JSONResponse({"detail": "Unknown or missing local resource"}, 404)

    @app.get(_PREFIX + "/health")
    def health():
        return {"status": "ok", "free_gib": shutil.disk_usage(reg.home).free / 1024**3}

    @app.get(_PREFIX + "/models")
    def models():
        return [model_view(item) for item in reg.list()]

    @app.get(_PREFIX + "/models/history")
    def history():
        return lineage(models())

    @app.get(_PREFIX + "/models/releases")
    def releases():
        return reg.releases()

    @app.get(_PREFIX + "/models/{model_id}")
    def model(model_id: str):
        return model_view(reg.get(model_id))

    @app.post(_PREFIX + "/models/{model_id}/{action}")
    def release(model_id: str, action: Literal["publish", "archive", "default"]):
        return model_view(reg.change(model_id, action))

    @app.get(_PREFIX + "/songs")
    def songs():
        return library.all()

    @app.get(_PREFIX + "/songs/{song_id}")
    def song(song_id: str):
        return library.describe(song_id)

    @app.get(_PREFIX + "/songs/{song_id}/{asset}")
    @app.head(_PREFIX + "/songs/{song_id}/{asset}", include_in_schema=False)
    def song_media(song_id: str, asset: str):
        track = library.get(song_id)
        if asset == "audio":
            return FileResponse(track.audio)
        if asset == "result":
            data = library.describe(song_id)
            return track.preview(data["bpm"])
        if asset == "cover":
            return Response(track.thumbnail(), media_type="image/jpeg")
        if asset == "illustration" and track.cover is not None:
            return FileResponse(track.cover)
        raise HTTPException(404, "Unknown song resource")

    @app.get(_PREFIX + "/jobs")
    def index_jobs():
        return jobs.list()

    @app.post(_PREFIX + "/jobs", status_code=202)
    def enqueue(
        file: UploadFile,
        model_id: Annotated[str | None, Form()] = None,
        density: Annotated[float, Form()] = 1.0,
        bpm: Annotated[float, Form()] = 120.0,
        difficulty: Annotated[float | None, Form()] = None,
    ):
        if density != 1:
            raise ValueError("These models generate at a fixed density of 1.0")
        return jobs.enqueue(file.file, file.filename or "", model_id, bpm, difficulty=difficulty)

    @app.get(_PREFIX + "/jobs/{job_id}")
    def get_job(job_id: str):
        return jobs.get(job_id)

    @app.delete(_PREFIX + "/jobs/{job_id}", status_code=204)
    def delete_job(job_id: str):
        jobs.delete(job_id)
        return Response(status_code=204)

    @app.get(_PREFIX + "/jobs/{job_id}/{asset}")
    @app.head(_PREFIX + "/jobs/{job_id}/{asset}", include_in_schema=False)
    def job_media(job_id: str, asset: str):
        job = jobs.get(job_id)
        if asset == "audio":
            return FileResponse(jobs.audio(job))
        if asset not in ("chart", "package", "result"):
            raise HTTPException(404, "Unknown job resource")
        chart = jobs.result(job)
        if asset == "result":
            return preview(chart, job["bpm"])
        if asset == "chart":
            return JSONResponse(
                encode_pgr_v3(chart, job["bpm"]),
                headers={"Content-Disposition": 'attachment; filename="chart.json"'},
            )
        audio = jobs.audio(job)
        if file_hash(audio) != job["audio_sha256"]:
            raise ValueError("Audio modified after inference")
        with NamedTemporaryFile(dir=jobs.root, delete=False) as temp:
            path = Path(temp.name)
        try:
            write_phira(
                path,
                chart,
                audio,
                bpm=job["bpm"],
                title=Path(job["filename"]).stem,
                difficulty=job["difficulty"],
            )
            return FileResponse(
                path,
                filename="chart.phira.zip",
                media_type="application/zip",
                background=BackgroundTask(path.unlink, missing_ok=True),
            )
        except BaseException:
            path.unlink(missing_ok=True)
            raise

    return app
