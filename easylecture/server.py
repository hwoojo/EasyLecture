"""Single-user loopback server. Background processing never blocks media requests."""
from contextlib import asynccontextmanager
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import base64
import binascii
import os
import re
import secrets
import shutil
import time
from threading import Lock, RLock
from urllib.parse import urlsplit

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .pipeline import process
from .storage import digest, key, read, write
from .vision import Config


def code_revision():
    package = Path(__file__).parent
    value = hashlib.sha256()
    for path in sorted(package.glob("*.py")):
        if path.is_file():
            value.update(path.relative_to(package).as_posix().encode())
            value.update(path.read_bytes())
    return value.hexdigest()


class BoardSelection(BaseModel):
    ids: list[str] = Field(min_length=1, max_length=10000)


class PurgeConfirmation(BaseModel):
    confirmed: bool = False


def create_app(data_dir=None, record_dir=None):
    project_root = Path(__file__).resolve().parent.parent
    root = Path(data_dir).expanduser().resolve() if data_dir is not None else project_root / "data"
    root.mkdir(parents=True, exist_ok=True)
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="easylecture")
    @asynccontextmanager
    async def lifespan(app):
        yield
        pool.shutdown(wait=True)
    app = FastAPI(title="EasyLecture", docs_url=None, redoc_url=None, lifespan=lifespan)
    allowed_hosts = ["localhost", "127.0.0.1", "[::1]", "testserver"]
    extra_hosts = [h.strip() for h in os.environ.get("EASYLECTURE_ALLOWED_HOSTS", "").split(",") if h.strip()]
    if any(not re.fullmatch(r"[A-Za-z0-9.-]+", h) or h.startswith(".") for h in extra_hosts):
        raise ValueError("EASYLECTURE_ALLOWED_HOSTS에는 정확한 호스트 이름만 지정하세요")
    if os.environ.get("EASYLECTURE_ALLOW_TRYCLOUDFLARE", "").strip().lower() in ("1", "true", "yes"):
        extra_hosts.append("*.trycloudflare.com")
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=allowed_hosts + extra_hosts)
    auth_user = os.environ.get("EASYLECTURE_AUTH_USER", "")
    auth_password = os.environ.get("EASYLECTURE_AUTH_PASSWORD", "")
    if bool(auth_user) != bool(auth_password):
        raise ValueError("인증 사용자와 비밀번호를 함께 설정하세요")
    app.state.pool = pool
    app.state.futures = {}
    app.state.run_clocks = {}
    completed_times = {}
    model_download_lock = Lock()
    revision = code_revision()
    deployment_file = project_root / "deployment.json"
    deployment = read(deployment_file) if deployment_file.is_file() else None
    imported = Path(record_dir).resolve() if record_dir else None
    imported_id = "000000000000000000000001"
    edit_lock = RLock()
    library_file = root / "library-edits.json"

    def library_edits():
        edits = read(library_file) if library_file.exists() else {"deleted": {}}
        edits.setdefault("purged_imports", [])
        return edits

    def library_key(job_id):
        return "import:" + str(imported) if imported and job_id == imported_id else job_id
    if imported and not (imported / "manifest.json").is_file():
        raise ValueError("--record 폴더에 manifest.json이 없습니다")

    @app.middleware("http")
    async def local_requests(request, call_next):
        if auth_password:
            from fastapi.responses import JSONResponse
            try:
                scheme, token = request.headers.get("authorization", "").split(" ", 1)
                supplied = base64.b64decode(token, validate=True).decode("utf-8")
                username, password = supplied.split(":", 1)
                valid = (scheme.lower() == "basic"
                         and secrets.compare_digest(username.encode(), auth_user.encode())
                         and secrets.compare_digest(password.encode(), auth_password.encode()))
            except (ValueError, UnicodeError, binascii.Error):
                valid = False
            if not valid:
                return JSONResponse({"detail": "인증이 필요합니다"}, status_code=401,
                                    headers={"WWW-Authenticate": 'Basic realm="EasyLecture", charset="UTF-8"',
                                             "Cache-Control": "no-store"})
        if request.method not in ("GET", "HEAD", "OPTIONS"):
            origin = request.headers.get("origin")
            if request.headers.get("x-easylecture") != "1" or (origin and urlsplit(origin).netloc != request.headers.get("host")):
                from fastapi.responses import JSONResponse
                return JSONResponse({"detail": "동일 출처 앱 요청만 허용됩니다"}, status_code=403)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = "default-src 'self'; img-src 'self' data:; media-src 'self'; style-src 'self'; script-src 'self'; frame-ancestors 'none'; base-uri 'none'"
        if request.url.path == "/" or request.url.path.startswith("/static/") or (request.url.path.startswith("/api/") and "/files/" not in request.url.path):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.get("/api/app")
    def app_info():
        return dict(app="easylecture", project=str(Path(__file__).resolve().parent.parent),
                    data=str(root), record=str(imported) if imported else None, code_revision=revision,
                    deployment=deployment)

    def job_dir(job_id, include_deleted=False):
        if not re.fullmatch(r"[a-f0-9]{24}", job_id):
            raise HTTPException(404)
        if library_key(job_id) in library_edits()["purged_imports"]:
            raise HTTPException(404)
        if not include_deleted and library_key(job_id) in library_edits()["deleted"]:
            raise HTTPException(404, "삭제한 강의입니다")
        if imported and job_id == imported_id:
            return imported
        d = root / job_id
        if not d.is_dir():
            raise HTTPException(404)
        return d

    def active(job_id):
        future = app.state.futures.get(job_id)
        return future is not None and not future.done()

    def current_status(item, job_id):
        item = dict(item)
        if item["status"] in ("running", "queued") and not active(job_id):
            item.update(status="interrupted", message="처리 중 서버가 중단되었습니다. 강의를 다시 등록하세요.")
        clock = app.state.run_clocks.get(job_id)
        if item["status"] == "running" and clock is not None:
            item["elapsed_seconds"] = round(time.monotonic()-clock, 3)
        if item["status"] == "queued" and item.get("queued_at"):
            item["elapsed_seconds"] = round(max(0, time.time()-item["queued_at"]), 3)
        if item["status"] == "complete" and ("elapsed_seconds" not in item or "analysis_mode" not in item):
            # Older workers still finish normally during a graceful reload.
            path = root / job_id / "manifest.json"
            if path.is_file():
                stamp = path.stat().st_mtime_ns
                if completed_times.get(job_id, (None,))[0] != stamp:
                    result = read(path)
                    elapsed = result.get("elapsed_seconds") if result.get("elapsed_scope") else None
                    completed_times[job_id] = (stamp, elapsed, result.get("analysis_mode"))
                _, elapsed, mode = completed_times[job_id]
                item.setdefault("analysis_mode", mode)
                if elapsed is not None:
                    item.setdefault("elapsed_seconds", elapsed)
        return item

    def board_key(m, field, board):
        return key([m["source"].get("sha256"), field, board["id"], board.get("start"),
                    board.get("end"), board.get("selected_frame_id")], "user-board-edits-1")

    def board_edits(folder):
        path = folder / "user-edits.json"
        return read(path) if path.exists() else {"deleted_boards": {}}

    def visible_manifest(folder):
        m = read(folder / "manifest.json")
        field = "board_pages" if "board_pages" in m else "board_states"
        deleted = board_edits(folder)["deleted_boards"]
        visible, removed = [], []
        for number, board in enumerate(m[field], 1):
            board["display_number"] = number
            if board_key(m, field, board) in deleted:
                removed.append(dict(id=board["id"], display_number=number, start=board["start"], end=board["end"]))
            else:
                visible.append(board)
        m[field] = visible
        m["deleted_boards"] = removed
        ids = {board["id"] for board in visible}
        if field == "board_pages":
            m["page_reconstructions"] = [r for r in m.get("page_reconstructions", []) if r["board_page_id"] in ids]
            if "ocr" in m:
                m["ocr"]["pages"] = [p for p in m["ocr"].get("pages", []) if p["board_page_id"] in ids]
        else:
            m["reconstructed_boards"] = [r for r in m.get("reconstructed_boards", []) if r["board_state_id"] in ids]
        return m

    def run(job_id, video, config, subs, model, language, download, playback, title, ocr_language, analysis_mode):
        folder = root / job_id
        started = time.time()
        app.state.run_clocks[job_id] = time.monotonic()
        queued = read(folder / "status.json").get("queued_at", started)
        def update(message, status="running"):
            value = dict(id=job_id, status=status, message=message, queued_at=queued, analysis_mode=analysis_mode,
                         started_at=started, updated_at=time.time(),
                         elapsed_seconds=round(time.monotonic()-app.state.run_clocks[job_id], 3))
            if status != "running":
                value["finished_at"] = value["updated_at"]
            write(folder / "status.json", value)
        try:
            update("처리 시작")
            result = process(video, folder, config, subs, model or None, language or None,
                    download, playback, progress=update, source_name=title, ocr_language=ocr_language or None,
                    analysis_mode=analysis_mode, diagnostic_reconstruction=False)
            message = "완료 (판서 텍스트 인식 실패)" if result.get("ocr", {}).get("status") == "failed" else "완료"
            update(message, "complete")
        except Exception as exc:
            update(f"{type(exc).__name__}: {exc}", "failed")

    @app.get("/api/jobs")
    def jobs():
        items = []
        edits = library_edits()
        deleted = edits["deleted"]
        if imported and library_key(imported_id) not in deleted and library_key(imported_id) not in edits["purged_imports"]:
            result = read(imported / "manifest.json")
            items.append(dict(id=imported_id, status="complete", message="CLI 분석 결과",
                              name=result["source"]["name"], analysis_mode=result.get("analysis_mode"), can_delete=True))
        for p in sorted(root.glob("*/status.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            if not re.fullmatch(r"[a-f0-9]{24}", p.parent.name) or library_key(p.parent.name) in deleted:
                continue
            if imported and p.parent.resolve() == imported:
                continue
            item = current_status(read(p), p.parent.name)
            if (p.parent / "source.json").exists():
                item["name"] = read(p.parent / "source.json")["name"]
            item["can_delete"] = not active(p.parent.name)
            items.append(item)
        return items

    @app.get("/api/trash")
    def trash():
        items = []
        for identity, item in library_edits()["deleted"].items():
            if identity.startswith("import:") and identity != library_key(imported_id):
                continue
            items.append(dict(item, purge_scope="library_entry" if identity.startswith("import:") else "files"))
        return sorted(items, key=lambda item: item["deleted_at"], reverse=True)

    @app.delete("/api/jobs/{job_id}")
    def delete_job(job_id: str):
        with edit_lock:
            folder = job_dir(job_id, include_deleted=True)
            if active(job_id):
                raise HTTPException(409, "처리 중인 강의는 완료 후 삭제할 수 있습니다")
            m = read(folder / "manifest.json") if (folder / "manifest.json").exists() else None
            source = read(folder / "source.json") if (folder / "source.json").exists() else {}
            edits = library_edits()
            edits["deleted"].setdefault(library_key(job_id), dict(id=job_id,
                name=m["source"]["name"] if m else source.get("name", "강의"),
                deleted_at=datetime.now(timezone.utc).isoformat()))
            write(library_file, edits)
        return dict(status="deleted")

    @app.post("/api/jobs/{job_id}/restore")
    def restore_job(job_id: str):
        with edit_lock:
            job_dir(job_id, include_deleted=True)
            edits = library_edits()
            edits["deleted"].pop(library_key(job_id), None)
            write(library_file, edits)
        return dict(status="restored")

    @app.post("/api/jobs/{job_id}/purge")
    def purge_job(job_id: str, confirmation: PurgeConfirmation):
        if not confirmation.confirmed:
            raise HTTPException(422, "영구 삭제 확인이 필요합니다")
        if not re.fullmatch(r"[a-f0-9]{24}", job_id):
            raise HTTPException(404)
        with edit_lock:
            edits = library_edits()
            identity = library_key(job_id)
            if identity not in edits["deleted"]:
                raise HTTPException(409, "휴지통에 있는 강의만 영구 삭제할 수 있습니다")
            if active(job_id):
                raise HTTPException(409, "처리 중인 강의는 완료 후 삭제할 수 있습니다")
            if imported and job_id == imported_id:
                # --record is an external reference, not an owned upload folder.
                if identity not in edits["purged_imports"]:
                    edits["purged_imports"].append(identity)
            else:
                folder = root / job_id
                if folder.is_symlink() or folder.resolve().parent != root:
                    raise HTTPException(403, "강의 저장 폴더를 확인할 수 없습니다")
                try:
                    if folder.exists():
                        shutil.rmtree(folder)
                except OSError:
                    raise HTTPException(500, "일부 파일을 삭제하지 못했습니다. 영구 삭제를 다시 시도하세요")
                app.state.futures.pop(job_id, None)
                app.state.run_clocks.pop(job_id, None)
            edits["deleted"].pop(identity)
            write(library_file, edits)
        return dict(status="purged")

    def edit_boards(job_id, selection, deleting):
        with edit_lock:
            folder = job_dir(job_id)
            if active(job_id):
                raise HTTPException(409, "처리 중인 강의는 완료 후 편집할 수 있습니다")
            if not (folder / "manifest.json").exists():
                raise HTTPException(404)
            m = read(folder / "manifest.json")
            field = "board_pages" if "board_pages" in m else "board_states"
            boards = {b["id"]: b for b in m[field]}
            if not set(selection.ids) <= boards.keys():
                raise HTTPException(404, "판서를 찾을 수 없습니다")
            edits = board_edits(folder)
            for identity in set(selection.ids):
                signature = board_key(m, field, boards[identity])
                if deleting:
                    edits["deleted_boards"][signature] = dict(id=identity, deleted_at=datetime.now(timezone.utc).isoformat())
                else:
                    edits["deleted_boards"].pop(signature, None)
            write(folder / "user-edits.json", edits)
        return dict(status="deleted" if deleting else "restored", ids=selection.ids)

    @app.post("/api/jobs/{job_id}/boards/delete")
    def delete_boards(job_id: str, selection: BoardSelection):
        return edit_boards(job_id, selection, True)

    @app.post("/api/jobs/{job_id}/boards/restore")
    def restore_boards(job_id: str, selection: BoardSelection):
        return edit_boards(job_id, selection, False)

    @app.get("/api/models/lecturenet")
    def lecturenet_status():
        from importlib.util import find_spec
        from .lecturenet import CHECKPOINT_SHA256, checkpoint_path

        downloading = model_download_lock.locked()
        path = checkpoint_path()
        try:
            installed = not downloading and digest(path) == CHECKPOINT_SHA256
        except OSError:
            installed = False
        return dict(installed=installed, downloading=downloading,
                    runtime_ready=find_spec("torch") is not None and find_spec("PIL") is not None)

    @app.post("/api/models/lecturenet")
    def download_lecturenet():
        from .lecturenet import prepare_checkpoint

        if not model_download_lock.acquire(blocking=False):
            raise HTTPException(409, "LectureNet 모델을 이미 다운로드 중입니다.")
        try:
            prepare_checkpoint()
        except (OSError, ValueError) as exc:
            raise HTTPException(502, f"LectureNet 모델 다운로드 실패: {exc}") from exc
        finally:
            model_download_lock.release()
        return lecturenet_status()

    @app.post("/api/jobs", status_code=202)
    async def upload(video: UploadFile = File(...), subtitles: UploadFile | None = File(None),
                     sample_seconds: float = Form(.5), roi: str = Form("0,0,1,1"),
                     board: str = Form("auto"), model: str = Form(""), language: str = Form(""),
                     reconstruction: bool = Form(True), allow_download: bool = Form(False), make_playback: bool = Form(False),
                     ocr_language: str = Form(""), analysis_mode: str = Form("fast")):
        if ocr_language not in ("", "en", "ko"):
            raise HTTPException(422, "OCR 언어를 확인하세요")
        if analysis_mode not in ("fast", "deep"):
            raise HTTPException(422, "판서 분석 모드를 확인하세요")
        if analysis_mode == "deep":
            from .lecturenet import require_checkpoint
            try:
                require_checkpoint()
            except (FileNotFoundError, RuntimeError) as exc:
                raise HTTPException(422, str(exc)) from exc
        try:
            config = Config(reconstruction=reconstruction, sample_seconds=sample_seconds, board=board, roi=tuple(float(v) for v in roi.split(","))).validate()
        except (ValueError, TypeError) as exc:
            raise HTTPException(422, str(exc))
        ext = Path(video.filename or "").suffix.lower()
        if ext not in (".mp4", ".mkv", ".mov", ".webm", ".avi", ".mts", ".m4v"):
            raise HTTPException(422, "지원 영상 확장자가 아닙니다")
        subext = Path(subtitles.filename or "").suffix.lower() if subtitles else None
        if subext and subext not in (".srt", ".vtt", ".json"):
            raise HTTPException(422, "자막은 SRT/VTT/JSON을 지원합니다")
        job_id = secrets.token_hex(12)
        folder = root / job_id
        folder.mkdir()
        async def save(upload, path, limit):
            size = 0
            with path.open("wb") as f:
                while chunk := await upload.read(1024*1024):
                    size += len(chunk)
                    if size > limit:
                        path.unlink(missing_ok=True)
                        raise HTTPException(413, "파일 크기 제한 초과")
                    f.write(chunk)
            await upload.close()
        path = folder / ("source"+ext)
        await save(video, path, 20*1024**3)
        subpath = folder / ("subtitles"+subext) if subtitles else None
        if subtitles:
            await save(subtitles, subpath, 20*1024**2)
        write(folder / "status.json", dict(id=job_id, status="queued", message="처리 대기", analysis_mode=analysis_mode,
                                           queued_at=time.time(), elapsed_seconds=0))
        app.state.futures[job_id] = pool.submit(run, job_id, path, config, subpath, model, language,
                                                allow_download, make_playback, video.filename, ocr_language, analysis_mode)
        return dict(id=job_id)

    @app.get("/api/jobs/{job_id}")
    def status(job_id: str):
        p = job_dir(job_id) / "status.json"
        return current_status(read(p), job_id) if p.exists() else dict(status="unknown")

    @app.get("/api/jobs/{job_id}/manifest")
    def manifest(job_id: str):
        p = job_dir(job_id) / "manifest.json"
        if not p.exists():
            raise HTTPException(404, "분석 결과가 아직 없습니다")
        return visible_manifest(p.parent)

    @app.get("/api/jobs/{job_id}/files/{name:path}")
    def files(job_id: str, name: str):
        folder = job_dir(job_id)
        if not (folder / "manifest.json").exists():
            raise HTTPException(404)
        m = read(folder / "manifest.json")
        allowed = {m["source"]["path"], m["playback"]}
        allowed.update(f["image"] for f in m["source_frames"])
        restores=m["reconstructed_boards"]+m.get("page_reconstructions",[])
        allowed.update(path for r in restores for path in r.get("diagnostics",[]))
        allowed.update(r["image"] for r in restores)
        allowed.update(path for r in restores for path in r.get("artifacts", []))
        allowed.update(r["provenance"] for r in restores if r["provenance"])
        for page in m.get("ocr", {}).get("pages", []):
            allowed.update(page.get("artifacts", []))
        p = (folder / name).resolve()
        if name not in allowed or not p.is_relative_to(folder) or not p.is_file():
            raise HTTPException(404)
        return FileResponse(p)

    static = Path(__file__).parent / "static"
    app.mount("/static", StaticFiles(directory=static), name="static")

    @app.get("/")
    def index():
        html = (static / "index.html").read_text(encoding="utf-8")
        # A new Cache-Control header cannot invalidate an already-fresh browser
        # entry. Content-based URLs also replace scripts cached by older builds.
        for name in ("app.js", "style.css"):
            revision = hashlib.sha256((static / name).read_bytes()).hexdigest()[:16]
            html = html.replace(f"/static/{name}", f"/static/{name}?v={revision}")
        return HTMLResponse(html)

    return app
