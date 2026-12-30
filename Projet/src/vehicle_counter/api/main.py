"""API REST TrafficVision AI.

    uvicorn vehicle_counter.api.main:app --env-file .env        # http://localhost:8000/docs
    trafficvision-api                                           # même chose, après pip install -e ".[api]"

Routes :
    GET  /health          public : le service répond-il, le modèle et l'index sont-ils chargés ?
    GET  /stats           public : requêtes par route et par code, durée moyenne (aucune donnée personnelle)
    GET  /v1/scenes       les scènes caméra connues
    POST /v1/detect       une image  -> véhicules détectés (classe, confiance, boîte)
    POST /v1/count        une vidéo  -> comptages par sens et par classe, alertes
    POST /v1/question     l'assistant : réponse appuyée sur les documents, sources vérifiées
    POST /v1/reindex      admin : reconstruire l'index de l'assistant

Toutes les routes /v1 exigent l'en-tête X-API-Key (401 sinon). Le modèle est chargé une fois, au
démarrage : s'il manque, /health l'indique et /v1/detect répond 503 (le service reste joignable).
"""
from __future__ import annotations

import logging
import os
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Callable

import cv2
import numpy as np
from fastapi import APIRouter, Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .. import __version__
from ..config import ROOT, SCENES_DIR, SceneConfig, find_scene_for_video, generic_scene_path, load_config
from ..drift import detection_stats, image_stats
from .monitoring import PredictionLog, RateLimiter, RequestStats, logger
from .schemas import AnswerOut, CountOut, DetectOut, Health, QuestionIn, ReindexOut, SceneOut
from .security import Role, require_admin, require_api_key
from .settings import Settings, load_dotenv

IMAGE_TYPES = {"image/jpeg", "image/png", "image/bmp", "image/webp"}
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".m4v"}


def _load_detector(settings: Settings):
    from ..detector import YoloImageDetector

    cfg = load_config()
    m = cfg["model"]
    return YoloImageDetector(settings.weights or m["weights"], cfg["classes"], conf=m["conf"], iou=m["iou"],
                             imgsz=m["imgsz"], device=m.get("device"))


def _load_index():
    from ..rag import RagEngine

    return RagEngine(ROOT, use_embeddings=False)


def _count_video(video: Path, scene_path: Path, sans_ligne: bool, stride: int, out_dir: Path) -> dict:
    import json

    from ..pipeline import run_video

    cfg = load_config()
    # le modèle conseillé par la scène (ex. yolo26s.pt pour le parking), comme scripts/run.py
    recommended = json.loads(Path(scene_path).read_text(encoding="utf-8")).get("weights")
    if recommended and not os.environ.get("TRAFFICVISION_WEIGHTS"):
        cfg["model"]["weights"] = recommended
    if sans_ligne:
        cfg["counting"]["mode"] = "tracks"
    res = run_video(video, SceneConfig.load(scene_path), cfg, out_dir, method="yolo", save_video=False,
                    stride=stride)
    ev, m = res.events, res.meta
    par_sens = [] if ev.empty else [{"ligne": k[0], "sens": k[1], "nombre": int(v)}
                                    for k, v in ev.groupby(["line_id", "direction"]).size().items()]
    par_classe = {} if ev.empty else {k: int(v) for k, v in ev["class_name"].value_counts().items()}
    return {"counting_mode": m.get("counting_mode", "lines"), "n_vehicules": int(m["n_events"]),
            "n_alertes": int(m["n_violations"]), "par_sens": par_sens, "par_classe": par_classe,
            "speed_mode": m.get("speed_mode", "aucune"), "processing_fps": float(m.get("processing_fps") or 0)}


def _make_llm(settings: Settings) -> Callable[[list[dict]], str] | None:
    from .. import rag

    if settings.llm == "openai":
        key = rag.openai_api_key(ROOT)
        return (lambda msgs: "".join(rag.openai_chat_stream(msgs, key))) if key else None
    if settings.llm.startswith("ollama:"):
        model = settings.llm.split(":", 1)[1]
        return lambda msgs: "".join(rag.ollama_chat_stream(msgs, model))
    return None


async def _read_limited(upload: UploadFile, max_mb: int) -> bytes:
    data = await upload.read(max_mb * 1024 * 1024 + 1)
    if len(data) > max_mb * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"Fichier trop volumineux ({max_mb} Mo au plus).")
    return data


def create_app(settings: Settings | None = None, detector=None, index=None, count_fn=None,
               load_models: bool = True) -> FastAPI:
    """Fabrique de l'application. Les tests passent un faux détecteur, un index et un faux comptage ;
    en service, ``load_models`` charge le vrai modèle et l'index au démarrage."""
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if load_models and app.state.detector is None:
            try:
                app.state.detector = _load_detector(settings)
            except Exception as exc:                       # poids absents, pas de réseau pour les télécharger
                logger.error("Modèle non chargé : %s", exc)
        if load_models and app.state.index is None:
            try:
                app.state.index = _load_index()
            except Exception as exc:
                logger.error("Index de l'assistant non construit : %s", exc)
        yield

    app = FastAPI(title="TrafficVision AI", version=__version__, lifespan=lifespan,
                  description="Comptage de véhicules, vitesse et feu rouge par vidéo. Clé API dans X-API-Key.")
    app.state.settings = settings
    app.state.detector = detector
    app.state.index = index
    app.state.count_fn = count_fn or _count_video
    app.state.llm = _make_llm(settings)
    app.state.stats = RequestStats()
    app.state.predictions = PredictionLog(settings.log_dir)
    limiter = RateLimiter(settings.rate_limit_per_min)

    app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_methods=["GET", "POST"],
                       allow_headers=["Content-Type", "X-API-Key"])

    @app.middleware("http")
    async def log_requests(request: Request, call_next):
        ip = request.client.host if request.client else "?"
        if request.method != "OPTIONS" and not limiter.allow(ip):
            return JSONResponse({"detail": "Trop de requêtes : réessayez dans une minute."}, status_code=429)
        t0 = time.perf_counter()
        response = await call_next(request)
        ms = (time.perf_counter() - t0) * 1000
        app.state.stats.add(request.url.path, response.status_code, ms)
        logger.info("%s %s %d %.1f ms", request.method, request.url.path, response.status_code, ms)
        return response

    @app.get("/health", response_model=Health, tags=["service"])
    def health():
        return Health(version=__version__, model_loaded=app.state.detector is not None,
                      index_loaded=app.state.index is not None)

    @app.get("/stats", tags=["service"])
    def stats():
        return app.state.stats.snapshot()

    v1 = APIRouter(prefix="/v1", dependencies=[Depends(require_api_key)])

    @v1.get("/scenes", response_model=list[SceneOut], tags=["comptage"])
    def scenes():
        out = []
        for p in sorted(Path(SCENES_DIR).glob("*.json")):
            try:
                sc = SceneConfig.load(p)
            except (OSError, ValueError):
                continue
            out.append(SceneOut(key=p.stem, name=sc.name, n_lines=len(sc.counting_lines),
                                has_stop_line=sc.stop_line is not None, has_homography=sc.homography is not None))
        return out

    @v1.post("/detect", response_model=DetectOut, tags=["comptage"])
    async def detect(image: Annotated[UploadFile, File(description="image JPEG ou PNG")]):
        if image.content_type not in IMAGE_TYPES:
            raise HTTPException(status_code=415, detail="Image JPEG, PNG, BMP ou WebP attendue.")
        data = await _read_limited(image, settings.max_image_mb)
        frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise HTTPException(status_code=422, detail="Image illisible.")
        if app.state.detector is None:
            raise HTTPException(status_code=503, detail="Modèle non chargé : vérifiez les poids YOLO (models/).")
        dets = app.state.detector.detect(frame)
        st = image_stats(frame)
        par_classe: dict[str, int] = {}
        for d in dets:
            par_classe[d["class_name"]] = par_classe.get(d["class_name"], 0) + 1
        app.state.predictions.write({"route": "detect", **st, **detection_stats(dets)})
        app.state.stats.predictions += 1
        return DetectOut(width=frame.shape[1], height=frame.shape[0], n_vehicules=len(dets), par_classe=par_classe,
                         detections=dets, **st)

    @v1.post("/count", response_model=CountOut, tags=["comptage"])
    async def count(video: Annotated[UploadFile, File(description="vidéo MP4, AVI, MOV ou MKV")],
                    scene: Annotated[str, Form(max_length=80, description="clé de scène, ou « auto »")] = "auto",
                    sans_ligne: Annotated[bool, Form()] = False,
                    stride: Annotated[int, Form(ge=1, le=5, description="1 image sur N")] = 2):
        name = Path(video.filename or "video.mp4").name
        if Path(name).suffix.lower() not in VIDEO_EXT:
            raise HTTPException(status_code=415, detail="Vidéo MP4, AVI, MOV ou MKV attendue.")
        if app.state.detector is None and app.state.count_fn is _count_video:
            raise HTTPException(status_code=503, detail="Modèle non chargé : vérifiez les poids YOLO (models/).")
        data = await _read_limited(video, settings.max_video_mb)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / name
            path.write_bytes(data)
            if scene == "auto":
                scene_path = find_scene_for_video(path)
                if scene_path is None:
                    scene_path, sans_ligne = generic_scene_path(), True
            else:
                scene_path = Path(SCENES_DIR) / f"{Path(scene).name}.json"
                if not scene_path.exists():
                    raise HTTPException(status_code=404, detail=f"Scène inconnue : {scene}")
            res = app.state.count_fn(path, scene_path, sans_ligne, stride, Path(tmp) / "out")
        return CountOut(video=name, scene=scene_path.stem, **res)

    @v1.post("/question", response_model=AnswerOut, tags=["assistant"])
    def question(body: QuestionIn, role: Role):
        if app.state.index is None:
            raise HTTPException(status_code=503, detail="Index de l'assistant non construit (/v1/reindex).")
        rep = app.state.index.answer(body.question, k=body.k, role=role, llm=app.state.llm)
        return AnswerOut(reponse=rep.reponse, sources=rep.sources, mode=rep.mode,
                         citations_retirees=rep.citations_retirees)

    @v1.post("/reindex", response_model=ReindexOut, tags=["assistant"], dependencies=[Depends(require_admin)])
    def reindex():
        app.state.index = _load_index()
        return ReindexOut(n_passages=len(app.state.index.chunks), phrases_retirees=app.state.index.removed)

    app.include_router(v1)
    return app


app = create_app()


def run() -> None:
    """Commande trafficvision-api : lit .env puis lance uvicorn sur 127.0.0.1:8000 (TRAFFICVISION_API_HOST pour changer)."""
    import uvicorn

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    load_dotenv()
    # l'application est recréée après la lecture du .env : la clé et les réglages en viennent
    uvicorn.run(create_app(), host=os.environ.get("TRAFFICVISION_API_HOST", "127.0.0.1"),
                port=int(os.environ.get("TRAFFICVISION_API_PORT", "8000")))
