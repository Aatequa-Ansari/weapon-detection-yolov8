"""
FastAPI backend — Gun Detection Pipeline
- Upload a video
- Runs a single YOLO gun-detection model frame-by-frame
- Streams annotated frames via WebSocket (base64 JPEGs)
- Saves the annotated output video to disk and serves it for download
"""

import os, io, time, uuid, asyncio, threading
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from fastapi import FastAPI, UploadFile, File, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from ultralytics import YOLO
import base64

# ---------------------------------------------------------------------------
# App & CORS
# ---------------------------------------------------------------------------
app = FastAPI(title="Gun Detection API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # Streamlit runs on a different port
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Model path — update this to your local path
# ---------------------------------------------------------------------------
GUN_MODEL_PATH = os.getenv("GUN_MODEL_PATH", "best.pt")

# Lazy-load model once
_gun_model: Optional[YOLO] = None

def get_gun_model() -> YOLO:
    global _gun_model
    if _gun_model is None:
        _gun_model = YOLO(GUN_MODEL_PATH)
    return _gun_model

# ---------------------------------------------------------------------------
# Upload directory & session registry
# ---------------------------------------------------------------------------
UPLOAD_DIR  = Path("uploads")
OUTPUT_DIR  = Path("runs/detect/combined_output")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# session_id -> { status, progress, output_path, metadata_log }
sessions: dict = {}

# ---------------------------------------------------------------------------
# Helper – encode frame to base64 JPEG string
# ---------------------------------------------------------------------------
def frame_to_b64(frame: np.ndarray, quality: int = 75) -> str:
    _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return base64.b64encode(buf.tobytes()).decode("utf-8")

# ---------------------------------------------------------------------------
# Core processing function (runs in a background thread)
# ---------------------------------------------------------------------------
def process_video(session_id: str, video_path: str):
    try:
        gun_model = get_gun_model()

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            sessions[session_id]["status"] = "error"
            sessions[session_id]["error"]  = "Cannot open video file."
            return

        fps          = cap.get(cv2.CAP_PROP_FPS) or 30
        width        = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height       = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1

        output_path = str(OUTPUT_DIR / f"{session_id}_output.mp4")
        fourcc      = cv2.VideoWriter_fourcc(*"mp4v")
        writer      = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        sessions[session_id]["status"]      = "processing"
        sessions[session_id]["total"]       = total_frames
        sessions[session_id]["output_path"] = output_path

        frame_index = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_index += 1

            # --- Inference ---
            gun_results = gun_model.predict(frame, conf=0.25, verbose=False)[0]

            # --- Draw boxes ---
            combined  = gun_results.plot(img=frame.copy())
            gun_found = len(gun_results.boxes) > 0
            status_text = "ALERT" if gun_found else "NORMAL"
            color       = (0, 0, 255) if gun_found else (0, 255, 0)

            # --- Overlay text ---
            cv2.putText(combined, status_text, (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
            cv2.putText(combined, f"{frame_index}/{total_frames}", (20, height - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 0), 2)

            writer.write(combined)

            # --- Store metadata + latest frame for WebSocket streaming ---
            gun_labels = [gun_results.names[int(c)] for c in gun_results.boxes.cls] if gun_found else []

            frame_meta = {
                "frame_index":    frame_index,
                "total_frames":   total_frames,
                "status":         status_text,
                "gun_detections": gun_labels,
                "progress_pct":   round((frame_index / total_frames) * 100, 1),
            }

            sessions[session_id]["current_frame_b64"] = frame_to_b64(combined)
            sessions[session_id]["current_meta"]      = frame_meta
            sessions[session_id]["processed"]         = frame_index
            sessions[session_id]["metadata_log"].append(frame_meta)

        cap.release()
        writer.release()
        sessions[session_id]["status"] = "done"

    except Exception as e:
        sessions[session_id]["status"] = "error"
        sessions[session_id]["error"]  = str(e)

# ---------------------------------------------------------------------------
# REST — upload video & kick off processing
# ---------------------------------------------------------------------------
class StartResponse(BaseModel):
    session_id: str
    message:    str

@app.post("/upload", response_model=StartResponse)
async def upload_video(file: UploadFile = File(...)):
    session_id   = str(uuid.uuid4())
    save_path    = UPLOAD_DIR / f"{session_id}_{file.filename}"
    with open(save_path, "wb") as f:
        f.write(await file.read())

    sessions[session_id] = {
        "status":           "queued",
        "processed":        0,
        "total":            0,
        "output_path":      None,
        "current_frame_b64": None,
        "current_meta":     None,
        "metadata_log":     [],
        "error":            None,
        "input_path":       str(save_path),
    }

    # Fire-and-forget in a thread so we don't block the event loop
    thread = threading.Thread(target=process_video, args=(session_id, str(save_path)), daemon=True)
    thread.start()

    return {"session_id": session_id, "message": "Processing started."}

# ---------------------------------------------------------------------------
# REST — polling endpoint for status
# ---------------------------------------------------------------------------
@app.get("/status/{session_id}")
async def get_status(session_id: str):
    if session_id not in sessions:
        raise HTTPException(404, "Session not found.")
    s = sessions[session_id]
    return {
        "session_id": session_id,
        "status":     s["status"],
        "processed":  s["processed"],
        "total":      s["total"],
        "progress_pct": round((s["processed"] / max(s["total"], 1)) * 100, 1),
        "error":      s["error"],
    }

# ---------------------------------------------------------------------------
# WebSocket — streams annotated frames as base64 JPEGs in real-time
# ---------------------------------------------------------------------------
@app.websocket("/ws/frames/{session_id}")
async def stream_frames(websocket: WebSocket, session_id: str):
    await websocket.accept()
    if session_id not in sessions:
        await websocket.send_json({"error": "Session not found."})
        await websocket.close()
        return

    last_sent_frame = -1
    try:
        while True:
            s = sessions[session_id]
            current_idx = s.get("processed", 0)

            # Only push when a new frame is ready
            if current_idx > last_sent_frame and s.get("current_frame_b64"):
                payload = {
                    "frame_b64": s["current_frame_b64"],
                    "meta":      s["current_meta"],
                }
                await websocket.send_json(payload)
                last_sent_frame = current_idx

            if s["status"] in ("done", "error"):
                # Send final state
                await websocket.send_json({"status": s["status"], "error": s.get("error")})
                break

            await asyncio.sleep(0.08)   # ~12 fps push rate (throttle)

    except WebSocketDisconnect:
        pass
    finally:
        await websocket.close()

# ---------------------------------------------------------------------------
# REST — download the processed output video
# ---------------------------------------------------------------------------
@app.get("/download/{session_id}")
async def download_output(session_id: str):
    if session_id not in sessions or sessions[session_id]["status"] != "done":
        raise HTTPException(400, "Video processing not complete.")
    path = sessions[session_id]["output_path"]
    if not os.path.exists(path):
        raise HTTPException(500, "Output file missing.")
    return FileResponse(path, media_type="video/mp4", filename=f"{session_id}_output.mp4")

# ---------------------------------------------------------------------------
# REST — full detection log for a session
# ---------------------------------------------------------------------------
@app.get("/log/{session_id}")
async def get_log(session_id: str):
    if session_id not in sessions:
        raise HTTPException(404, "Session not found.")
    return {"session_id": session_id, "log": sessions[session_id]["metadata_log"]}

# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Home
# ---------------------------------------------------------------------------
@app.get("/")
async def home():
    return {
        "message": "Gun Detection API is running",
        "docs": "/docs",
        "health": "/health"
    }

# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------
@app.get("/health")
async def health():
    return {"status": "ok"}