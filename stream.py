"""
Streamlit Frontend — Gun Detection Dashboard
- Upload a video → POST /upload  → get session_id
- Open a WebSocket → receive annotated frames + metadata in real time
- Live frame viewer, alert log, progress bar, and download button
"""

import streamlit as st
import websockets
import asyncio
import json
import base64
import requests
import time
from io import BytesIO
from PIL import Image
from collections import deque

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
API_BASE = st.sidebar.text_input("FastAPI Base URL", value="http://localhost:8002").rstrip("/")
WS_BASE  = API_BASE.replace("http://", "ws://").replace("https://", "wss://")

# ---------------------------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    /* Dark surveillance-style theme */
    .stApp {
        background: #0a0e17;
        color: #c8d6e5;
        font-family: 'Segoe UI', sans-serif;
    }
    .stSidebar {
        background: #111827 !important;
        border-right: 1px solid #1f2937;
    }
    .stSidebar .stMarkdown h2 {
        color: #f43f5e;
        font-size: 1rem;
        text-transform: uppercase;
        letter-spacing: 2px;
    }
    /* Alert badge */
    .alert-badge {
        display: inline-block;
        background: #f43f5e;
        color: #fff;
        padding: 4px 14px;
        border-radius: 20px;
        font-weight: 700;
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        animation: pulse 1.4s infinite;
    }
    .normal-badge {
        display: inline-block;
        background: #10b981;
        color: #fff;
        padding: 4px 14px;
        border-radius: 20px;
        font-weight: 700;
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 1.5px;
    }
    @keyframes pulse {
        0%, 100% { box-shadow: 0 0 0 0 rgba(244,63,94,0.5); }
        50%      { box-shadow: 0 0 12px 4px rgba(244,63,94,0); }
    }
    /* Log table */
    .log-table {
        width: 100%;
        border-collapse: collapse;
        font-size: 0.78rem;
        margin-top: 8px;
    }
    .log-table th {
        background: #1e293b;
        color: #94a3b8;
        text-align: left;
        padding: 6px 10px;
        font-weight: 600;
        border-bottom: 1px solid #334155;
    }
    .log-table td {
        padding: 5px 10px;
        border-bottom: 1px solid #1e293b;
        color: #cbd5e1;
    }
    .log-table tr.alert-row td { background: #1a0a0f; }
    .log-table tr.normal-row td { background: #0a1a0f; }
    /* Progress bar override */
    .stProgress > div > div > div { background: #f43f5e !important; }
    /* Buttons */
    .stButton > button {
        background: #f43f5e;
        color: #fff;
        border: none;
        border-radius: 6px;
        font-weight: 600;
        letter-spacing: 0.5px;
        transition: background 0.2s;
    }
    .stButton > button:hover { background: #e11d48; }
    /* Frame image border */
    .frame-container {
        border: 1px solid #334155;
        border-radius: 8px;
        overflow: hidden;
        background: #111827;
    }
    .stats-card {
        background: #111827;
        border: 1px solid #1e293b;
        border-radius: 8px;
        padding: 12px 18px;
        text-align: center;
    }
    .stats-card .num  { font-size: 1.6rem; font-weight: 700; color: #f43f5e; }
    .stats-card .lbl  { font-size: 0.72rem; color: #64748b; text-transform: uppercase; letter-spacing: 1px; margin-top: 2px; }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Session state initialisation
# ---------------------------------------------------------------------------
if "session_id"     not in st.session_state: st.session_state.session_id     = None
if "processing"     not in st.session_state: st.session_state.processing     = False
if "done"           not in st.session_state: st.session_state.done           = False
if "alert_log"      not in st.session_state: st.session_state.alert_log      = deque(maxlen=200)
if "total_alerts"   not in st.session_state: st.session_state.total_alerts   = 0
if "total_guns"     not in st.session_state: st.session_state.total_guns     = 0

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
st.sidebar.markdown("## 🔍 Detection Settings")
st.sidebar.divider()
uploaded = st.sidebar.file_uploader(
    "Upload Video",
    type=["mp4", "avi", "mov", "mkv", "webm"],
    help="Select a video file to run gun detection."
)
start_btn = st.sidebar.button("▶  Start Processing", disabled=not uploaded or st.session_state.processing)

st.sidebar.divider()
st.sidebar.markdown("### About")
st.sidebar.caption(
    "Real-time YOLO gun-detection pipeline. "
    "Firearms are detected and annotated on each frame as the video is processed."
)

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
col_title, col_status = st.columns([3, 1])
col_title.markdown("# 🔫 Gun Detection")
col_title.caption("Real-time video surveillance analysis powered by YOLOv8")

status_placeholder  = col_status.empty()
status_placeholder.markdown('<span class="normal-badge">IDLE</span>', unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Main layout placeholders
# ---------------------------------------------------------------------------
progress_bar = st.empty()
cols_main    = st.columns([2, 1])

frame_ph     = cols_main[0].empty()   # live frame image
info_ph      = cols_main[1].empty()   # stats cards

st.divider()
log_header   = st.empty()
log_table_ph = st.empty()

# ---------------------------------------------------------------------------
# Async WebSocket consumer – runs inside Streamlit's event loop
# ---------------------------------------------------------------------------
async def consume_ws(session_id: str):
    url = f"{WS_BASE}/ws/frames/{session_id}"
    async with websockets.connect(url) as ws:
        async for raw in ws:
            msg = json.loads(raw)

            # Terminal signal
            if "status" in msg and msg["status"] in ("done", "error"):
                st.session_state.done       = True
                st.session_state.processing = False
                return

            meta       = msg.get("meta", {})
            frame_b64  = msg.get("frame_b64")

            if not frame_b64:
                continue

            # --- Decode & show frame ---
            img_bytes = base64.b64decode(frame_b64)
            img       = Image.open(BytesIO(img_bytes))
            frame_ph.image(img, width="stretch")

            # --- Update status badge ---
            is_alert = meta.get("status") == "ALERT"
            if is_alert:
                status_placeholder.markdown(
                    '<span class="alert-badge">⚠ ALERT</span>', unsafe_allow_html=True)
            else:
                status_placeholder.markdown(
                    '<span class="normal-badge">✓ NORMAL</span>', unsafe_allow_html=True)

            # --- Progress ---
            pct = meta.get("progress_pct", 0)
            progress_bar.progress(min(pct, 100) / 100, text=f"Processing … {pct}%")

            # --- Accumulate stats ---
            if is_alert:
                st.session_state.total_alerts += 1
            gun_labels = meta.get("gun_detections", [])
            st.session_state.total_guns += len(gun_labels)

            # --- Stats cards ---
            info_ph.markdown(f"""
                <div class="stats-card" style="margin-bottom:10px;">
                    <div class="num">{meta.get('frame_index',0)}<span style="font-size:0.85rem;color:#64748b">/{meta.get('total_frames',0)}</span></div>
                    <div class="lbl">Frames Processed</div>
                </div>
                <div class="stats-card" style="margin-bottom:10px;">
                    <div class="num" style="color:#f59e0b;">{st.session_state.total_alerts}</div>
                    <div class="lbl">Alert Frames</div>
                </div>
                <div class="stats-card">
                    <div class="num" style="color:#8b5cf6;">{st.session_state.total_guns}</div>
                    <div class="lbl">Gun Detections</div>
                </div>
            """, unsafe_allow_html=True)

            # --- Append to log (only alert frames for readability) ---
            if is_alert:
                st.session_state.alert_log.append(meta)

            # --- Render log table ---
            log_header.markdown(f"### 📋 Alert Log  <span style='font-size:0.75rem;color:#64748b;'>({len(st.session_state.alert_log)} alerts)</span>", unsafe_allow_html=True)
            rows = ""
            for entry in list(st.session_state.alert_log)[-30:]:  # last 30
                guns   = ", ".join(entry.get("gun_detections", [])) or "—"
                rows += f"""
                <tr class="alert-row">
                    <td>{entry.get('frame_index','')}</td>
                    <td>{entry.get('status','')}</td>
                    <td>{guns}</td>
                </tr>"""
            table_html = f"""
            <div style="max-height:260px;overflow-y:auto;border-radius:6px;border:1px solid #1e293b;">
                <table class="log-table">
                    <thead><tr>
                        <th>Frame</th><th>Status</th><th>Gun Labels</th>
                    </tr></thead>
                    <tbody>{rows}</tbody>
                </table>
            </div>"""
            log_table_ph.markdown(table_html, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Upload & start handler
# ---------------------------------------------------------------------------
if start_btn and uploaded and not st.session_state.processing:
    # Reset counters
    st.session_state.alert_log.clear()
    st.session_state.total_alerts  = 0
    st.session_state.total_guns    = 0
    st.session_state.done          = False

    # POST to FastAPI
    files = {"file": (uploaded.name, uploaded.getvalue(), "video/mp4")}
    resp  = requests.post(f"{API_BASE}/upload", files=files)
    if resp.status_code == 200:
        data = resp.json()
        st.session_state.session_id = data["session_id"]
        st.session_state.processing = True
        st.sidebar.success("Upload successful — processing started.")

        # Kick off WebSocket consumer
        loop = asyncio.new_event_loop()
        loop.run_until_complete(consume_ws(data["session_id"]))
        loop.close()
    else:
        st.sidebar.error(f"Upload failed: {resp.text}")

# ---------------------------------------------------------------------------
# Post-processing: show download button once done
# ---------------------------------------------------------------------------
if st.session_state.done and st.session_state.session_id:
    progress_bar.progress(1.0, text="✅ Processing complete!")
    status_placeholder.markdown('<span class="normal-badge">✓ DONE</span>', unsafe_allow_html=True)

    dl_url = f"{API_BASE}/download/{st.session_state.session_id}"
    st.sidebar.divider()
    st.sidebar.markdown("### 📥 Output Video")
    # Provide a direct link for download
    st.sidebar.markdown(f'[⬇ Download Annotated Video]({dl_url})', unsafe_allow_html=False)
    st.sidebar.caption("Click to download the fully annotated MP4.")

# ---------------------------------------------------------------------------
# Idle state — show placeholder when nothing is running
# ---------------------------------------------------------------------------
if not st.session_state.processing and not st.session_state.done:
    frame_ph.markdown("""
        <div style="
            border:1px dashed #334155;
            border-radius:8px;
            height:320px;
            display:flex;
            align-items:center;
            justify-content:center;
            color:#475569;
            font-size:0.95rem;
            background:#0f172a;
        ">
            📹 Upload a video and press <strong style="color:#f43f5e;">Start Processing</strong> to begin gun detection.
        </div>
    """, unsafe_allow_html=True)
    log_header.markdown("### 📋 Alert Log  <span style='font-size:0.75rem;color:#64748b;'>(awaiting input)</span>", unsafe_allow_html=True)