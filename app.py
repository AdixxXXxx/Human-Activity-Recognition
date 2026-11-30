from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

import av
import cv2
import streamlit as st
from streamlit_webrtc import webrtc_streamer
from ultralytics import YOLO


st.set_page_config(page_title="Motion Lab · Activity recognition", page_icon="◉", layout="wide")
st.markdown("""
<style>
.block-container {max-width:1180px;padding-top:2.5rem}
.motion-banner {background:#142d29;color:#fff9e7;border-radius:22px;position:relative;
overflow:hidden;padding:clamp(26px,5vw,64px);margin-bottom:1.4rem}
.motion-banner h1 {color:#fff9e7;font-family:Georgia,serif;font-weight:500;
font-size:clamp(46px,7vw,88px);letter-spacing:-.055em;line-height:1.05;margin:0;padding:0}
.motion-banner p {position:relative;max-width:65%;margin:14px 0 0;color:#d7e9d9;font-size:16px}
.motion-banner:after {content:"";position:absolute;width:45%;height:240%;right:-12%;top:-72%;
transform:rotate(26deg);border-radius:48%;border:2px solid #a8c96d;
box-shadow:0 0 0 10px #142d29,0 0 0 12px #819e59,0 0 0 22px #142d29,
0 0 0 24px #718c50,0 0 0 34px #142d29,0 0 0 36px #5e7946}
.motion-banner h1,.motion-banner p {position:relative;z-index:1}
.stButton button[kind="primary"] {background:#24584b;border-color:#24584b;color:white;border-radius:10px}
[data-testid="stFileUploaderDropzone"] {border:1px dashed #789788;border-radius:14px}
.score {display:grid;grid-template-columns:1fr 1fr;gap:8px}
.score div {padding:12px;background:#e8efe6;border-radius:10px;color:#203d34}
.score strong {display:block;font-size:1.35rem}
.score small {font-size:.82rem}
@media(max-width:600px){.motion-banner p{max-width:78%}.motion-banner:after{right:-27%}}
</style>
<header class="motion-banner"><h1>Motion Lab</h1>
<p>Recognize human activity in an uploaded clip or a live camera feed.</p></header>
""", unsafe_allow_html=True)

WEIGHTS = Path(__file__).with_name("best.pt")


@st.cache_resource
def load_model(path, modified):
    return YOLO(path), Lock()


if not WEIGHTS.exists():
    st.error("Place your trained best.pt next to app.py, then refresh.")
    st.stop()

model, inference_lock = load_model(str(WEIGHTS), WEIGHTS.stat().st_mtime_ns)
workspace, controls = st.columns([2, 1], gap="large")
with controls:
    with st.container(border=True):
        st.subheader("Detection settings")
        cutoff = st.slider("Minimum confidence", 5, 95, 35, format="%d%%") / 100
        st.caption("Raise the threshold to hide lower-confidence predictions.")
        st.markdown("**Recognized activities**")
        st.write(" · ".join(str(name).capitalize() for name in model.names.values()))
    with st.expander("Model performance"):
        st.caption("YOLO11s · Reported POLAR test results after 35 epochs")
        st.markdown('<div class="score">' + "".join(
            f"<div><strong>{value}</strong><small>{name}</small></div>"
            for name, value in [("mAP50","92.94%"),("mAP50–95","61.81%"),
                                ("Precision","86.69%"),("Recall","87.18%")]
        ) + "</div>", unsafe_allow_html=True)


def predict(frame):
    with inference_lock:
        return model.predict(frame, conf=cutoff, verbose=False)[0]


def live_frame(frame):
    result = predict(frame.to_ndarray(format="bgr24"))
    return av.VideoFrame.from_ndarray(result.plot(), format="bgr24")


def analyze(clip, progress):
    seen = set()
    frames = 0
    with TemporaryDirectory() as folder:
        source = Path(folder) / ("input" + Path(clip.name).suffix)
        source.write_bytes(clip.getbuffer())
        target = Path(folder) / "annotated.mp4"
        capture = cv2.VideoCapture(str(source))
        try:
            ok, frame = capture.read()
            if not ok:
                raise ValueError("No readable frames. Try an H.264 MP4 clip.")
            fps = capture.get(cv2.CAP_PROP_FPS)
            rate = Fraction(str(fps if 0 < fps < 1000 else 25)).limit_denominator(1001)
            total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            height, width = frame.shape[:2]
            with av.open(str(target), mode="w") as output:
                stream = output.add_stream("libx264", rate=rate)
                stream.width, stream.height = width + width % 2, height + height % 2
                stream.pix_fmt = "yuv420p"
                stream.options = {"preset": "veryfast"}
                while ok:
                    result = predict(frame)
                    seen.update(result.names[int(i)] for i in result.boxes.cls.tolist())
                    marked = cv2.copyMakeBorder(result.plot(), 0, height % 2, 0,
                                                width % 2, cv2.BORDER_REPLICATE)
                    for packet in stream.encode(av.VideoFrame.from_ndarray(marked, format="bgr24")):
                        output.mux(packet)
                    frames += 1
                    if frames == 1 or frames % 10 == 0:
                        progress.progress(min(frames / total, 1.0) if total > 0 else 0.0,
                                          text=f"Analyzing frame {frames:,}")
                    ok, frame = capture.read()
                for packet in stream.encode():
                    output.mux(packet)
            return target.read_bytes(), frames, sorted(seen)
        finally:
            capture.release()


with workspace:
    with st.container(border=True):
        st.subheader("Activity recognition")
        mode = st.radio("Input source", ["Upload video", "Live camera"], horizontal=True)
        if mode == "Live camera":
            st.caption("Select Start and allow camera access. Keep your full body in view.")
            webrtc_streamer(
                key="motion-camera",
                video_frame_callback=live_frame,
                rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
                media_stream_constraints={"video": True, "audio": False},
            )
        else:
            clip = st.file_uploader("Choose a video", type=["mp4","mov","avi","mkv"])
            key = (clip.file_id, cutoff) if clip is not None else None
            if st.session_state.get("clip_key") != key:
                st.session_state.pop("result", None)
                st.session_state.clip_key = key
            if st.button("Analyze video", type="primary", disabled=clip is None):
                bar = st.progress(0, text="Opening video")
                try:
                    st.session_state.result = analyze(clip, bar)
                except Exception as exc:
                    st.error(f"Video analysis failed. {exc}")
                finally:
                    bar.empty()
            if "result" in st.session_state:
                video, frames, seen = st.session_state.result
                st.video(video)
                st.caption(f"{frames:,} frames analyzed · Silent annotated video")
                st.write("Detected activities", ", ".join(seen) or "None above the threshold")
                st.download_button("Download annotated MP4", video, "motion-lab.mp4", "video/mp4")
