import math
import threading
import time

import av
import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageOps
from streamlit_drawable_canvas import st_canvas
from streamlit_webrtc import VideoProcessorBase, webrtc_streamer

from drawing_engine import DrawingEngine, prepare_image, save_sample
from fingertip_gesture import get_fingertip
from hand_segmentation import HandSegmenter
from predictor import load_model, predict

FRAME_WIDTH = 640
CALIBRATION_SECONDS = 3
DEFAULT_ICE_SERVERS = [{"urls": ["stun:stun.l.google.com:19302"]}]


def format_prediction(image):
    label, confidence = predict(image)
    return f"Prediction: {label} ({confidence:.0%})" if label else "Draw a digit (0-9) first"


class AirDrawingProcessor(VideoProcessorBase):
    def __init__(self):
        self.lock = threading.Lock()
        self.segmenter = HandSegmenter()
        self.engine = None
        self.color = (240, 136, 149)
        self.brush = 8
        self.prediction = ""
        self.calibrate_at = None

    def clear(self):
        with self.lock:
            self.prediction = ""
            if self.engine:
                self.engine.clear()

    def calibrate(self):
        with self.lock:
            self.calibrate_at = time.monotonic() + CALIBRATION_SECONDS

    def reset_background(self):
        with self.lock:
            self.calibrate_at = None
            self.segmenter.set_background(None)

    def drawing(self):
        with self.lock:
            return None if self.engine is None else self.engine.mask.copy()

    def recv(self, frame):
        image = cv2.flip(frame.to_ndarray(format="bgr24"), 1)
        height, width = image.shape[:2]
        if width > FRAME_WIDTH:
            image = cv2.resize(image, (FRAME_WIDTH, round(height * FRAME_WIDTH / width)))
        with self.lock:
            output = self._process(image)
        return av.VideoFrame.from_ndarray(output, format="bgr24")

    def _process(self, image):
        height, width = image.shape[:2]
        if self.engine is None or self.engine.mask.shape != (height, width):
            self.engine = DrawingEngine(width, height)
        self.engine.color, self.engine.brush = self.color, self.brush

        if self.calibrate_at is not None:
            remaining = self.calibrate_at - time.monotonic()
            if remaining > 0:
                return _label(image, f"Move your hand out of view: {math.ceil(remaining)}", 40)
            self.segmenter.set_background(image)
            self.calibrate_at = None

        x, y, gesture = get_fingertip(self.segmenter.get_hand_mask(image))
        event = self.engine.update(x, y, gesture)
        if event == "predict":
            self.prediction = format_prediction(self.engine.mask)
        elif event == "clear":
            self.prediction = ""

        output = self.engine.overlay(image)
        if x is not None:
            cv2.circle(output, (x, y), 8, (255, 255, 255) if gesture == "draw" else (60, 60, 240), 2)
        _label(output, self.engine.gesture.upper(), 30)
        if self.prediction:
            _label(output, self.prediction, height - 20)
        return output


def _label(image, text, y):
    cv2.putText(image, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(image, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return image


def ice_servers():
    if st.secrets.load_if_toml_exists() and "ice_servers" in st.secrets:
        return [dict(server) for server in st.secrets["ice_servers"]]
    return DEFAULT_ICE_SERVERS


def show_result(image):
    if image is None:
        st.warning("Start the camera or draw something first")
        return
    st.success(format_prediction(image))
    st.image(prepare_image(image), caption="28x28 model input", width=112)


def sample_saver(image):
    with st.expander("Collect training data"):
        label = st.selectbox("Correct digit", range(10))
        if st.button("Save sample"):
            if image is not None and save_sample(image, label):
                st.success(f"Saved to data/{label}")
            else:
                st.warning("Nothing to save")


def air_mode(color, brush):
    context = webrtc_streamer(
        key="air",
        video_processor_factory=AirDrawingProcessor,
        rtc_configuration={"iceServers": ice_servers()},
        media_stream_constraints={"video": {"width": 640, "height": 480}, "audio": False},
        async_processing=True,
    )
    processor = context.video_processor
    if processor:
        processor.color, processor.brush = color, brush

    predict_column, clear_column, calibrate_column, reset_column = st.columns(4)
    predict_clicked = predict_column.button("Predict", disabled=processor is None)
    if clear_column.button("Clear", disabled=processor is None):
        processor.clear()
    if calibrate_column.button("Calibrate background", disabled=processor is None):
        processor.calibrate()
    if reset_column.button("Reset background", disabled=processor is None):
        processor.reset_background()

    st.caption("1 finger: draw. Fist or 2 fingers: pen up. 3 fingers: predict. "
               "4 fingers or open palm held for 1 second: clear.")
    image = processor.drawing() if processor else None
    if predict_clicked:
        show_result(image)
    sample_saver(image)


def canvas_mode(color, brush):
    eraser = st.toggle("Eraser")
    result = st_canvas(
        stroke_width=brush * 2 if eraser else brush,
        stroke_color="#FFFFFF" if eraser else color,
        background_color="#FFFFFF",
        height=480,
        width=640,
        drawing_mode="freedraw",
        key=f"canvas_{st.session_state.setdefault('canvas_id', 0)}",
        display_toolbar=False,
    )
    image = None
    if result.image_data is not None and np.any(result.image_data[:, :, 3]):
        image = cv2.cvtColor(result.image_data.astype(np.uint8), cv2.COLOR_RGBA2BGRA)

    predict_column, clear_column = st.columns(2)
    predict_clicked = predict_column.button("Predict")
    if clear_column.button("Clear"):
        st.session_state.canvas_id += 1
        st.rerun()
    if predict_clicked:
        show_result(image)
    sample_saver(image)


def upload_mode():
    uploaded = st.file_uploader("Image of one handwritten digit", type=["png", "jpg", "jpeg"])
    if not uploaded:
        return
    picture = ImageOps.exif_transpose(Image.open(uploaded)).convert("RGBA")
    image = cv2.cvtColor(np.array(picture), cv2.COLOR_RGBA2BGRA)
    st.image(picture, width=320)
    if st.button("Predict"):
        show_result(image)
    sample_saver(image)


def main():
    st.set_page_config(page_title="AirScribe", layout="centered")
    load_model()
    st.title("AirScribe")
    st.write("Draw a digit in the air, on the canvas, or upload a photo.")

    mode = st.sidebar.radio("Input", ["Air drawing", "Canvas", "Upload image"])
    color = st.sidebar.color_picker("Pen color", "#9588F0")
    brush = st.sidebar.slider("Brush size", 2, 30, 8)

    if mode == "Air drawing":
        rgb = tuple(int(color[i:i + 2], 16) for i in (1, 3, 5))
        air_mode(rgb[::-1], brush)
    elif mode == "Canvas":
        canvas_mode(color, brush)
    else:
        upload_mode()


if __name__ == "__main__":
    main()
