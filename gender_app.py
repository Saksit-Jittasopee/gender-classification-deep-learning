import os
import urllib.request

import cv2
import numpy as np
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image
from torchvision import models

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 1. Streamlit Page Config
st.set_page_config(page_title="Gender Classification", page_icon="🧑‍🤝‍🧑")
st.title("Gender Classification with Deep Learning")
st.write(
    "Picture face detection and gender recognition system using Deep Learning technique. "
    "Built with PyTorch and OpenCV, powered by Streamlit. "
    "Uses OpenCV's DNN Caffe face detector and a fine-tuned MobileNetV2 model trained on "
    "face crops from saadpd's Kaggle Men-Women Classification dataset."
)


# 2. Load Models with Caching
@st.cache_resource
def load_models():
    prototxt_path = os.path.join(BASE_DIR, "deploy.prototxt")
    caffemodel_path = os.path.join(BASE_DIR, "res10_300x300_ssd_iter_140000.caffemodel")
    model_path = os.path.join(BASE_DIR, "men_women_mobilenet.pth")

    prototxt_url = (
        "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt"
    )
    caffemodel_url = (
        "https://raw.githubusercontent.com/opencv/opencv_3rdparty/"
        "dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel"
    )

    if not os.path.exists(prototxt_path):
        urllib.request.urlretrieve(prototxt_url, prototxt_path)
    if not os.path.exists(caffemodel_path):
        urllib.request.urlretrieve(caffemodel_url, caffemodel_path)

    # Load OpenCV DNN face detector with safe fallback to Haar Cascade
    detector_type = "dnn"
    detector = None
    if hasattr(cv2, "dnn") and hasattr(cv2.dnn, "readNetFromCaffe"):
        detector = cv2.dnn.readNetFromCaffe(prototxt_path, caffemodel_path)
    elif hasattr(cv2, "dnn") and hasattr(cv2.dnn, "readNet"):
        try:
            detector = cv2.dnn.readNet(caffemodel_path, prototxt_path)
        except Exception:
            detector = None

    if detector is None:
        detector_type = "haar"
        cascade_path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
        detector = cv2.CascadeClassifier(cascade_path)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = models.mobilenet_v2(weights=None)
    model.classifier[1] = nn.Linear(model.last_channel, 2)

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")

    state_dict = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    return detector_type, detector, model, device


try:
    detector_type, face_detector, gender_model, device = load_models()
except FileNotFoundError:
    st.error("ไม่พบไฟล์ 'men_women_mobilenet.pth' กรุณาตรวจสอบโฟลเดอร์โปรเจกต์")
    st.stop()
except Exception as e:
    st.error(f"เกิดข้อผิดพลาดในการโหลดโมเดล: {e}")
    st.stop()


# 3. Data Transform & Inference Helper (with Horizontal Flip TTA)
data_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def predict_gender(face_rgb, model, transform, device):
    pil_img = Image.fromarray(face_rgb)
    pil_flip = pil_img.transpose(Image.FLIP_LEFT_RIGHT)
    batch = torch.stack([transform(pil_img), transform(pil_flip)]).to(device)

    with torch.no_grad():
        outputs = model(batch)
        probs = F.softmax(outputs, dim=1).mean(dim=0)
        men_prob = probs[0].item()

    return men_prob


def detect_face_boxes(frame, face_conf_threshold=0.6):
    h, w = frame.shape[:2]
    boxes = []

    if detector_type == "dnn":
        blob = cv2.dnn.blobFromImage(
            cv2.resize(frame, (300, 300)),
            1.0,
            (300, 300),
            (104.0, 177.0, 123.0),
        )
        face_detector.setInput(blob)
        detections = face_detector.forward()
        for i in range(detections.shape[2]):
            confidence = float(detections[0, 0, i, 2])
            if confidence > face_conf_threshold:
                box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                boxes.append(tuple(box.astype("int")))
    else:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_detector.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(40, 40),
        )
        for (x, y, fw, fh) in faces:
            boxes.append((x, y, x + fw, y + fh))

    return boxes


def process_frame(frame, face_conf_threshold=0.6, flip_horizontal=False):
    if flip_horizontal:
        frame = cv2.flip(frame, 1)

    h, w = frame.shape[:2]
    boxes = detect_face_boxes(frame, face_conf_threshold=face_conf_threshold)

    results = []

    for (startX, startY, endX, endY) in boxes:
        # Clamp initial box to frame bounds
        startX, startY = max(0, startX), max(0, startY)
        endX, endY = min(w, endX), min(h, endY)
        if endX <= startX or endY <= startY:
            continue

        # Box padding matching training face crops
        pad_w = int((endX - startX) * 0.15)
        pad_h = int((endY - startY) * 0.22)
        startX = max(0, startX - pad_w)
        startY = max(0, startY - pad_h)
        endX = min(w, endX + pad_w)
        endY = min(h, endY + pad_h)

        face_roi = frame[startY:endY, startX:endX]
        if face_roi.size == 0 or face_roi.shape[0] < 10 or face_roi.shape[1] < 10:
            continue

        face_rgb = cv2.cvtColor(face_roi, cv2.COLOR_BGR2RGB)
        men_prob = predict_gender(face_rgb, gender_model, data_transform, device)

        if men_prob >= 0.5:
            label = "Men"
            conf_val = men_prob * 100.0
            color = (255, 0, 0)  # BGR Blue
        else:
            label = "Women"
            conf_val = (1.0 - men_prob) * 100.0
            color = (147, 20, 255)  # BGR Pink

        if conf_val < 60.0:
            label_text = f"Unknown ({conf_val:.0f}%)"
            display_label = "Unknown"
            color = (120, 120, 120)
        else:
            label_text = f"{label} {conf_val:.1f}%"
            display_label = label

        results.append({"label": display_label, "confidence": conf_val})

        cv2.rectangle(frame, (startX, startY), (endX, endY), color, 2)
        text_y = startY - 10 if startY > 25 else startY + 25
        cv2.putText(
            frame,
            label_text,
            (startX, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2,
        )

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return frame_rgb, results


# 4. UI Control
input_mode = st.radio(
    "Choose Input Method",
    ["Webcam", "Upload Image"],
    horizontal=True,
)

image_bytes = None
flip_img = False

if input_mode == "Webcam":
    run_camera = st.checkbox("Open Webcam")
    if run_camera:
        camera_image = st.camera_input("Camera")
        if camera_image is not None:
            image_bytes = camera_image.getvalue()
            flip_img = True
    else:
        st.info(
            "Please check the 'Open Webcam' checkbox to start the camera. "
            "Move your face closer to the webcam for better detection, or switch to 'Upload Image'."
        )
else:
    uploaded_file = st.file_uploader(
        "Upload a photo",
        type=["jpg", "jpeg", "png", "webp"],
    )
    if uploaded_file is not None:
        image_bytes = uploaded_file.getvalue()

# 5. Run Detection & Display Results
if image_bytes is not None:
    file_bytes = np.frombuffer(image_bytes, dtype=np.uint8)
    frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    if frame is None:
        st.error("ไม่สามารถอ่านรูปภาพได้ กรุณาลองใหม่อีกครั้ง")
    else:
        frame_rgb, results = process_frame(frame, face_conf_threshold=0.6, flip_horizontal=flip_img)

        col1, col2 = st.columns([3, 1])
        with col1:
            st.image(frame_rgb, use_container_width=True)

        with col2:
            st.markdown("### Prediction Info")
            if results:
                for idx, res in enumerate(results, start=1):
                    prefix = f"Face {idx} — " if len(results) > 1 else ""
                    st.markdown(
                        f"#### {prefix}Gender: {res['label']}  \n"
                        f"#### Confidence: {res['confidence']:.2f}%"
                    )
            else:
                st.markdown(
                    "#### Gender: No face detected  \n"
                    "#### Confidence: 0.00%"
                )
