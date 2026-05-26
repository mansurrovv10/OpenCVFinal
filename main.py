import cv2
from ultralytics import YOLO
import streamlit as st
import time
import numpy as np
import tempfile

st.title("Yolo11 + Streamlit + OpenCV")

st.sidebar.header("Menu")
model_name = st.sidebar.selectbox("Choose a model", ["yolov8n.pt", "yolo11n.pt"])
conf_value = st.sidebar.slider("Accuracy",0.10,0.95,0.5,0.05)
type_button = st.sidebar.radio("Types:",["Video","Image","Camera"])
start_button = st.sidebar.button("Start")

model = YOLO(model_name)
all_classes = list(model.names.values())

select_class = st.sidebar.multiselect("Choose a model",
                all_classes, default=["person","car"])

st.sidebar.info(f"Chosen classes: {len(select_class)}")


def check_frame(frame):
    result = model(frame,stream=True,conf=conf_value,verbose=False)

    counts = {}
    for i in result:
        for n in i.boxes:
            cls = int(n.cls[0])
            conf = round(float(n.conf[0]) * 100)
            label = model.names[cls]
            counts[label] = counts.get(label,0) + 1



            if label not in select_class:
                continue
            x,y,w,h = map(int,n.xyxy[0])
            cv2.rectangle(frame,(x,y),(w,h),(0,255,0),2)
            cv2.putText(frame,f"{label},{conf}%",(x,y -10),
                    cv2.FONT_HERSHEY_SIMPLEX,1,(255,0,0),2)

    return frame,counts

if type_button == "Image":
    image_file = st.file_uploader("Install Image",type=["png","jpg","jpeg"])
    if image_file and start_button:
        image_bytes = np.asarray(bytearray(image_file.read()), dtype=np.uint8)
        frame = cv2.imdecode(image_bytes, cv2.IMREAD_COLOR)
        frame_class, counts = check_frame(frame)
        frame_rgb = cv2.cvtColor(frame_class, cv2.COLOR_BGR2RGB)
        st.image(frame_rgb, caption="Result Yolo model", use_container_width=True)
        st.write(f"Founded object: {sum(counts.values())}")
        st.json(counts)
elif type_button == "Video":
        video_file = st.file_uploader("Install Video",type=["mp4"])
        if video_file and start_button:
            temp_file = tempfile.NamedTemporaryFile(delete=False)
            temp_file.write(video_file.read())
            cap = cv2.VideoCapture(temp_file.name)

            check_video = st.empty()

            total_counts = {}

            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                frame_class,counts = check_frame(frame)
                frame_rgb = cv2.cvtColor(frame_class, cv2.COLOR_BGR2RGB)
                check_video.image(frame_rgb)


            cap.release()
            st.write(f"Founded object: {sum(total_counts.values())}")
            st.json(total_counts)


elif type_button == "Camera" and start_button:
    cap = cv2.VideoCapture(0)
    start_fps = 0
    info_video = st.empty()
    check_video = st.empty()

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            st.warning("Camera failed")
            break
        frame_class,counts = check_frame(frame)
        end_fps = time.time()
        fps = 1/(end_fps-start_fps) if start_fps != 0 else 0
        start_fps = end_fps

        frame_rgb = cv2.cvtColor(frame_class, cv2.COLOR_BGR2RGB)
        check_video.image(frame_rgb)


        info_video.markdown(f"FPS{fps:.2f}, Objects: {sum(counts.values())}")

        cv2.imshow("Frame", frame_rgb)

    cap.release()

else:
    st.info("Choose a type of image")





