import serial
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import cv2
import time
import pickle
import numpy as np
import requests
import threading
from pathlib import Path
from datetime import datetime, timedelta
from flask import Flask, Response, jsonify, send_from_directory

from keras_facenet import FaceNet
from mtcnn.mtcnn import MTCNN

# ---------------- CONFIG ----------------

PROJECT_ROOT = Path(__file__).parent.resolve()

WEB_DIR = PROJECT_ROOT / "web"
EMBEDDINGS_FILE = PROJECT_ROOT / "embeddings.pickle"
UNKNOWN_DIR = PROJECT_ROOT / "unknown_faces"

UNKNOWN_DIR.mkdir(exist_ok=True)

SIM_THRESHOLD = 0.60
SEND_INTERVAL = timedelta(seconds=10)

PREFERRED_CAMERA_INDEX = 0
DETECT_DOWNSCALE = 0.4  # Adjusted based on your scaling preference

BOT_TOKEN = "7952627196:AAGqlheIjQ3NcBOXsmoTk-94vNLhziHKywA"
USER_ID = "1846852657"

# ---------------- ESP32 SERIAL ----------------
# The connection is established once here to prevent resetting the ESP32
# every time a face is recognized.

try:
    arduino = serial.Serial()
    arduino.port = 'COM11'
    arduino.baudrate = 115200
    arduino.timeout = 1
    
    # Prevent ESP32 from auto-resetting when Python connects
    arduino.setDTR(False)
    arduino.setRTS(False)
    
    arduino.open()
    time.sleep(2)
    
    # Flush any junk data out of the line
    arduino.reset_input_buffer()
    arduino.reset_output_buffer()
    
    print("ESP32 Connected on COM11")

except Exception as e:
    print("ESP32 error:", e)
    arduino = None

app = Flask(
    __name__,
    static_folder=str(WEB_DIR),
    static_url_path=""
)

# ---------------- MODELS ----------------

print("Loading models...")

embedder = FaceNet()
detector = MTCNN()

print("Models loaded.")

# ---------------- LOAD EMBEDDINGS ----------------

if not EMBEDDINGS_FILE.exists():
    print(f"\nERROR: Embedding file not found:\n{EMBEDDINGS_FILE}")
    print("\nRun:")
    print("python generate_embeddings.py")
    exit()

with open(EMBEDDINGS_FILE, "rb") as f:
    raw = pickle.load(f)

known_faces = {}

for name, emb_list in raw.items():
    processed = []
    for emb in emb_list:
        arr = np.asarray(
            emb,
            dtype=np.float32
        ).flatten()

        norm = np.linalg.norm(arr)

        if norm == 0:
            continue

        arr = arr / norm
        processed.append(arr)

    known_faces[name] = processed

print("Loaded faces:", list(known_faces.keys()))

# ---------------- STATE ----------------

camera = None
camera_running = False

current_frame = None
frame_lock = threading.Lock()

last_box = (0,0,0,0)
last_name = "None"
last_confidence = "0%"
last_status = "System Ready"

last_sent_time = datetime.min
last_door_action = datetime.min

stop_event = threading.Event()

# ---------------- TELEGRAM ----------------

def send_telegram(path):
    def _send():
        try:
            url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendPhoto"
            with open(path, "rb") as ph:
                requests.post(
                    url,
                    data={
                        "chat_id": USER_ID,
                        "caption":"🚨 Be Aware ! Unknown Person Noticed Infront of your House"
                    },
                    files={
                        "photo": ph
                    }
                )
        except Exception as e:
            print("Telegram error:", e)

    threading.Thread(
        target=_send,
        daemon=True
    ).start()

# ---------------- RECOGNITION THREAD ----------------

def recognition():
    global camera
    global current_frame
    global last_name
    global last_status
    global last_box
    global last_confidence
    global last_sent_time
    global last_door_action

    frame_count = 0
    last_person = None

    while True:

        if stop_event.is_set():
            time.sleep(0.1)
            continue

        if not camera_running or camera is None:
            time.sleep(0.1)
            continue

        ret, frame = camera.read()

        if not ret:
            continue

        # Always update display frame for smooth video UI!
        with frame_lock:
            current_frame = frame.copy()

        frame_count += 1

        # Run AI every 8 frames only
        if frame_count % 8 != 0:
            continue

        h, w = frame.shape[:2]

        small = cv2.resize(
            frame,
            (
                int(w * DETECT_DOWNSCALE),
                int(h * DETECT_DOWNSCALE)
            )
        )

        rgb = cv2.cvtColor(
            small,
            cv2.COLOR_BGR2RGB
        )

        try:
            faces = detector.detect_faces(rgb)
        except:
            faces=[]

        if len(faces)==0:
            last_name="None"
            last_status="Scanning..."
            last_box=(0,0,0,0)
            last_person = None  # Reset so it can trigger again when someone walks back
            continue

        x,y,wf,hf=faces[0]["box"]

        scale = 1.0 / DETECT_DOWNSCALE

        x=int(x*scale)
        y=int(y*scale)
        wf=int(wf*scale)
        hf=int(hf*scale)

        x=max(0,x)
        y=max(0,y)

        face = frame[
            y:y+hf,
            x:x+wf
        ]

        if face.size==0:
            continue

        try:
            face=cv2.resize(
                face,
                (160,160)
            )

            emb=embedder.embeddings([face])[0]
            emb=emb/np.linalg.norm(emb)

        except Exception as e:
            print("Face processing:", e)
            continue

        best_name="Unknown"
        best_sim=0

        for name, emb_list in known_faces.items():
            for known_emb in emb_list:
                sim=float(
                    np.dot(
                        emb,
                        known_emb
                    )
                )

                if sim>best_sim:
                    best_sim=sim
                    best_name=name

        if best_sim<SIM_THRESHOLD:
            best_name="Unknown"

        last_name=best_name
        last_confidence=f"{best_sim*100:.2f}%"
        last_box=(x,y,wf,hf)

        # ---------------- AUTO LOCK / UNLOCK ----------------

        if best_name == "Unknown":
            last_status = "🚨 Intruder"

            # Only trigger lock command if state changed to Unknown
            if last_person != "Unknown":
                try:
                    if arduino:
                        arduino.write(b'0\n')
                        print("Door Locked")
                except Exception as e:
                    print(e)
            
            last_person = "Unknown"

            # Continue to send Telegram alerts if intruder stays based on interval
            if datetime.now()-last_sent_time > SEND_INTERVAL:
                path = UNKNOWN_DIR / f"u_{int(time.time())}.jpg"
                cv2.imwrite(str(path), frame)
                send_telegram(str(path))
                last_sent_time = datetime.now()

        else:
            last_status = f"✅ {best_name}"

            # Trigger unlock if state changed to this specific known person
            if last_person != best_name:
                try:
                    if arduino:
                        # Send UNLOCK command only if the recognized name is authorized
                        if best_name in ["Suraj", "Kinshuk"]:
                            arduino.write(b'UNLOCK\n') 
                            print(f"Match Found: {best_name}. Door Unlocked!")
                        else:
                            print(f"Match Found: {best_name}. No unlock access.")
                except Exception as e:
                    print(e)
                
                last_person = best_name

        time.sleep(0.01)

threading.Thread(
    target=recognition,
    daemon=True
).start()

# ---------------- ROUTES ----------------

@app.route("/")
def index():
    return send_from_directory(
        str(WEB_DIR),
        "index.html"
    )

@app.route("/video")
def video():
    def gen():
        while True:
            with frame_lock:
                frame = current_frame.copy() if current_frame is not None else None

            if frame is None:
                time.sleep(0.03)
                continue

            x,y,w,h=last_box

            if w>0:
                color=(0,255,0)

                if last_name=="Unknown":
                    color=(0,0,255)

                cv2.rectangle(
                    frame,
                    (x,y),
                    (x+w,y+h),
                    color,
                    2
                )

                cv2.putText(
                    frame,
                    last_name,
                    (x,y-10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    color,
                    2
                )

            _,jpg=cv2.imencode(
                ".jpg",
                frame
            )

            yield(
                b'--frame\r\n'
                b'Content-Type: image/jpeg\r\n\r\n'
                + jpg.tobytes()
                + b'\r\n'
            )

    return Response(
        gen(),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )

@app.route("/start")
def start():
    global camera
    global camera_running

    if camera_running:
        return jsonify({
            "msg":"Already running"
        })

    stop_event.clear()

    camera=cv2.VideoCapture(
        PREFERRED_CAMERA_INDEX
    )

    camera.set(cv2.CAP_PROP_FRAME_WIDTH,640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT,480)
    camera.set(cv2.CAP_PROP_BUFFERSIZE,1)

    if not camera.isOpened():
        return jsonify({
            "msg":"Camera failed"
        })

    camera_running=True
    print("Camera Started")

    return jsonify({
        "msg":"Camera started"
    })

@app.route("/stop")
def stop():
    global camera_running
    global camera
    global current_frame

    camera_running=False
    stop_event.set()
    time.sleep(0.3)

    if camera is not None:
        camera.release()
        camera=None

    with frame_lock:
        current_frame=None

    return jsonify(
        {
            "msg":"Camera stopped"
        }
    )

@app.route("/status")
def status():
    return jsonify(
        {
            "name":last_name,
            "status":last_status,
            "confidence":last_confidence
        }
    )

# ---------------- MANUAL LOCK/UNLOCK ----------------

@app.route("/lock")
def lock():
    try:
        if arduino:
            arduino.write(b'0\n')

        return jsonify(
            {
                "status":"Door Locked"
            }
        )
    except Exception as e:
        return jsonify(
            {
                "status":str(e)
            }
        )

@app.route("/unlock")
def unlock():
    try:
        if arduino:
            arduino.write(b'UNLOCK\n')

        return jsonify(
            {
                "status":"Door Unlocked"
            }
        )
    except Exception as e:
        return jsonify(
            {
                "status":str(e)
            }
        )

if __name__=="__main__":
    print("\nServer running:")
    print("http://127.0.0.1:5000\n")

    app.run(
        host="0.0.0.0",
        port=5000,
        debug=False
    )