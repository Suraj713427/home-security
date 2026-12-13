import os
import cv2
import base64
import pickle
import numpy as np
import requests
from pathlib import Path
from datetime import datetime, timedelta
from keras_facenet import FaceNet
from mtcnn.mtcnn import MTCNN

from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

# ============ Configuration ====================
PROJECT_ROOT = Path(r'E:/Dept_Project_2K25')
EMBEDDINGS_FILE = PROJECT_ROOT / "embeddings.pickle"
UNKNOWN_FACES_DIR = PROJECT_ROOT / "unknown_faces"
UNKNOWN_FACES_DIR.mkdir(parents=True, exist_ok=True)

BOT_TOKEN = '7952627196:AAGqlheIjQ3NcBOXsmoTk-94vNLhziHKywA'
USER_ID = '1846852657'
SEND_INTERVAL = timedelta(seconds=20)
last_sent_time = datetime.min

print("🚀 Starting Face Recognition System (ECC + Telegram)")

# ============ Camera Setup ======================
def find_working_camera(max_index=3):
    for i in range(max_index + 1):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            print(f"✅ Found camera at index {i}")
            return cap
        cap.release()
    raise RuntimeError("❌ No camera found")

cap = find_working_camera()
embedder = FaceNet()
detector = MTCNN()

# ========== ECC Key Agreement + AES Encryption ==========
private_key = ec.generate_private_key(ec.SECP256R1())
esp32_public_key = private_key.public_key()  # ⚠️ Replace with ESP32 key
shared_key = private_key.exchange(ec.ECDH(), esp32_public_key)

aes_key = HKDF(
    algorithm=hashes.SHA256(),
    length=32,
    salt=None,
    info=b'handshake data'
).derive(shared_key)

def ecc_encrypt_command(command: str):
    iv = os.urandom(12)
    encryptor = Cipher(algorithms.AES(aes_key), modes.GCM(iv)).encryptor()
    ciphertext = encryptor.update(command.encode()) + encryptor.finalize()
    return base64.b64encode(iv + encryptor.tag + ciphertext).decode()

# ============== Load Known Embeddings ====================
try:
    with open(EMBEDDINGS_FILE, "rb") as f:
        known_faces = pickle.load(f)
    print("✅ Loaded known face embeddings from videos.")
except Exception as e:
    print(f"❌ Failed to load embeddings: {e}")
    exit()

# ============== Cosine Similarity =========================
def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

# ============== Telegram Alert ============================
def send_telegram_alert(image_path):
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendPhoto"
    with open(image_path, 'rb') as photo:
        response = requests.post(url, data={
            'chat_id': USER_ID,
            'caption': '⚠️ Unknown Person detected in front of your house!'
        }, files={'photo': photo})
        if response.status_code == 200:
            print("📤 Telegram alert sent.")
        else:
            print("⚠️ Telegram failed:", response.text)

# ============== Main Loop ================================
print("🟢 Running face recognition. Press 'q' to exit.")
while True:
    ret, frame = cap.read()
    if not ret:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    faces = detector.detect_faces(rgb)

    for face in faces:
        x, y, w, h = face['box']
        x, y = max(0, x), max(0, y)
        face_crop = rgb[y:y + h, x:x + w]

        try:
            resized_face = cv2.resize(face_crop, (160, 160))
            embedding = embedder.embeddings([resized_face])[0]
            embedding = embedding / np.linalg.norm(embedding)
        except Exception as e:
            print(f"❌ Error processing face: {e}")
            continue

        label = "Unknown"
        max_sim = 0.0
        for name, known_emb in known_faces.items():
            sim = cosine_similarity(embedding, known_emb)
            if sim > 0.6 and sim > max_sim:
                label = f"{name} ({sim:.2f})"
                max_sim = sim

        if label == "Unknown":
            if datetime.now() - last_sent_time > SEND_INTERVAL:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                unknown_path = UNKNOWN_FACES_DIR / f"unknown_{timestamp}.jpg"
                cv2.imwrite(str(unknown_path), cv2.cvtColor(face_crop, cv2.COLOR_RGB2BGR))
                send_telegram_alert(str(unknown_path))
                encrypted_command = ecc_encrypt_command("lock")
                print(f"🔒 Encrypted LOCK command: {encrypted_command}")
                last_sent_time = datetime.now()
        else:
            encrypted_command = ecc_encrypt_command("unlock")
            print(f"🔓 Encrypted UNLOCK command: {encrypted_command}")

        color = (0, 255, 0) if label != "Unknown" else (0, 0, 255)
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        cv2.putText(frame, label, (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    cv2.imshow("Face Recognition", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("👋 Exiting...")
        break

cap.release()
cv2.destroyAllWindows()
