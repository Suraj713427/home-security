import cv2
import pickle
import numpy as np
from pathlib import Path
from keras_facenet import FaceNet
from mtcnn.mtcnn import MTCNN

# Dynamic path
BASE_DIR = Path(__file__).resolve().parent
KNOWN_VIDEOS_DIR = BASE_DIR / "known_videos"
EMBEDDINGS_FILE = BASE_DIR / "embeddings.pickle"

embedder = FaceNet()
detector = MTCNN()

embeddings_dict = {}

print("🎥 Generating embeddings from videos...")

for video_file in KNOWN_VIDEOS_DIR.iterdir():

    if video_file.suffix.lower() not in [".mp4", ".avi", ".mov", ".mkv"]:
        continue

    person_name = video_file.stem  # filename = person name
    print(f"\n👤 Processing: {person_name}")

    face_embeddings = []

    cap = cv2.VideoCapture(str(video_file))
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        if frame_count % 3 != 0:
            continue

        # Resize for better detection
        frame_resized = cv2.resize(frame, (640, 480))
        rgb = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)

        faces = detector.detect_faces(rgb)

        if not faces:
            continue

        x, y, w, h = faces[0]["box"]
        x, y = abs(x), abs(y)

        face = rgb[y:y+h, x:x+w]

        if face.size == 0:
            continue

        try:
            face = cv2.resize(face, (160, 160))
            emb = embedder.embeddings([face])[0]
            emb = emb / np.linalg.norm(emb)
            face_embeddings.append(emb)
        except:
            continue

    cap.release()

    if face_embeddings:
        embeddings_dict[person_name] = face_embeddings
        print(f"✅ {person_name}: {len(face_embeddings)} embeddings")
    else:
        print(f"❌ No face found for {person_name}")

# Save embeddings
with open(EMBEDDINGS_FILE, "wb") as f:
    pickle.dump(embeddings_dict, f)

print(f"\n💾 Saved embeddings to {EMBEDDINGS_FILE}")