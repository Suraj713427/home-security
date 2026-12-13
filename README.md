**Smart Home Security System (Identity Defenders)**

A real-time AI facial recognition home security system built with **Python**, **MTCNN**, **FaceNet**, **OpenCV**, and **Firebase**, featuring live webcam intruder detection, encrypted face-embedding verification, web monitoring, and instant **Telegram** alerts.

---

**Key Features**

* **Real-Time Face Recognition:** Detects and verifies authorized household members using MTCNN for face detection and FaceNet for 512-dimensional face embeddings.
* **Intruder Detection & Capture:** Automatically flags unrecognized faces, saves snapshots locally, and triggers real-time security alerts.
* **Telegram Alert Integration:** Sends instant notifications with captured intruder images directly to your Telegram account.
* **Web Monitoring Interface:** Includes a lightweight `web` interface for viewing system status and security logs.
* **Cloud & Hardware Ready:** Integrates with Firebase for real-time logging and supports IoT extensions such as ESP32-controlled smart door locks.

---

**System Pipeline**

* **Input:** Live webcam feed monitors the entry point continuously.
* **Detection & Recognition:** MTCNN locates faces in each frame and FaceNet compares embeddings against authorized profiles (`embeddings.pickle`).
* **Verification & Action:**
  * **Authorized Person:** Logs entry event and grants access.
  * **Unknown Person:** Captures the face image, records the event in system logs, and sends an instant alert via Telegram.

---

**Project Structure**

* `main.py` — Core real-time face recognition, intruder detection, and alert pipeline
* `generate_embeddings.py` — Extracts and saves FaceNet embeddings from authorized training videos
* `load.py` — Loads model weights, embeddings, and system configurations
* `web` — Web interface files for monitoring and alerts
* `requirements.txt` — Python dependencies
* `.gitignore` — Excludes virtual environments, training videos, captured face images, logs, and Firebase credentials

---


  git clone [https://github.com/Suraj713427/home-security.git](https://github.com/Suraj713427/home-security.git)
  cd home-security
