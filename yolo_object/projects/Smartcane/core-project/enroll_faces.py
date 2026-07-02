import os
import json
import cv2
import numpy as np
from hailo_arcface import HailoArcFace

HEF_PATH = "/home/smartcane/smartcane_face/models/arcface_mobilefacenet.hef"
KNOWN_DIR = "/home/smartcane/smartcane_face/known_faces"
DB_PATH = "/home/smartcane/smartcane_face/face_db/embeddings.json"

cascade_path ="/usr/share/opencv4/haarcascades/haarcascade_frontalface_default.xml"
detector = cv2.CascadeClassifier(cascade_path)

arcface = HailoArcFace(HEF_PATH)


def detect_largest_face(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    faces = detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(60, 60)
    )

    if len(faces) == 0:
        return None

    # choose largest face
    x, y, w, h = max(faces, key=lambda box: box[2] * box[3])

    # small padding around face
    pad = int(0.15 * max(w, h))
    x1 = max(0, x - pad)
    y1 = max(0, y - pad)
    x2 = min(img.shape[1], x + w + pad)
    y2 = min(img.shape[0], y + h + pad)

    return img[y1:y2, x1:x2]


database = {}

for person_name in os.listdir(KNOWN_DIR):
    person_path = os.path.join(KNOWN_DIR, person_name)

    if not os.path.isdir(person_path):
        continue

    embeddings = []

    print(f"\n[Enroll] Person: {person_name}")

    for filename in os.listdir(person_path):
        if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
            continue

        image_path = os.path.join(person_path, filename)
        img = cv2.imread(image_path)

        if img is None:
            print(f"  Could not read: {filename}")
            continue

        face_crop = detect_largest_face(img)

        if face_crop is None:
            print(f"  No face found: {filename}")
            continue

        embedding = arcface.get_embedding(face_crop)
        embeddings.append(embedding)

        print(f"  Added: {filename}")

    if len(embeddings) == 0:
        print(f"  No valid embeddings for {person_name}")
        continue

    person_embedding = np.mean(embeddings, axis=0)
    person_embedding = person_embedding / np.linalg.norm(person_embedding)

    database[person_name] = person_embedding.tolist()

    print(f"  Saved {len(embeddings)} embeddings for {person_name}")

arcface.close()

os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)

with open(DB_PATH, "w") as f:
    json.dump(database, f, indent=2)

print(f"\nSaved database to: {DB_PATH}")