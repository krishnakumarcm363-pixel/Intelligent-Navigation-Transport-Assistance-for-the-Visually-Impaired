import cv2
import pyttsx3
import time
from pathlib import Path
from ultralytics import YOLO

# Project root
BASE_DIR = Path(__file__).resolve().parent.parent

# Load YOLO11s
model = YOLO(str(BASE_DIR / "yolo11s.pt"))

# Voice engine
engine = pyttsx3.init()
engine.setProperty("rate", 160)

# Voice control
last_spoken = 0
VOICE_COOLDOWN = 5

# Open laptop camera
cap = cv2.VideoCapture(0)

while True:

    success, frame = cap.read()

    if not success:
        print("Camera could not be accessed.")
        break

    # Detect objects
    results = model.predict(
        source=frame,
        conf=0.50,
        verbose=False
    )

    annotated_frame = frame.copy()

    for result in results:

        for box in result.boxes:

            class_id = int(box.cls[0])
            class_name = model.names[class_id]
            confidence = float(box.conf[0])

            # Detect only bus
            if class_name != "bus":
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # Draw bus box
            cv2.rectangle(
                annotated_frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            label = f"BUS {confidence:.2f}"

            cv2.putText(
                annotated_frame,
                label,
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            # Voice alert
            current_time = time.time()

            if current_time - last_spoken > VOICE_COOLDOWN:

                message = "Bus detected."

                print("VOICE:", message)

                engine.say(message)
                engine.runAndWait()

                last_spoken = current_time

    cv2.imshow(
        "Bus Detection",
        annotated_frame
    )

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()