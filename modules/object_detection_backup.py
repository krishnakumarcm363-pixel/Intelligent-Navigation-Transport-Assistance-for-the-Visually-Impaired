import cv2
from ultralytics import YOLO

# Import project settings
from config.settings import (
    YOLO_MODEL,
    CONFIDENCE_THRESHOLD,
    IMPORTANT_OBJECTS,
    CAMERA_INDEX
)

# Load YOLO Model
model = YOLO(YOLO_MODEL)

# Open Camera
cap = cv2.VideoCapture(CAMERA_INDEX)

while True:

    success, frame = cap.read()

    if not success:
        break

    # Run YOLO
    results = model.predict(
        source=frame,
        conf=CONFIDENCE_THRESHOLD,
        verbose=False
    )

    annotated_frame = frame.copy()

    # Read detections
    for result in results:

        boxes = result.boxes

        for box in boxes:

            cls = int(box.cls[0])

            class_name = model.names[cls]

            # Ignore unwanted objects
            if class_name not in IMPORTANT_OBJECTS:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            confidence = float(box.conf[0])

            label = f"{class_name} {confidence:.2f}"

            cv2.rectangle(
                annotated_frame,
                (x1, y1),
                (x2, y2),
                (0,255,0),
                2
            )

            cv2.putText(
                annotated_frame,
                label,
                (x1, y1-10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0,255,0),
                2
            )

    cv2.imshow("AI Smart Navigation", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
