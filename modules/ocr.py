import cv2
import easyocr

# Create OCR reader
reader = easyocr.Reader(['en'])

# Open laptop camera
cap = cv2.VideoCapture(0)

while True:

    success, frame = cap.read()

    if not success:
        print("Camera could not be accessed.")
        break

    # Read text from camera frame
    results = reader.readtext(frame)

    for (bbox, text, confidence) in results:

        if confidence > 0.40:

            print("TEXT:", text)
            print("CONFIDENCE:", round(confidence, 2))

            # Get bounding box coordinates
            points = [(int(point[0]), int(point[1])) for point in bbox]

            cv2.polylines(
                frame,
                [__import__('numpy').array(points)],
                True,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                text,
                points[0],
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

    cv2.imshow("OCR Bus Number Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()