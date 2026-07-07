from ultralytics import YOLO
import cv2

# Load your trained model
model = YOLO("runs/detect/train/weights/best.pt")

# Open webcam
cap = cv2.VideoCapture(0)

# Optional: Set webcam resolution
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# Create a resizable window
cv2.namedWindow("Face Mask Detection", cv2.WINDOW_NORMAL)
cv2.setWindowProperty(
    "Face Mask Detection",
    cv2.WND_PROP_FULLSCREEN,
    cv2.WINDOW_FULLSCREEN
)

while True:
    ret, frame = cap.read()

    if not ret:
        break

    # Resize frame (optional)
    frame = cv2.resize(frame, (1280, 720))

    # Detect objects
    results = model(frame)

    # Draw results on image
    annotated_frame = results[0].plot()

    # Show webcam
    cv2.imshow("Face Mask Detection", annotated_frame)

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Release webcam
cap.release()
cv2.destroyAllWindows()