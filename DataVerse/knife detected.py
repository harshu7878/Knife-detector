from ultralytics import YOLO
import cv2
import time

# -----------------------------
# Load YOLO model
# -----------------------------
model = YOLO("yolo11m.pt")  # Replace with your trained model path if needed
class_names = model.names  # Get class names from the model

# -----------------------------
# Webcam setup
# -----------------------------
cap = cv2.VideoCapture(0)  # 0 = default webcam
if not cap.isOpened():
    raise Exception("Could not open webcam.")

# Optional: set resolution for faster processing
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

print("✅ Webcam started. Press 'q' to quit.")

# -----------------------------
# Detection loop
# -----------------------------
while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Failed to grab frame from webcam.")
        break

    start_time = time.time()
    
    # Run YOLO detection
    results = model(frame, verbose=False)
    detections = results[0].boxes

    # Filter only desired classes (knife or gun)
    filtered = []
    for box in detections:
        cls_id = int(box.cls[0])
        cls_name = class_names[cls_id].lower()
        if cls_name in ["knife", "gun"]:
            filtered.append((box, cls_name))

    # Draw bounding boxes and check for knife detection
    annotated = frame.copy()
    knife_detected = False  # Flag to track knife presence

    for box, name in filtered:
        xyxy = box.xyxy[0].cpu().numpy().astype(int)
        color = (0, 0, 255) if name == "knife" else (255, 0, 0) if name == "gun" else (0, 255, 0)
        cv2.rectangle(annotated, (xyxy[0], xyxy[1]), (xyxy[2], xyxy[3]), color, 2)
        cv2.putText(annotated, name, (xyxy[0], xyxy[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        
        # If a knife is detected
        if name == "knife":
            knife_detected = True

    # Print message if knife detected
    if knife_detected:
        print("⚠️ Knife is detected!")

    # Show inference time
    inference_time = (time.time() - start_time) * 1000
    cv2.putText(annotated, f"Inference: {int(inference_time)}ms", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    # Display output
    cv2.imshow("Weapon Detection", annotated)

    # Exit on 'q' key press or window close
    if (cv2.waitKey(1) & 0xFF == ord('q')) or cv2.getWindowProperty("Weapon Detection", cv2.WND_PROP_VISIBLE) < 1:
        print("🛑 Webcam closed manually.")
        break

# -----------------------------
# Cleanup
# -----------------------------
cap.release()
cv2.destroyAllWindows()
print("✅ Program terminated cleanly.")
