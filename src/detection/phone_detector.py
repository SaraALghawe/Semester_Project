from ultralytics import YOLO
import cv2

model = YOLO("models/yolov8n.pt")

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame)

    phone_detected = False

    for box in results[0].boxes:
        cls = int(box.cls[0])
        class_name = model.names[cls]

        if class_name == "cell phone":
            phone_detected = True

    annotated_frame = results[0].plot()

    if phone_detected:
        cv2.putText(
            annotated_frame,
            "PHONE DETECTED!",
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            2
        )

    cv2.imshow("Phone Detection", annotated_frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()