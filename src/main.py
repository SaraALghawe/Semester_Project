from ultralytics import YOLO
import cv2

model = YOLO("models/yolov8n.pt")

cap = cv2.VideoCapture(0)

#  counters للاستقرار (تقليل الأخطاء)
phone_counter = 0
person_counter = 0

#  score
cheating_score = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # تقليل الأخطاء (confidence threshold)
    results = model(frame, conf=0.5)

    person_count = 0
    phone_detected = False

    for box in results[0].boxes:
        cls = int(box.cls[0])
        class_name = model.names[cls]

        if class_name == "person":
            person_count += 1

        elif class_name == "cell phone":
            phone_detected = True

    # =========================
    # STABILITY LOGIC
    # =========================

    # شخصين (تأكد مستمر)
    if person_count > 1:
        person_counter += 1
    else:
        person_counter = 0

    # هاتف (تأكد مستمر)
    if phone_detected:
        phone_counter += 1
    else:
        phone_counter = 0

    # =========================
    # CHEATING SCORE (ذكي)
    # =========================

    # يعطي نقاط مرة واحدة فقط بعد التأكيد
    if person_counter == 5:
        cheating_score += 10

    if phone_counter == 5:
        cheating_score += 15

    # =========================
    # DISPLAY
    # =========================

    annotated_frame = results[0].plot()

    cv2.putText(annotated_frame,
                f"Persons: {person_count}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2)

    cv2.putText(annotated_frame,
                f"Cheating Score: {cheating_score}",
                (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 255),
                2)

    # تحذير نهائي
    if cheating_score >= 20:
        cv2.putText(annotated_frame,
                    "CHEATING ALERT!",
                    (20, 120),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    3)

    cv2.imshow("Smart Exam Monitoring System", annotated_frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()