import cv2
from ultralytics import YOLO

model = YOLO("helmet.pt")
print("Classes:", model.names)
cam = cv2.VideoCapture(0)

while True:
    ok, frame = cam.read()
    if not ok:
        break
    results = model(frame, conf=0.4, verbose=False)
    for box in results[0].boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        name = model.names[int(box.cls[0])]
        conf = float(box.conf[0])
        bad = "head" in name.lower() or "no" in name.lower()
        color = (0, 0, 255) if bad else (0, 255, 0)
        label = "NO HELMET" if bad else "HELMET"
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, f"{label} {conf:.2f}", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    cv2.putText(frame, "SENTINELOPS REAL HELMET CHECK", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
    cv2.imshow("SentinelOps Helmet", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cam.release()
cv2.destroyAllWindows()
