import cv2
import time
from ultralytics import YOLO

model = YOLO("yolov8n.pt")
cam = cv2.VideoCapture(0)
alert_count = 0
was_alert = False

while True:
    ok, frame = cam.read()
    if not ok:
        break
    h, w = frame.shape[:2]
    zx1, zy1, zx2, zy2 = w//2, 90, w-20, h-20

    result = model(frame, classes=[0], verbose=False)[0]
    alert = False
    persons = 0
    for box in result.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        persons += 1
        cx, cy = (x1+x2)//2, (y1+y2)//2
        inside = zx1 < cx < zx2 and zy1 < cy < zy2
        color = (0, 0, 255) if inside else (0, 255, 0)
        if inside:
            alert = True
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, "PERSON", (x1, y1-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    if alert and not was_alert:
        alert_count += 1
    was_alert = alert

    cv2.rectangle(frame, (zx1, zy1), (zx2, zy2), (0, 0, 255), 3)
    cv2.putText(frame, "DANGER ZONE", (zx1+10, zy1+30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

    cv2.rectangle(frame, (0, 0), (w, 70), (0, 0, 0), -1)
    status = "ALERT!" if alert else "SAFE"
    scolor = (0, 0, 255) if alert else (0, 255, 0)
    clock = time.strftime("%H:%M:%S")
    cv2.putText(frame, f"SENTINELOPS  {status}", (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, scolor, 2)
    cv2.putText(frame, f"Persons: {persons}  Alerts: {alert_count}  {clock}",
                (15, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    if alert:
        cv2.rectangle(frame, (0, 0), (w-1, h-1), (0, 0, 255), 8)

    cv2.imshow("SentinelOps", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cam.release()
cv2.destroyAllWindows()