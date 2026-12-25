import cv2
from ultralytics import YOLO

model = YOLO("yolov8n.pt")
cam = cv2.VideoCapture(0)

while True:
    ok, frame = cam.read()
    if not ok:
        break
    h, w = frame.shape[:2]
    zx1, zy1, zx2, zy2 = w//2, 80, w-20, h-20
    cv2.rectangle(frame, (zx1, zy1), (zx2, zy2), (0, 0, 255), 3)
    cv2.putText(frame, "DANGER ZONE", (zx1+10, zy1+30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

    result = model(frame, classes=[0], verbose=False)[0]
    alert = False
    for box in result.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        cx, cy = (x1+x2)//2, (y1+y2)//2
        inside = zx1 < cx < zx2 and zy1 < cy < zy2
        color = (0, 0, 255) if inside else (0, 255, 0)
        if inside:
            alert = True
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, "PERSON", (x1, y1-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    if alert:
        cv2.putText(frame, "ALERT! PERSON IN DANGER ZONE", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 3)
    else:
        cv2.putText(frame, "SENTINELOPS - SAFE", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("SentinelOps", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cam.release()
cv2.destroyAllWindows()
