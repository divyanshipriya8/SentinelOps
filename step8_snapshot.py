import time
import winsound
import cv2
from ultralytics import YOLO

person_model = YOLO("yolov8n.pt")
helmet_model = YOLO("helmet.pt")
cam = cv2.VideoCapture(0)
alerts = 0
was_alert = False
siren_on = False
siren_until = 0
siren_on = False
siren_until = 0

while True:
    ok, frame = cam.read()
    if not ok:
        break
    h, w = frame.shape[:2]
    zone = (w // 4, h // 4, 3 * w // 4, 3 * h // 4)
    cv2.rectangle(frame, (zone[0], zone[1]), (zone[2], zone[3]), (0, 0, 255), 2)
    cv2.putText(frame, "DANGER ZONE", (zone[0], zone[1] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    danger = False
    people = person_model(frame, classes=[0], conf=0.4, verbose=False)
    for box in people[0].boxes.xyxy:
        x1, y1, x2, y2 = map(int, box)
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        inside = zone[0] < cx < zone[2] and zone[1] < cy < zone[3]
        danger = danger or inside
        color = (0, 0, 255) if inside else (0, 255, 0)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, "PERSON", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    no_helmet = False
    heads = helmet_model(frame, conf=0.4, verbose=False)
    for box in heads[0].boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        name = helmet_model.names[int(box.cls[0])]
        bad = "no" in name.lower()
        no_helmet = no_helmet or bad
        color = (0, 0, 255) if bad else (0, 255, 0)
        label = "NO HELMET" if bad else "HELMET"
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, label, (x1, y2 + 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    alert = danger or no_helmet
    if alert:
        siren_until = time.time() + 3
    if time.time() < siren_until and not siren_on:
        winsound.PlaySound("siren.wav", winsound.SND_LOOP | winsound.SND_ASYNC)
        siren_on = True
    if time.time() >= siren_until and siren_on:
        winsound.PlaySound(None, winsound.SND_PURGE)
        siren_on = False
    if alert and not was_alert:
        alerts += 1
    if alert and not was_alert:
        naam = "alert_" + time.strftime("%Y%m%d_%H%M%S") + ".jpg"
        cv2.imwrite(naam, frame)
        print("Photo save ho gayi:", naam)
    was_alert = alert
    text = "SENTINELOPS ALERT!" if alert else "SENTINELOPS SAFE"
    color = (0, 0, 255) if alert else (0, 255, 0)
    cv2.putText(frame, text, (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
    cv2.putText(frame, f"Alerts: {alerts}", (20, 75),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.imshow("SentinelOps Final", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cam.release()
cv2.destroyAllWindows()
