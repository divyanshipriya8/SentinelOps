import cv2

cam = cv2.VideoCapture(0)

while True:
    ok, frame = cam.read()
    if not ok:
        break
    cv2.putText(frame, "SENTINELOPS LIVE", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow("SentinelOps", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cam.release()
cv2.destroyAllWindows()