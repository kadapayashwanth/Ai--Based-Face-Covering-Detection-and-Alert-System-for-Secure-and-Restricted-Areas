import cv2
import winsound

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

cap = cv2.VideoCapture(0)

print("AI Face Mask Detection and Alert System Started")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    if len(faces) == 0:
        cv2.putText(frame, "ALERT: FACE COVERED / MASK",
                    (30, 40), cv2.FONT_HERSHEY_SIMPLEX,
                    0.9, (0, 0, 255), 3)

        winsound.Beep(1000, 500)
    else:
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y),
                          (x+w, y+h), (0, 255, 0), 2)

            cv2.putText(frame, "NORMAL FACE - NO ALERT",
                        (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (0, 255, 0), 2)

    cv2.imshow("Restricted Area Surveillance", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()