import cv2
from deepface import DeepFace

# start webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()

    if not ret or frame is None:
        print("Camera not working...")
        continue

    try:
        results = DeepFace.find(
            img_path=frame,
            db_path="database",
            enforce_detection=False,
            detector_backend="opencv",
            model_name="Facenet"
        )

        if len(results) > 0 and len(results[0]) > 0:
            identity = results[0].iloc[0]['identity']
            name = identity.split("/")[-1].split(".")[0]

            cv2.putText(frame, name, (350, 200),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        6, (0, 0, 0), 20)

    except Exception as e:
        print("Error:", e)

    cv2.imshow("Face Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# cleanup
cap.release()
cv2.destroyAllWindows()