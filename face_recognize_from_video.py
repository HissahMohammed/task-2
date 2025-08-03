import face_recognition
import cv2

# تحميل صور الأشخاص المعروفين
known_encodings = []
known_names = []

for name, filename in [("Alice", "known/person1.jpg"), ("Bob", "known/person2.jpg")]:
    img = face_recognition.load_image_file(filename)
    known_encodings.append(face_recognition.face_encodings(img)[0])
    known_names.append(name)

video = cv2.VideoCapture("test_video.mp4")

while True:
    ret, frame = video.read()
    if not ret:
        break
    rgb = frame[:, :, ::-1]
    face_locations = face_recognition.face_locations(rgb)
    face_encodings = face_recognition.face_encodings(rgb, face_locations)

    for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
        matches = face_recognition.compare_faces(known_encodings, face_encoding)
        name = "Unknown"
        if True in matches:
            name = known_names[matches.index(True)]
        cv2.rectangle(frame, (left, top), (right, bottom), (0,255,0), 2)
        cv2.putText(frame, name, (left, top-10), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0,255,0), 2)

    cv2.imshow("Recognition", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

video.release()
cv2.destroyAllWindows()