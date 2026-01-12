import cv2
import mediapipe as mp

img = cv2.imread("picts/ronaldo.jpg")
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

mp_face_mesh = mp.solutions.face_mesh
mp_draw = mp.solutions.drawing_utils

with mp_face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        min_detection_confidence=0.5) as face_mesh:

    results = face_mesh.process(img_rgb)

    if results.multi_face_landmarks:
        print("✅ Face detected")
        for face in results.multi_face_landmarks:
            mp_draw.draw_landmarks(
                img,
                face,
                mp_face_mesh.FACEMESH_TESSELATION)
    else:
        print("❌ No face detected")

cv2.imshow("FaceMesh", img)
cv2.waitKey(0)
cv2.destroyAllWindows()
