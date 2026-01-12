import cv2
import mediapipe as mp  # for face detection

# ---------------- FACE EFFECT FUNCTIONS ---------------- #

def pixelate_face(face, blocks=15):  # blocks tell how much the pixelation should look like
    h, w = face.shape[:2]
    if h == 0 or w == 0:
        return face
    small = cv2.resize(face, (blocks, blocks), interpolation=cv2.INTER_LINEAR)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
# in line 10 and 11 we resize our whole face into a very small size this helps to remove the facial details 
# and then we resize them back to our face size Using cv2.INTER_NEAREST where each pixel from the small image 
# is copied into large square blocks when resizing back to the original face size, which makes the image look pixelated.

def blur_face(face, ksize=80):  # blurring higher the ksize higher the blur
    if face.size == 0:  # if no face
        return face
    ksize = max(1, ksize | 1)  # ensure odd ksize because in OpenCV ksize should always be odd and greater than one 
    return cv2.GaussianBlur(face, (ksize, ksize), 0)

def black_box_face(face):
    if face.size == 0:  # safety
        return face
    return face * 0  # makes face black coz black in RGB=[0,0,0]

# ---------------- PROCESS IMAGE ---------------- #

def process_img(img, face_detection, mode="pixelate"):
    H, W, _ = img.shape  # image height,width ,color channel which isn't required here
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # both cv and mediapipe use BGR 
    out = face_detection.process(img_rgb)  # checks if there is any face detected

    if out.detections:
        for detection in out.detections:
            bbox = detection.location_data.relative_bounding_box
            # line 36 gives xmin, ymin, width and height so xmin says how much is face starting from x-axis
            # ymin tells from y-axis width give face's width and height also face's height
            x = int(bbox.xmin * W)
            y = int(bbox.ymin * H)
            w = int(bbox.width * W)
            h = int(bbox.height * H)
            # 39 to 42 converts them to pixel coordinates
            x = max(0, x)
            y = max(0, y)
            x2 = min(W, x + w)
            y2 = min(H, y + h)
            # 44 to 48 to avoid unnecessary errors (when faces are near edge of camera values can go negative so to avoid that and use min when value exceeds the image width or height)
            face = img[y:y2, x:x2]  # create boundary for face
            if face.size == 0:
                continue

            if mode == "pixelate":
                img[y:y2, x:x2] = pixelate_face(face, blocks=8)
            elif mode == "blur":
                img[y:y2, x:x2] = blur_face(face)
            elif mode == "black":
                img[y:y2, x:x2] = black_box_face(face)
            elif mode == "normal":
                pass  # no effect

    return img

# ---------------- MAIN WEBCAM ---------------- #

mp_face = mp.solutions.face_detection

with mp_face.FaceDetection(
    model_selection=0,
    min_detection_confidence=0.5
) as face_detection:

    webcam = cv2.VideoCapture(0)

    mode = "pixelate"

    print("""
Controls:
1 - Normal face
2 - Blur face
3 - Pixelate face
4 - Black box face
Q - Quit
""")

    while True:
        ret, frame = webcam.read()
        if not ret:
            break

        frame = process_img(frame, face_detection, mode)

        cv2.putText(
            frame, f"Mode: {mode}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1, (0, 255, 0), 2
        )

        cv2.imshow("Face Effects Toggle", frame)

        key = cv2.waitKey(20) & 0xFF

        if key == ord('1'):
            mode = "normal"
        elif key == ord('2'):
            mode = "blur"
        elif key == ord('3'):
            mode = "pixelate"
        elif key == ord('4'):
            mode = "black"
        elif key == ord('q'):
            break

    webcam.release()
    cv2.destroyAllWindows()
