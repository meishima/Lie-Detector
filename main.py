import cv2
import mediapipe as mp

mp_drawing = mp.solutions.drawing_utils
mp_face_mesh = mp.solutions.face_mesh
mp_drawing_styles = mp.solutions.drawing_styles
mp_hands = mp.solutions.hands

video = cv2.VideoCapture(0)

with mp_face_mesh.FaceMesh(
    max_num_faces = 1,
    refine_landmarks = True,
    min_detection_confidence = 0.5,
    min_tracking_confidence = 0.5) as face_mesh:

    with mp_hands.Hands(
        max_num_hands = 2,
        min_detection_confidence = 0.5,
        min_tracking_confidence = 0.5) as hands:

        while video.isOpened():
            ret, image = video.read()
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image.flags.writeable = False

            face_results = face_mesh.process(image)
            hand_results = hands.process(image)

            image.flags.writeable = True
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

            if face_results.multi_face_landmarks:
                for face_landmarks in face_results.multi_face_landmarks:
                    mp_drawing.draw_landmarks(
                        image = image,
                        landmark_list = face_landmarks,
                        connections = mp_face_mesh.FACEMESH_CONTOURS,
                        landmark_drawing_spec = mp_drawing.DrawingSpec(color = (0,255,0), thickness = 1, circle_radius = 1),
                        connection_drawing_spec = mp_drawing_styles.get_default_face_mesh_contours_style()
                    )
                    mp_drawing.draw_landmarks(
                        image = image,
                        landmark_list = face_landmarks,
                        connections = mp_face_mesh.FACEMESH_IRISES,
                        landmark_drawing_spec = None,
                        connection_drawing_spec = mp_drawing_styles.get_default_face_mesh_iris_connections_style()
                    )

            if hand_results.multi_hand_landmarks:
                for hand_landmarks in hand_results.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(
                        image = image,
                        landmark_list = hand_landmarks,
                        connections = mp_hands.HAND_CONNECTIONS,
                        landmark_drawing_spec = mp_drawing_styles.get_default_hand_landmarks_style(),
                        connection_drawing_spec = mp_drawing_styles.get_default_hand_connections_style()
                    )

            cv2.imshow("Face and Hands", cv2.flip(image, 1))
            key_pressed = cv2.waitKey(1)
            if key_pressed == ord('q'): # Pressing 'q' will stop the video feed.
                break
    video.release()
    cv2.destroyAllWindows()