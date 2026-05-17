import cv2
import numpy as np
from mtcnn import MTCNN
import dlib

# Initialize detectors
detector = MTCNN()
face_encoder = dlib.face_recognition_model_v1(
    dlib.shape_predictor_68_face_landmarks.dat, 
    dlib.resnet_model_v1
)

# Load dlib models (you’ll need to download once, ~100MB total)
shape_predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")
face_rec_model = dlib.face_recognition_model_v1("dlib_face_recognition_resnet_model_v1.dat")

def get_face_embedding(image):
    # Detect faces
    results = detector.detect_faces(image)
    if len(results) == 0:
        return None
    
    # Take first face only for now
    x, y, w, h = results[0]['box']
    face = image[y:y+h, x:x+w]

    # Convert for dlib
    rgb_face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
    dlib_rect = dlib.rectangle(0, 0, face.shape[1], face.shape[0])
    landmarks = shape_predictor(rgb_face, dlib_rect)
    
    # Get 128D embedding
    embedding = np.array(face_rec_model.compute_face_descriptor(rgb_face, landmarks))
    return embedding
