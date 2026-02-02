from deepface import DeepFace

def verify_faces(img1_path, img2_path):
    """
    Verifies whether two images belong to the same person
    """
    result = DeepFace.verify(
        img1_path=img1_path,
        img2_path=img2_path,
        model_name="Facenet",
        distance_metric="cosine",
        enforce_detection=True
    )
    return result
