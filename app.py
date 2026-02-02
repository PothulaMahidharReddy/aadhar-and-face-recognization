import streamlit as st
from pdf2image import convert_from_bytes
from PIL import Image
from deepface import DeepFace
import tempfile

# ----------------- Streamlit Page -----------------
st.set_page_config(page_title="Aadhaar Face Verification", layout="centered")
st.title("🆔 Aadhaar & Photo Face Verification")

# ----------------- Upload Files -----------------
aadhaar_file = st.file_uploader("Upload Aadhaar (PDF or Image)", type=["pdf", "jpg", "jpeg", "png"])
photo_file = st.file_uploader("Upload Photo Image", type=["jpg", "jpeg", "png"])

# ----------------- Function to Verify Faces -----------------
def verify_faces(img1_path, img2_path):
    result = DeepFace.verify(
        img1_path=img1_path,
        img2_path=img2_path,
        model_name="Facenet",
        distance_metric="cosine",
        enforce_detection=True
    )
    return result

# ----------------- Main Logic -----------------
if aadhaar_file and photo_file:
    # ---------- Convert Aadhaar PDF to image if needed ----------
    if aadhaar_file.type == "application/pdf":
        try:
            images = convert_from_bytes(
                aadhaar_file.read(),
                poppler_path=r"M:\Downoleds\poppler-24.08.0\Library\bin"
            )
            aadhaar_img = images[0]  # Take first page
        except Exception as e:
            st.error(f"Error converting PDF: {e}")
            st.stop()
    else:
        aadhaar_img = Image.open(aadhaar_file)

    # ---------- Save temp files for DeepFace ----------
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as f1:
        aadhaar_img.save(f1.name)
        aadhaar_path = f1.name

    photo_img = Image.open(photo_file)
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as f2:
        photo_img.save(f2.name)
        photo_path = f2.name

    # ---------- Verify Button ----------
    if st.button("Verify Faces"):
        with st.spinner("Verifying..."):
            try:
                result = verify_faces(aadhaar_path, photo_path)
                distance = result["distance"]
                verified = result["verified"]

                if verified:
                    st.success("✅ Same Person Detected")
                else:
                    st.error("❌ Different Person")
                st.write(f"Confidence Distance: {distance:.4f}")

                # Show both images
                st.image([aadhaar_img, photo_img], caption=["Aadhaar", "Photo"], width=300)

            except Exception as e:
                st.error(f"Face verification failed: {e}")
