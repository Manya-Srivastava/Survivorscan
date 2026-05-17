import streamlit as st
import numpy as np
import pandas as pd
from utils import get_face_embedding
from flask import Flask, render_template, Response

# Load database
try:
    db = pd.read_csv("embeddings.csv")
except:
    db = pd.DataFrame(columns=["name", "embedding"])

st.title("🛡️ SurvivorScan - Prototype")

uploaded = st.file_uploader("Upload an image", type=["jpg", "png", "jpeg"])

if uploaded:
    # Read image
    file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, 1)
    
    emb = get_face_embedding(img)
    if emb is None:
        st.error("No face detected!")
    else:
        # Compare with database
        if len(db) > 0:
            db["dist"] = db["embedding"].apply(
                lambda e: np.linalg.norm(np.array(list(map(float, e.split()))) - emb)
            )
            best_match = db.sort_values("dist").iloc[0]
            if best_match["dist"] < 0.6:
                st.success(f"✅ Match found: {best_match['name']} (dist={best_match['dist']:.2f})")
            else:
                st.warning("⚠️ No match in database. Marked as Unknown.")
        else:
            st.info("Database empty. Add some known faces first.")

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        boxes, probs = mtcnn.detect(rgb_frame)

        if boxes is not None:
            for box in boxes:
                x1, y1, x2, y2 = map(int, box)

                face = rgb_frame[y1:y2, x1:x2]

                try:
                    face_resized = cv2.resize(face, (160, 160))

                    face_tensor = mtcnn(face_resized)

                    if face_tensor is not None:
                        embedding = resnet(face_tensor.unsqueeze(0)).detach().numpy()

                        name = "Unknown"

                        min_distance = 100

                        for i, known_embedding in enumerate(known_embeddings):
                            distance = np.linalg.norm(embedding - known_embedding)

                            if distance < min_distance:
                                min_distance = distance
                                name = known_names[i]

                        if min_distance > 0.9:
                            name = "Unknown"

                            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

                            filename = f"static/unknown/{timestamp}.jpg"

                            cv2.imwrite(filename, cv2.cvtColor(face, cv2.COLOR_RGB2BGR))

                        color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)

                        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

                        cv2.putText(frame, name, (x1, y1 - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.8, color, 2)

                except:
                    pass

        ret, buffer = cv2.imencode('.jpg', frame)

        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/video')
def video():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


if __name__ == '__main__':
    app.run(debug=True)