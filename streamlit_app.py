
import streamlit as st
import tempfile
import os
from transformers import pipeline

st.set_page_config(
    page_title="Deepfake Video Detection",
    page_icon="🎥",
    layout="centered"
)

st.title("🎥 Deepfake Video Detection")
st.write("Upload a video to analyse whether it is REAL or FAKE.")

@st.cache_resource
def load_model():
    return pipeline(
        "video-classification",
        model="KoreaPeter/ms-eff-gcvit-deepfake-b0-kodf",
        trust_remote_code=True
    )

video = st.file_uploader(
    "Upload your video",
    type=["mp4", "mov", "avi"]
)

if video is not None:
    st.video(video)

    if st.button("🔍 Predict", type="primary"):
        temp_path = None

        try:
            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=os.path.splitext(video.name)[1]
            ) as temp:
                temp.write(video.getvalue())
                temp_path = temp.name

            with st.spinner("AI is analysing your video..."):
                model = load_model()
                results = model(
                    temp_path,
                    num_frames=20,
                    agg_mode="conf"
                )

            scores = {
                item["label"].lower(): float(item["score"])
                for item in results
                if item["label"].lower() in ["real", "fake"]
            }

            if "real" not in scores or "fake" not in scores:
                st.error("The model returned an unexpected result.")
            else:
                label = max(scores, key=scores.get)
                confidence = scores[label] * 100

                st.subheader("Detection Result")

                if label == "fake":
                    st.error(f"🚨 FAKE VIDEO — {confidence:.2f}% confidence")
                else:
                    st.success(f"✅ REAL VIDEO — {confidence:.2f}% confidence")

                st.caption(
                    "AI estimate only. Results are not guaranteed."
                )

        except Exception as e:
            st.error(f"Detection failed: {e}")

        finally:
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)
        
