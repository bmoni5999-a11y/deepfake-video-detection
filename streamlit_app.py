
import streamlit as st

st.set_page_config(
    page_title="Deepfake Video Detection",
    page_icon="🎥",
    layout="centered"
)

st.title("🎥 Deepfake Video Detection")
st.write("AI-Based Video Authenticity Analysis")

st.info("Upload a video to begin analysis.")

video = st.file_uploader(
    "Choose a video",
    type=["mp4", "mov", "avi"]
)

if video:
    st.video(video)

    if st.button("🔍 Predict", type="primary"):
        st.warning(
            "Demo interface ready. "
            "AI detection model integration is pending."
        )

st.markdown("---")
st.caption("Deepfake Video Detection Project")
