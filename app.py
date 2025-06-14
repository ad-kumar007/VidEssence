import streamlit as st
import os
from modules.audio_extractor import extract_audio
from modules.transcriber import transcribe
from modules.summarizer import summarize_text
from modules.insight_extractor import extract_insights
from modules.question_answering import answer_question

st.set_page_config(page_title="VidSummarizer AI", layout="wide")
st.title("🎥 VidSummarizer AI")
st.subheader("Upload a video file (Zoom, lecture, etc.) to get a summary and QA.")

uploaded_file = st.file_uploader("Upload your video file (mp4, mkv, etc.)", type=["mp4", "mkv", "mov"])

if uploaded_file is not None:
    with st.spinner("Extracting audio..."):
        video_path = f"data/uploads/{uploaded_file.name}"
        with open(video_path, "wb") as f:
            f.write(uploaded_file.read())

        audio_path = video_path.replace(".mp4", ".aac")
        extract_audio(video_path, audio_path)

    with st.spinner("Transcribing audio..."):
        transcript = transcribe(audio_path)
        st.success("Transcription completed!")
        st.text_area("Transcript", transcript, height=250)

    with st.spinner("Generating summary..."):
        summary = summarize_text(transcript)
        st.subheader("📝 Summary (Pointwise)")
        for point in summary:
            st.markdown(point)

    with st.spinner("Extracting insights..."):
        insights = extract_insights(transcript)
        st.subheader("📊 Important Entities")
        st.write(insights["named_entities"])
        st.subheader("📌 Key Figures")
        st.write(insights["figures"])

    st.subheader("❓ Ask Questions")
    user_question = st.text_input("Type your question here...")
    if user_question:
        with st.spinner("Finding the answer..."):
            answer = answer_question(user_question, transcript)
            st.success(f"Answer: {answer}")
