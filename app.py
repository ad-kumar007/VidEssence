import streamlit as st
from moviepy.editor import VideoFileClip
from modules.transcriber import transcribe
from modules.langchain_agent import summarize_text, answer_question, get_langchain_llm
from gtts import gTTS
import os
from io import BytesIO
from tempfile import NamedTemporaryFile
from dotenv import load_dotenv
from transformers import pipeline
from keybert import KeyBERT

load_dotenv()

st.set_page_config(page_title="🎬 VidEssence – Extract the Essence of Video", layout="wide")
st.title("🎬 VidEssence – Extract the Essence of Video")

# Hugging Face Pipelines
ner = pipeline("ner", model="dslim/bert-base-NER", grouped_entities=True)
kw_model = KeyBERT()

# Sidebar: Model Selection
st.sidebar.header("🤖 Choose Model")
model_choice = st.sidebar.selectbox("Select model:", [
    "gpt-3.5-turbo",
    "gpt-4",
    "mistralai/mixtral-8x7b",
    "nousresearch/nous-hermes-2-mixtral"
])
llm = get_langchain_llm(model_choice)

# Sidebar: Prompt Tuning
st.sidebar.markdown("---")
st.sidebar.header("🎯 Prompt Tuning Controls")
tone = st.sidebar.selectbox("📢 Tone", ["Formal", "Casual", "Concise", "Empathetic", "Professional"])
length = st.sidebar.selectbox("📝 Summary Length", ["Short", "Medium", "Detailed"])

summary_prompt = f"""
You are a helpful assistant that summarizes video transcripts.

Instructions:
- Use a {tone.lower()} tone.
- Provide a {length.lower()} summary.
- Highlight key points in bullet format where appropriate.
- Ensure the summary is clear and relevant.

Transcript:
{{transcript_text}}

Summary:
"""

qa_prompt = """
You are a smart assistant. Given the context and a user question, provide a helpful and concise answer.

Context:
{context}

Question: {question}
Answer:
"""

# Session State
if "summary" not in st.session_state:
    st.session_state.summary = ""
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Upload Video
video_file = st.file_uploader("📤 Upload a Video File", type=["mp4", "mov", "mkv"])
if video_file is not None:
    with NamedTemporaryFile(delete=False, suffix=".mp4") as tmp_video:
        tmp_video.write(video_file.read())
        video_path = tmp_video.name

    st.success("✅ Video uploaded successfully!")

    # Extract audio
    with st.spinner("🔊 Extracting audio..."):
        clip = VideoFileClip(video_path)
        audio_path = video_path.replace(".mp4", ".wav")
        clip.audio.write_audiofile(audio_path, codec='pcm_s16le')
        st.success("🎧 Audio extracted.")

    # Transcribe
    with st.spinner("🧠 Transcribing..."):
        transcript = transcribe(audio_path)

    # Summarize
    if st.button("📄 Generate Summary"):
        with st.spinner("🧠 Summarizing..."):
            summary = summarize_text(transcript, llm, summary_prompt)
            st.session_state.summary = summary

    if st.session_state.summary:
        st.subheader("📌 Summary:")
        st.markdown(st.session_state.summary)

        if st.button("🔊 Listen to Summary"):
            try:
                tts = gTTS(text=st.session_state.summary, lang='en')
                mp3_fp = BytesIO()
                tts.write_to_fp(mp3_fp)
                mp3_fp.seek(0)
                st.audio(mp3_fp.read(), format="audio/mp3")
            except Exception as e:
                st.error(f"❌ Voice generation failed: {e}")

        # Extra NLP Features
        with st.expander("🔍 Insights from Transcript"):
            st.markdown("#### 📌 Named Entities")
            entities = ner(transcript)
            entity_groups = {}
            for ent in entities:
                label = ent['entity_group']
                if label not in entity_groups:
                    entity_groups[label] = set()
                entity_groups[label].add(ent['word'])

            for label, words in entity_groups.items():
                st.write(f"**{label}**: {', '.join(words)}")

            st.markdown("#### 🧠 Keywords")
            keywords = kw_model.extract_keywords(transcript, stop_words='english', top_n=10)
            st.write(", ".join([kw[0] for kw in keywords]))

    # Q&A
    st.subheader("❓ Ask a Question:")
    question = st.text_input("Enter your question:")
    if st.button("💬 Get Answer") and question:
        with st.spinner("🤔 Thinking..."):
            answer = answer_question(transcript, question, llm, qa_prompt)
            st.session_state.chat_history.append(("You", question))
            st.session_state.chat_history.append(("AI", answer))

            if st.toggle("🔊 Speak Answer"):
                tts = gTTS(text=answer, lang='en')
                mp3_fp = BytesIO()
                tts.write_to_fp(mp3_fp)
                st.audio(mp3_fp.getvalue(), format="audio/mp3")

    # Chat History
    for sender, msg in st.session_state.chat_history[::-1]:
        with st.chat_message(sender):
            st.markdown(msg)

    if st.button("🧹 Clear Chat"):
        st.session_state.chat_history = []

    if st.button("❌ Clear Summary"):
        st.session_state.summary = ""
