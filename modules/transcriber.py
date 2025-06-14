from transformers import pipeline

# Load ASR model (whisper-small)
asr = pipeline("automatic-speech-recognition", model="openai/whisper-small")

def transcribe(audio_path):
    result = asr(audio_path, return_timestamps=True, language="en")
    return result["text"]
