# modules/transcriber.py

from faster_whisper import WhisperModel

def transcribe(audio_path: str) -> str:
    model_size = "base"  # Options: tiny, base, small, medium, large
    model = WhisperModel(model_size, device="cpu", compute_type="int8")

    segments, _ = model.transcribe(audio_path)
    transcript = ""
    for segment in segments:
        transcript += segment.text.strip() + " "
    return transcript.strip()
