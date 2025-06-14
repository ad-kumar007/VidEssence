from transformers import pipeline

# Load summarization model
summarizer = pipeline("summarization", model="facebook/bart-large-cnn")

def summarize_text(text, max_chunk_length=1024):
    chunks = [text[i:i+max_chunk_length] for i in range(0, len(text), max_chunk_length)]
    bullet_points = []

    for chunk in chunks:
        summary = summarizer(chunk, max_length=150, min_length=30, do_sample=False)[0]['summary_text']
        bullet_points.append("• " + summary.strip())

    return bullet_points
