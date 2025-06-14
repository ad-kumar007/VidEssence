from moviepy.editor import VideoFileClip
import os

def extract_audio(video_path, output_audio_path):
    clip = VideoFileClip(video_path)
    clip.audio.write_audiofile(output_audio_path, codec='aac')
    return output_audio_path
