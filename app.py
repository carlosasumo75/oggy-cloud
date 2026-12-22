import io
import os
import wave
import struct
from collections import deque
from flask import Flask, request, Response
import speech_recognition as sr
from gtts import gTTS
from pydub import AudioSegment
from google import genai
from google.genai import types

app = Flask(__name__)

# Reads GEMINI_API_KEY from Render's Environment Variables
client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))
recognizer = sr.Recognizer()

# Short rolling memory per device so Oggy can have real back-and-forth chats
chat_histories = {}

SYSTEM_PROMPT = (
    "You are Oggy, a friendly, witty mini robot companion living inside a car. "
    "Keep every reply short (1 to 2 sentences max) so it sounds natural spoken aloud. "
    "Answer the user's question clearly, and occasionally ask a short follow-up question."
)

@app.route("/", methods=["GET"])
def health():
    return "Oggy Cloud Server is online!"

@app.route("/voice", methods=["POST"])
def handle_voice():
    raw_pcm = request.get_data()
    device_id = request.headers.get("X-Device-ID", "oggy-car-v1")
    if not raw_pcm:
        return "No audio received", 400

    samples = struct.unpack(f"<{len(raw_pcm)//2}h", raw_pcm) if len(raw_pcm) >= 2 else []
    if samples:
        avg = sum(samples) // len(samples)
        print(
            f"PCM bytes={len(raw_pcm)} min={min(samples)} max={max(samples)} avg={avg}",
            flush=True,
        )
        centered = [max(-32768, min(32767, s - avg)) for s in samples]
        raw_pcm = struct.pack(f"<{len(centered)}h", *centered)

    # 1. Wrap incoming 8kHz 16-bit mono PCM into WAV in memory
    wav_io = io.BytesIO()
    with wave.open(wav_io, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(8000)
        wf.writeframes(raw_pcm)
    wav_io.seek(0)

    # 2. Speech-to-Text
    try:
        with sr.AudioFile(wav_io) as source:
            audio = recognizer.record(source)
        user_text = recognizer.recognize_google(audio, language="en-US")
        print(f"[{device_id}] You said: {user_text}", flush=True)
    except Exception as e:
        print(f"STT error: {type(e).__name__} - {e}", flush=True)
        return text_to_pcm("Sorry, I did not catch that. Could you repeat it?")

    # 3. Maintain short conversation history
    if device_id not in chat_histories:
        chat_histories[device_id] = deque(maxlen=6)
    history = chat_histories[device_id]

    contents = []
    for role, msg in history:
        contents.append(types.Content(role=role, parts=[types.Part.from_text(text=msg)]))
    contents.append(types.Content(role="user", parts=[types.Part.from_text(text=user_text)]))

    # 4. Ask Gemini
    try:
        resp = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                max_output_tokens=100,
                temperature=0.7,
            ),
        )
        reply_text = (resp.text or "Hmm, my brain glitched for a second.").strip()
    except Exception as e:
        print(f"Gemini error: {e}", flush=True)
        reply_text = "I had trouble reaching my brain just now. Try again in a moment."

    history.append(("user", user_text))
    history.append(("model", reply_text))
    print(f"[{device_id}] Oggy replies: {reply_text}", flush=True)

    # 5. Convert reply text to raw 16kHz 16-bit mono PCM for MAX98357A
    return text_to_pcm(reply_text)

def text_to_pcm(text: str) -> Response:
    mp3_io = io.BytesIO()
    tts = gTTS(text=text, lang="en")
    tts.write_to_fp(mp3_io)
    mp3_io.seek(0)

    seg = AudioSegment.from_file(mp3_io, format="mp3")
    seg = seg.set_frame_rate(16000).set_channels(1).set_sample_width(2)
    return Response(seg.raw_data, mimetype="application/octet-stream")

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
