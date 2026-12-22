import io
import os
import wave
import struct
import threading
from collections import deque, OrderedDict

from flask import Flask, request, Response
import speech_recognition as sr
from gtts import gTTS
from pydub import AudioSegment
from google import genai
from google.genai import types

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024  # 2 MB cap

client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))
recognizer = sr.Recognizer()

# ---- Wake word config ----
WAKEWORDS = (
    "hey oggy",
    "hello oggy",
    "hi oggy",
    "okay oggy",
    "ok oggy",
    "yo oggy",
    "oggy",
)

# ---- Per-device state ----
MAX_DEVICES = 200
chat_histories = OrderedDict()
chat_locks = {}
_hist_lock = threading.Lock()


def get_history(device_id):
    with _hist_lock:
        if device_id not in chat_histories:
            if len(chat_histories) >= MAX_DEVICES:
                old_id, _ = chat_histories.popitem(last=False)
                chat_locks.pop(old_id, None)
            chat_histories[device_id] = deque(maxlen=6)
            chat_locks[device_id] = threading.Lock()
        return chat_histories[device_id], chat_locks[device_id]


SYSTEM_PROMPT = (
    "You are Oggy, a friendly, witty mini robot companion living inside a car. "
    "Keep every reply short (1 to 2 sentences max) so it sounds natural spoken aloud. "
    "Answer the user's question clearly, and occasionally ask a short follow-up question."
)

# ---- Pre-baked TTS audio for the "wake acknowledged" chime ----
_ACK_PCM = None
_FALLBACK_PCM = None


def _synthesize_pcm(text: str) -> bytes:
    mp3_io = io.BytesIO()
    gTTS(text=text, lang="en").write_to_fp(mp3_io)
    mp3_io.seek(0)
    seg = AudioSegment.from_file(mp3_io, format="mp3")
    seg = seg.set_frame_rate(16000).set_channels(1).set_sample_width(2)
    return seg.raw_data


def _ack_pcm() -> bytes:
    global _ACK_PCM
    if _ACK_PCM is None:
        try:
            _ACK_PCM = _synthesize_pcm("Yes?")
        except Exception as e:
            print(f"Ack TTS error: {e}", flush=True)
            _ACK_PCM = b""
    return _ACK_PCM


def _fallback_pcm() -> bytes:
    global _FALLBACK_PCM
    if _FALLBACK_PCM is None:
        try:
            _FALLBACK_PCM = _synthesize_pcm("Please try again.")
        except Exception:
            _FALLBACK_PCM = b""
    return _FALLBACK_PCM


def text_to_pcm(text: str) -> Response:
    try:
        pcm = _synthesize_pcm(text)
    except Exception as e:
        print(f"TTS error: {type(e).__name__} - {e}", flush=True)
        pcm = _fallback_pcm()
    return _pcm_response(pcm)


def _pcm_response(pcm: bytes, extra_headers: dict | None = None) -> Response:
    headers = {"Content-Length": str(len(pcm))}
    if extra_headers:
        headers.update(extra_headers)
    return Response(pcm, mimetype="application/octet-stream", headers=headers)


def has_wakeword(text: str) -> bool:
    t = text.lower().strip()
    return any(t.startswith(w) or f" {w} " in f" {t} " for w in WAKEWORDS)


def strip_wakeword(text: str) -> str:
    """Remove a leading wake word if present, so 'hey oggy what time is it'
    becomes 'what time is it' for Gemini."""
    t = text.strip()
    low = t.lower()
    for w in WAKEWORDS:
        if low.startswith(w):
            return t[len(w):].lstrip(" ,.!?-")
    return t


@app.route("/", methods=["GET"])
def health():
    return "Oggy Cloud Server is online!"


@app.route("/voice", methods=["POST"])
def handle_voice():
    raw_pcm = request.get_data()
    device_id = request.headers.get("X-Device-ID", "oggy-car-1")

    if not raw_pcm:
        return "No audio received", 400

    raw_pcm = raw_pcm[: len(raw_pcm) - (len(raw_pcm) % 2)]

    if len(raw_pcm) >= 2:
        samples = struct.unpack(f"<{len(raw_pcm)//2}h", raw_pcm)
        avg = sum(samples) // len(samples)
        print(
            f"[{device_id}] PCM bytes={len(raw_pcm)} "
            f"min={min(samples)} max={max(samples)} avg={avg}",
            flush=True,
        )
        if abs(avg) > 300:
            centered = [max(-32768, min(32767, s - avg)) for s in samples]
            raw_pcm = struct.pack(f"<{len(centered)}h", *centered)

    # Wrap 16 kHz 16-bit mono PCM in a WAV
    wav_io = io.BytesIO()
    with wave.open(wav_io, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)   # <-- changed from 8000
        wf.writeframes(raw_pcm)
    wav_io.seek(0)

    # --- STT ---
    try:
        with sr.AudioFile(wav_io) as source:
            audio = recognizer.record(source)
        user_text = recognizer.recognize_google(audio, language="en-US")
        print(f"[{device_id}] You said: {user_text}", flush=True)
    except Exception as e:
        print(f"[{device_id}] STT error: {type(e).__name__} - {e}", flush=True)
        # Don't play "sorry" for every random background noise —
        # just return empty and let the ESP32 stay idle.
        return _pcm_response(b"", {"X-Oggy-Status": "no-speech"})

    # --- Wake word gate ---
    if not has_wakeword(user_text):
        print(f"[{device_id}] no wake word, ignoring: '{user_text}'", flush=True)
        return _pcm_response(b"", {"X-Oggy-Status": "no-wakeword"})

    # --- Two-stage: if ONLY the wake word, ack and wait for the real question ---
    question = strip_wakeword(user_text)
    if not question or len(question) < 2:
        print(f"[{device_id}] wake-only → ack", flush=True)
        return _pcm_response(_ack_pcm(), {"X-Oggy-Status": "wake-ack"})

    # --- Gemini call ---
    history, lock = get_history(device_id)
    with lock:
        contents = [
            types.Content(role=role, parts=[types.Part.from_text(text=msg)])
            for role, msg in history
        ]
        contents.append(
            types.Content(role="user", parts=[types.Part.from_text(text=question)])
        )
        try:
            resp = client.models.generate_content(
                model="gemini-2.5-flash-lite",
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    max_output_tokens=100,
                    temperature=0.7,
                ),
            )
            try:
                reply_text = (resp.text or "").strip()
            except ValueError:
                reply_text = ""
            if not reply_text:
                reply_text = "Hmm, my brain glitched for a second."
        except Exception as e:
            print(f"Gemini error: {type(e).__name__} - {e}", flush=True)
            reply_text = "I had trouble reaching my brain just now. Try again in a moment."

        history.append(("user", question))
        history.append(("model", reply_text))

    print(f"[{device_id}] Oggy replies: {reply_text}", flush=True)
    return _pcm_response(_synthesize_pcm(reply_text), {"X-Oggy-Status": "reply"})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
