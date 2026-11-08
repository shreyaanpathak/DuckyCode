#!/usr/bin/env python3
"""DuckyCode speech server, both directions on the GPU:
  voice out: Kokoro-82M, one sentence -> one WAV
  voice in:  Whisper (small.en), a recorded WAV -> text

POST /tts  {"text": "...", "voice": "af_heart", "speed": 1.0}  ->  audio/wav (24 kHz, 16-bit mono)
POST /stt  <WAV bytes>                                          ->  {"text": "..."}
GET  /health                                                    ->  200 once the models are loaded

Listens on 127.0.0.1 only: the orchestrator runs on the same node (inside the same Slurm job).
"""
import argparse
import io
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import soundfile as sf
import torch
from kokoro import KPipeline

SAMPLE_RATE = 24000
MAX_CHARS = 1000


class Voice:
    def __init__(self, lang_code: str):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.pipeline = KPipeline(lang_code=lang_code, device=device)
        self.lock = threading.Lock()  # one synthesis at a time on the GPU
        self.device = device

    def wav(self, text: str, voice: str, speed: float) -> bytes:
        with self.lock:
            chunks = [audio.cpu().numpy() if hasattr(audio, "cpu") else np.asarray(audio)
                      for _, _, audio in self.pipeline(text, voice=voice, speed=speed)]
        samples = np.concatenate(chunks) if chunks else np.zeros(1, dtype=np.float32)
        buf = io.BytesIO()
        sf.write(buf, samples, SAMPLE_RATE, format="WAV", subtype="PCM_16")
        return buf.getvalue()


class Ears:
    """Whisper speech-to-text."""

    def __init__(self, model: str):
        from transformers import pipeline
        cuda = torch.cuda.is_available()
        self.asr = pipeline("automatic-speech-recognition", model=model, device=0 if cuda else -1,
                            dtype=torch.float16 if cuda else torch.float32)
        self.lock = threading.Lock()

    def text(self, wav: bytes) -> str:
        samples, rate = sf.read(io.BytesIO(wav), dtype="float32", always_2d=True)
        samples = samples.mean(axis=1)  # mono
        if rate != 16000 and len(samples):
            n = int(len(samples) * 16000 / rate)
            samples = np.interp(np.linspace(0, len(samples) - 1, n), np.arange(len(samples)), samples).astype(np.float32)
        if len(samples) < 1600 or float(np.abs(samples).max()) < 0.004:  # too short, or silence
            return ""  # (Whisper would otherwise "hear" rows of dots in silence)
        with self.lock:
            out = self.asr({"raw": samples, "sampling_rate": 16000})
        return str(out.get("text", "")).strip()


def make_handler(voice: Voice, ears: "Ears | None", default_voice: str):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # quiet: one line per synthesis is logged below
            pass

        def _send(self, code: int, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                self._send(200, b'{"status":"ok"}', "application/json")
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self):
            if self.path == "/stt":
                return self._stt()
            if self.path != "/tts":
                return self._send(404, b"not found", "text/plain")
            try:
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(min(length, 1 << 20)))
                text = str(req.get("text", "")).strip()[:MAX_CHARS]
                if not text:
                    return self._send(400, b"empty text", "text/plain")
                t0 = time.time()
                wav = voice.wav(text, str(req.get("voice") or default_voice), float(req.get("speed", 1.0)))
                print(f"tts {time.time() - t0:.2f}s  {len(wav) // 1024} KB  {text[:60]!r}", flush=True)
                self._send(200, wav, "audio/wav")
            except Exception as e:  # report, keep serving
                self._send(500, str(e).encode(), "text/plain")

        def _stt(self):
            if ears is None:
                return self._send(503, b"speech-to-text is not enabled", "text/plain")
            try:
                length = int(self.headers.get("Content-Length", "0"))
                wav = self.rfile.read(min(length, 32 << 20))
                t0 = time.time()
                text = ears.text(wav)
                print(f"stt {time.time() - t0:.2f}s  {len(wav) // 1024} KB  {text[:60]!r}", flush=True)
                self._send(200, json.dumps({"text": text}).encode(), "application/json")
            except Exception as e:
                self._send(500, str(e).encode(), "text/plain")

    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--voice", default="af_heart")
    ap.add_argument("--lang", default="a", help="Kokoro language code ('a' = American English)")
    ap.add_argument("--stt-model", default="openai/whisper-small.en", help="Whisper model; 'none' disables /stt")
    args = ap.parse_args()

    t0 = time.time()
    voice = Voice(args.lang)
    warm = voice.wav("Okay, I'm ready.", args.voice, 1.0)  # warm up so the first real sentence is fast
    print(f"kokoro ready on {voice.device} in {time.time() - t0:.1f}s", flush=True)
    ears = None
    if args.stt_model != "none":
        t0 = time.time()
        try:
            ears = Ears(args.stt_model)
            print(f"whisper ready ({args.stt_model}) in {time.time() - t0:.1f}s; heard: {ears.text(warm)!r}", flush=True)
        except Exception as e:  # the voice still works without ears
            print(f"whisper unavailable: {e}", flush=True)
    print(f"listening on 127.0.0.1:{args.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(voice, ears, args.voice)).serve_forever()


if __name__ == "__main__":
    main()
