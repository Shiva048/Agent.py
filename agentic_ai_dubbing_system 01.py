"""
Agentic AI Dubbing System
Pipeline: audio normalization -> Whisper ASR -> quality evaluation/retry
-> Groq translation strategy selection -> Edge TTS -> audio validation
-> persistent strategy memory.

Python 3.10+
Set GROQ_API_KEY in your environment or in a local .env file.
Never commit .env or API keys to GitHub.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import gradio as gr
import numpy as np
import soundfile as sf
import whisper
import edge_tts
from groq import Groq
from pydub import AudioSegment

APP_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", APP_DIR / "outputs"))
MEMORY_FILE = Path(os.getenv("MEMORY_FILE", OUTPUT_DIR / "agent_memory.json"))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

WHISPER_MODEL = os.getenv("WHISPER_MODEL", "base")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
MAX_ASR_MODELS = ["tiny", "base", "small"]
ASR_ACCEPT_SCORE = 0.55
MIN_AUDIO_SECONDS = 0.4

LANGUAGES = {
    "en": ("English", "en-US-JennyNeural"),
    "hi": ("Hindi", "hi-IN-SwaraNeural"),
    "kn": ("Kannada", "kn-IN-SapnaNeural"),
    "ta": ("Tamil", "ta-IN-PallaviNeural"),
    "te": ("Telugu", "te-IN-ShrutiNeural"),
    "fr": ("French", "fr-FR-DeniseNeural"),
    "es": ("Spanish", "es-ES-ElviraNeural"),
    "de": ("German", "de-DE-KatjaNeural"),
    "it": ("Italian", "it-IT-ElsaNeural"),
    "pt": ("Portuguese", "pt-BR-FranciscaNeural"),
    "ar": ("Arabic", "ar-SA-ZariyahNeural"),
    "zh": ("Chinese", "zh-CN-XiaoxiaoNeural"),
    "ja": ("Japanese", "ja-JP-NanamiNeural"),
    "ko": ("Korean", "ko-KR-SunHiNeural"),
}
LANGUAGE_LABELS = {name: code for code, (name, _) in LANGUAGES.items()}
STRATEGIES = {
    "natural": "Translate naturally for spoken dialogue. Preserve meaning, idioms, intent and emotional tone.",
    "literal": "Translate faithfully and closely. Do not add or omit meaning.",
    "formal": "Use formal, polished language suitable for official or serious dialogue.",
    "simplified": "Use clear, simple language that is easy for a broad audience to understand.",
}


def load_api_key() -> str:
    """Read the API key from environment or a local .env file; never hard-code it."""
    key = os.getenv("GROQ_API_KEY", "").strip()
    if not key:
        env_file = APP_DIR / ".env"
        if env_file.exists():
            for line in env_file.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line.startswith("GROQ_API_KEY="):
                    key = line.split("=", 1)[1].strip().strip('"').strip("'")
                    break
    if not key:
        raise RuntimeError(
            "GROQ_API_KEY is missing. Create a local .env file from .env.example "
            "or set the GROQ_API_KEY environment variable."
        )
    return key


class AgentMemory:
    """JSON-backed history and strategy scores, stored locally in outputs/."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.data = {"jobs": [], "strategy_scores": {}, "total_jobs": 0, "total_success": 0}
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            loaded = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                for key in self.data:
                    if key in loaded:
                        self.data[key] = loaded[key]
        except (json.JSONDecodeError, OSError):
            # Preserve a corrupt file for inspection; start with clean in-memory state.
            backup = self.path.with_suffix(".corrupt.json")
            shutil.copy2(self.path, backup)

    def save(self) -> None:
        temp = self.path.with_suffix(".tmp")
        temp.write_text(json.dumps(self.data, indent=2, ensure_ascii=False), encoding="utf-8")
        temp.replace(self.path)

    def best_strategy(self, src: str, tgt: str) -> str:
        scores = self.data["strategy_scores"].get(f"{src}->{tgt}", {})
        valid = {k: v for k, v in scores.items() if v}
        if not valid:
            return "natural"
        return max(valid, key=lambda k: sum(valid[k]) / len(valid[k]))

    def record(self, src: str, tgt: str, strategy: str, scores: dict[str, float],
               success: bool, attempts: int) -> str:
        job_id = uuid.uuid4().hex[:8]
        self.data["jobs"].append({
            "id": job_id, "timestamp": datetime.now(timezone.utc).isoformat(),
            "source_language": src, "target_language": tgt, "strategy": strategy,
            "scores": scores, "success": bool(success), "attempts": attempts,
        })
        self.data["total_jobs"] += 1
        self.data["total_success"] += int(bool(success))
        pair_scores = self.data["strategy_scores"].setdefault(f"{src}->{tgt}", {})
        pair_scores.setdefault(strategy, []).append(float(scores.get("final", 0.0)))
        self.save()
        return job_id

    def summary(self) -> str:
        total = self.data["total_jobs"]
        success = self.data["total_success"]
        rate = f"{100 * success / total:.1f}%" if total else "n/a"
        recent = self.data["jobs"][-5:][::-1]
        lines = [f"Jobs: {total} | Successful: {success} | Success rate: {rate}"]
        lines += [
            f"{j['id']} | {j['source_language']} → {j['target_language']} | "
            f"{j['strategy']} | final={j['scores'].get('final', 0):.2f}"
            for j in recent
        ]
        return "\n".join(lines)


class DubbingSystem:
    def __init__(self):
        self.memory = AgentMemory(MEMORY_FILE)
        self._whisper_models: dict[str, Any] = {}
        self._groq: Groq | None = None

    @property
    def groq_client(self) -> Groq:
        if self._groq is None:
            self._groq = Groq(api_key=load_api_key())
        return self._groq

    def whisper_model(self, size: str):
        if size not in self._whisper_models:
            self._whisper_models[size] = whisper.load_model(size)
        return self._whisper_models[size]

    @staticmethod
    def normalize_audio(source_path: str) -> Path:
        audio = AudioSegment.from_file(source_path)
        if len(audio) < MIN_AUDIO_SECONDS * 1000:
            raise ValueError("Input audio is too short. Please provide at least 0.4 seconds.")
        normalized = OUTPUT_DIR / f"normalized_{uuid.uuid4().hex[:8]}.wav"
        audio.set_frame_rate(16000).set_channels(1).export(normalized, format="wav")
        return normalized

    def transcribe(self, audio_path: Path, source_code: str) -> tuple[str, str, float, float]:
        last = ("", source_code, -1.0, 0.0)
        sizes = [WHISPER_MODEL] + [m for m in MAX_ASR_MODELS if m != WHISPER_MODEL]
        # Use at most three distinct model sizes; escalate when confidence is low.
        for size in sizes[:3]:
            model = self.whisper_model(size)
            options = {"fp16": False, "verbose": False, "condition_on_previous_text": False}
            if source_code != "auto":
                options["language"] = source_code
            result = model.transcribe(str(audio_path), **options)
            text = result.get("text", "").strip()
            detected = result.get("language", source_code)
            segments = result.get("segments", [])
            logprob = (
                sum(float(s.get("avg_logprob", -1.0)) for s in segments) / len(segments)
                if segments else -1.0
            )
            info = sf.info(str(audio_path))
            duration = float(info.duration)
            score = self.score_asr(text, detected, source_code, logprob, duration)
            last = (text, detected, logprob, score)
            if score >= ASR_ACCEPT_SCORE:
                break
        if not last[0]:
            raise RuntimeError("Speech recognition returned an empty transcript. Try clearer audio.")
        return last

    @staticmethod
    def score_asr(text: str, detected: str, expected: str, logprob: float,
                  duration: float) -> float:
        if len(text.strip()) < 3:
            return 0.0
        score = 1.0
        if logprob < -1.5:
            score -= 0.5
        elif logprob < -0.8:
            score -= 0.25
        elif logprob < -0.5:
            score -= 0.1
        if expected != "auto" and detected != expected:
            score -= 0.2
        words_per_second = len(text.split()) / max(duration, 0.01)
        if words_per_second < 0.3:
            score -= 0.15
        elif words_per_second > 12:
            score -= 0.1
        if len(text.split()) < 2:
            score -= 0.3
        return max(0.0, min(1.0, score))

    def translate(self, text: str, src: str, tgt: str, strategy: str) -> str:
        if src not in LANGUAGES or tgt not in LANGUAGES:
            raise ValueError("The selected language is not supported by the configured voice map.")
        prompt = (
            f"{STRATEGIES[strategy]}\n"
            f"Translate from {LANGUAGES[src][0]} to {LANGUAGES[tgt][0]}.\n"
            "Return only the translated dialogue, without explanations or quotation marks.\n\n"
            f"Text:\n{text}"
        )
        response = self.groq_client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            max_tokens=2048,
        )
        translated = (response.choices[0].message.content or "").strip().strip('"')
        if not translated:
            raise RuntimeError("The translation service returned empty text.")
        return translated

    @staticmethod
    async def _synthesize(text: str, voice: str, mp3_path: Path, rate: str) -> None:
        communicator = edge_tts.Communicate(text, voice, rate=rate)
        await communicator.save(str(mp3_path))

    def synthesize(self, text: str, target_code: str, output_path: Path) -> tuple[Path, float]:
        voice = LANGUAGES[target_code][1]
        mp3_path = output_path.with_suffix(".mp3")
        asyncio.run(self._synthesize(text, voice, mp3_path, "+0%"))
        AudioSegment.from_file(mp3_path).export(output_path, format="wav")
        mp3_path.unlink(missing_ok=True)
        audio, sample_rate = sf.read(str(output_path))
        if audio.size == 0:
            raise RuntimeError("Text-to-speech produced an empty audio file.")
        rms = float(np.sqrt(np.mean(np.square(audio.astype(np.float64)))))
        duration = len(audio) / sample_rate
        if duration < MIN_AUDIO_SECONDS or rms < 0.002:
            raise RuntimeError("Generated audio failed duration/volume validation.")
        return output_path, min(1.0, 0.9 + (0.1 if rms >= 0.006 else 0.0))

    def run(self, input_audio: str, source_label: str, target_label: str) -> dict[str, Any]:
        started = time.time()
        if not input_audio:
            raise ValueError("Please record or upload an audio file.")
        src_requested = "auto" if source_label == "Auto-detect" else LANGUAGE_LABELS[source_label]
        tgt = LANGUAGE_LABELS[target_label]
        normalized = self.normalize_audio(input_audio)
        try:
            source_text, detected, logprob, asr_score = self.transcribe(normalized, src_requested)
            src = detected if src_requested == "auto" else src_requested
            if src not in LANGUAGES:
                raise ValueError(f"Detected language '{src}' has no configured output mapping.")

            strategy = self.memory.best_strategy(src, tgt)
            translation = ""
            translation_score = 0.0
            attempts = 0
            issues = []
            # Retry with alternative prompt strategies when basic output checks fail.
            for candidate in [strategy] + [s for s in STRATEGIES if s != strategy]:
                attempts += 1
                translation = self.translate(source_text, src, tgt, candidate)
                ratio = len(translation.split()) / max(1, len(source_text.split()))
                candidate_score = 1.0
                if ratio < 0.25:
                    candidate_score -= 0.4
                    issues.append("translation unusually short")
                elif ratio > 5.0:
                    candidate_score -= 0.25
                    issues.append("translation unusually long")
                if translation.strip().casefold() == source_text.strip().casefold():
                    candidate_score -= 0.5
                    issues.append("translation identical to source")
                strategy = candidate
                translation_score = max(0.0, candidate_score)
                if translation_score >= 0.6:
                    break

            output = OUTPUT_DIR / f"dubbed_{uuid.uuid4().hex[:8]}.wav"
            _, voice_score = self.synthesize(translation, tgt, output)
            final_score = 0.30 * asr_score + 0.35 * translation_score + 0.35 * voice_score
            success = final_score >= 0.55
            scores = {
                "asr": round(asr_score, 3), "translation": round(translation_score, 3),
                "voice": round(voice_score, 3), "final": round(final_score, 3),
            }
            job_id = self.memory.record(src, tgt, strategy, scores, success, attempts)
            return {
                "source_text": source_text, "translated_text": translation,
                "output_audio": str(output), "source_language": src,
                "target_language": tgt, "strategy": strategy, "scores": scores,
                "job_id": job_id, "elapsed": round(time.time() - started, 2),
                "memory": self.memory.summary(), "issues": issues,
            }
        finally:
            normalized.unlink(missing_ok=True)


SYSTEM = DubbingSystem()


def run_ui(audio_file, source_language, target_language):
    try:
        result = SYSTEM.run(audio_file, source_language, target_language)
        status = (
            f"Job: {result['job_id']} | Time: {result['elapsed']} sec\n"
            f"Strategy: {result['strategy']}\n"
            f"ASR: {result['scores']['asr']:.2f} | "
            f"Translation: {result['scores']['translation']:.2f} | "
            f"Voice: {result['scores']['voice']:.2f} | "
            f"Final: {result['scores']['final']:.2f}\n"
            f"Notes: {', '.join(result['issues']) if result['issues'] else 'No rule-based warnings'}"
        )
        return result["output_audio"], result["source_text"], result["translated_text"], status, result["memory"]
    except Exception as exc:
        return None, "", "", f"Error: {type(exc).__name__}: {exc}", SYSTEM.memory.summary()


def build_ui():
    language_names = list(LANGUAGE_LABELS)
    with gr.Blocks(title="Agentic AI Dubbing System", theme=gr.themes.Soft()) as demo:
        gr.Markdown("# Agentic AI Dubbing System")
        gr.Markdown("Whisper speech recognition → Groq translation → Microsoft Edge neural text-to-speech.")
        with gr.Row():
            with gr.Column():
                audio_in = gr.Audio(label="Record or upload source audio", sources=["microphone", "upload"], type="filepath")
                source = gr.Dropdown(["Auto-detect"] + language_names, value="Kannada", label="Source language")
                target = gr.Dropdown(language_names, value="Hindi", label="Target language")
                run = gr.Button("Run dubbing pipeline", variant="primary")
            with gr.Column():
                audio_out = gr.Audio(label="Dubbed audio", type="filepath")
                status = gr.Textbox(label="Agent evaluation", lines=5)
        with gr.Row():
            source_text = gr.Textbox(label="Recognized source text", lines=5)
            translated_text = gr.Textbox(label="Translated text", lines=5)
        history = gr.Textbox(label="Persistent memory / recent jobs", lines=7)
        run.click(run_ui, [audio_in, source, target],
                  [audio_out, source_text, translated_text, status, history])
    return demo


if __name__ == "__main__":
    print("Starting Agentic AI Dubbing System...")
    print(f"Output directory: {OUTPUT_DIR}")
    build_ui().launch()
