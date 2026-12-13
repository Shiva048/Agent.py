# Agentic AI Dubbing System

An audio-to-audio dubbing application built with a multi-stage agentic workflow:

1. **Audio normalization** — converts uploaded/recorded audio to 16 kHz mono WAV.
2. **ASR agent** — transcribes speech with OpenAI Whisper and applies heuristic confidence checks.
3. **Translation agent** — translates the transcript through the Groq API using selectable translation strategies.
4. **Voice agent** — synthesizes translated speech with Microsoft Edge neural voices through `edge-tts`.
5. **Orchestrator and memory** — coordinates the stages, retries translation strategies, evaluates outputs, and stores local job history.

The user interface is built with Gradio.

## Requirements

- Python 3.10 or newer
- FFmpeg installed and available on your system `PATH`
- Internet access for Whisper model download, Groq API calls, and Edge TTS
- A valid Groq API key

## Installation

```bash
python -m venv .venv
```

Activate the environment:

**Windows (PowerShell):**
```powershell
.venv\\Scripts\\Activate.ps1
```

**macOS / Linux:**
```bash
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Install FFmpeg separately. Verify installation with:

```bash
ffmpeg -version
```

## Configure the API key

1. Copy `.env.example` to a new file named `.env`.
2. Replace the placeholder with your newly generated Groq API key:

```env
GROQ_API_KEY=your_new_groq_api_key
```

**Security:** Never commit `.env`, API keys, private audio, or generated output files. The old key that was previously present in the original notebook should be revoked in the Groq console. Creating a new key is recommended.

## Run

```bash
python agentic_ai_dubbing_system.py
```

Open the local Gradio URL printed in the terminal. Select source and target languages, upload or record audio, and run the dubbing pipeline.

## Project files

```text
Agentic_AI_Dubbing_System/
├── agentic_ai_dubbing_system.py
├── Agentic_AI_Dubbing_System_Technical_Guide_and_Test_Report.pdf
├── requirements.txt
├── .env.example
├── .gitignore
└── outputs/
    └── .gitkeep
```

## Testing status

Static Python parsing/compilation, secret-pattern scanning, and focused tests for ASR scoring and JSON-backed memory were performed during packaging.

A full live audio-to-audio run has **not** been completed in this environment because the Whisper, Groq, and Edge TTS runtime dependencies and live credentials were unavailable. Install the requirements, configure your own key, and test with a short audio sample before relying on the application.

## Current limitations

- This project processes audio. It does not process video or perform visual lip synchronization.
- Confidence and quality scores are heuristic checks, not human-rated translation or audio-quality benchmarks.
- Whisper model download and external service calls require internet access.
- Available Groq models, API quotas, and Edge TTS voices may change over time.
- The memory component stores local JSON job history and strategy scores; it is not a trained learning model.

## GitHub upload

Upload the files in this folder to a new GitHub repository. Do not upload `.env`, personal audio, generated WAV/MP3 files, or local memory data.
