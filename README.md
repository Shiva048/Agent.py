Agentic AI Dubbing System

An AI-powered audio dubbing application built using Python, Automatic Speech Recognition (ASR), Large Language Models (LLMs), and Text-to-Speech (TTS) technologies.

The system automates the audio dubbing process by converting speech into text, translating the recognized content into a target language, and generating corresponding speech in the selected language.

Overview

The Agentic AI Dubbing System is designed to simplify multilingual audio conversion through an intelligent, multi-stage workflow.

It integrates speech recognition, AI-based translation, and speech synthesis into a single application. An agent orchestration approach coordinates the different processing stages, while evaluation and retry strategies help manage the workflow.

Features

- Speech Recognition: Converts audio into text using OpenAI Whisper.
- AI Translation: Uses Groq-hosted Large Language Models for multilingual text translation.
- Translation Strategies: Supports different translation approaches to improve the generated output.
- Speech Synthesis: Generates audio using Edge Text-to-Speech.
- Agent Orchestration: Coordinates the different stages of the dubbing process.
- Evaluation and Retry: Uses heuristic evaluation and retry strategies.
- Persistent Memory: Stores processing history and strategy information locally.
- Interactive Interface: Provides a user-friendly interface using Gradio.

Workflow

       Audio Input
            |
            v
    Speech Recognition
       (Whisper)
            |
            v
      Text Extraction
            |
            v
    AI-Based Translation
        (Groq LLM)
            |
            v
    Evaluation and Retry
            |
            v
      Speech Synthesis
        (Edge TTS)
            |
            v
      Dubbed Audio
         Output

Technology Stack

Technology| Application
Python| Core development
OpenAI Whisper| Speech recognition
Groq API| AI-based translation
Large Language Models| Language processing
Edge TTS| Speech generation
Gradio| User interface
Pydub| Audio processing
NumPy| Numerical operations
SoundFile| Audio handling
JSON| Local memory storage

Project Structure

Agentic_AI_Dubbing_System/
│
├── agentic_ai_dubbing_system.py
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
├── Agentic_AI_Dubbing_System_Technical_Guide_and_Test_Report.pdf
│
└── outputs/
    └── .gitkeep

Installation

1. Clone the repository

git clone YOUR_REPOSITORY_URL
cd Agentic_AI_Dubbing_System

2. Create a virtual environment

python -m venv .venv

Activate it:

Windows:

.venv\Scripts\activate

Linux / macOS:

source .venv/bin/activate

3. Install dependencies

pip install -r requirements.txt

4. Install FFmpeg

Install FFmpeg separately and make sure it is available in your system PATH.

5. Configure API credentials

Create a ".env" file using ".env.example" as a template.

GROQ_API_KEY=your_groq_api_key

Keep your API key private. Never upload your ".env" file or API credentials to GitHub.

Run the Application

Start the application:

python agentic_ai_dubbing_system.py

Open the local Gradio URL displayed in the terminal to access the application.

Current Limitations

- Supports audio dubbing; video dubbing and lip synchronization are not currently implemented.
- Translation evaluation uses heuristic checks rather than human-rated quality measurements.
- Internet connectivity is required for external API services and voice synthesis.
- Overall output quality depends on audio clarity and the selected translation model.

Future Improvements

- Video dubbing and lip synchronization.
- Speaker identification and speaker-specific voice generation.
- Improved translation quality evaluation.
- Emotion-aware speech synthesis.
- More advanced agent feedback and optimization.

Testing Status

Python syntax validation, compilation checks, security scanning, and selected component tests have been performed.

Full end-to-end audio processing requires installing all runtime dependencies and testing with valid API credentials.
