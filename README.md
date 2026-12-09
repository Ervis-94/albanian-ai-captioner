# Albanian AI Captioner

An AI-powered video captioning, editing, and summarization application built with Python and Streamlit.

**Project status: Beta**

## Features
- Transcribe videos using Faster-Whisper.
- Translate subtitles into Albanian using Google Gemini.
- Review and edit subtitle cues.
- Customize and burn subtitles into videos using FFmpeg.
- Generate vertical clips in 9:16 format.
- Create AI-assisted video summaries with narration.
- Albanian and English interface.

## Technology Stack
- Python
- Streamlit
- Faster-Whisper
- Google Gemini API
- FFmpeg
- yt-dlp
- Edge TTS
- Pillow
- NumPy

## Requirements
- Python 3.13.14
- FFmpeg and FFprobe available through PATH.
- Google Gemini API key.
- Internet connection.

Whisper models may be downloaded on first use. Larger models require more memory, storage, and processing time.

## Installation

### 1. Clone the repository
```bash
git clone https://github.com/Ervis-94/albanian-ai-captioner.git

cd albanian-ai-captioner
```

### 2. Create a virtual environment
```powershell
py -3.13 -m venv .venv

.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies
```powershell
python -m pip install --upgrade pip

python -m pip install -r requirements.txt
```

### 4. Install FFmpeg

Install FFmpeg and make sure both `ffmpeg` and `ffprobe` are available through PATH.

Verify:
```powershell
ffmpeg -version

ffprobe -version
```

### 5. Configure Gemini API

Set the environment variable:
```powershell
$env:GEMINI_API_KEY="YOUR_GEMINI_API_KEY"
```

Alternatively, create `.streamlit/secrets.toml`:
```toml
GEMINI_API_KEY = "YOUR_GEMINI_API_KEY"
```

The application also supports entering the API key through its sidebar.

**Never commit API keys or secrets to GitHub.**

## Run the Application
```powershell
python -m streamlit run app.py
```

Open http://localhost:8501 in your browser.

## Current Limits
- Maximum direct upload size: 500 MB.
- Maximum generated output size: 500 MB per file.
- Direct uploads support MP4 and MOV.
- URL downloading depends on source compatibility and yt-dlp support.

Processing time depends on video duration, Whisper model, hardware, and network speed.

## Processing and Privacy

Speech recognition is performed locally using Faster-Whisper. Gemini API is used for AI-powered translation and other AI-assisted operations. Text sent to Gemini is subject to Google's applicable API terms and privacy policies.

Video rendering is performed using FFmpeg.

## Project Status

Albanian AI Captioner is a beta project. Features, performance, and deployment configuration may evolve as development continues.
