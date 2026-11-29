# TeachFlow AI

> **"From Teacher's Voice to Visual Learning."**

TeachFlow AI is an automated educational annotation and synchronized video generation system built for the Physics Wallah Internship Screening Assignment (2026–27). Given a static question slide image and the original teacher narration audio, TeachFlow AI analyzes the slide layout, transcribes the teacher's speech with word-level timestamps, plans synchronized handwritten notes and highlights in empty board space, and renders progressive stroke-by-stroke digital handwriting paired with the **exact original teacher audio** into a 1080p MP4 video.

---

## Core Workflow

1. **Upload Question Image**: Upload a static slide image (`PNG`, `JPG`, `WEBP`, or `PDF`) or load the original Physics Wallah assignment files.
2. **Upload Teacher Audio**: Upload the original teacher narration audio (`MP3`, `WAV`, `M4A`, `OGG`, `FLAC`). The original audio track, pronunciation, pauses, and timing are preserved completely unchanged.
3. **Generate Annotations & Video**:
   - **Image Analysis & OCR** (`OpenCV` + `RapidOCR`): Extracts question text, MCQ options, coordinate values, and blank workspace zones while masking watermarks and avoiding text collisions.
   - **Word-Level Audio Transcription** (`faster-whisper`): Generates word-level and segment-level timestamps for speech synchronization.
   - **Annotation Planning & Validation** (`planner.py`): Maps spoken steps chronologically to red underlines, given points, equations, side notes, green-boxed final answers, and option highlights without inventing unsupported equations or covering slide text.
   - **Progressive Digital Handwriting & 1080p Export** (`strokes.py` + `video_renderer.py`): Renders `HersheyFonts` stroke paths and recursive math notation (`\sqrt{...}`, `\frac{a}{b}`, superscripts, subscripts) with smoothstep easing, variable pen-pressure tapering, natural baseline undulation, micro-pauses, and a subtle pen cursor into `1920×1080`, `30 fps` H.264/AAC MP4 via **FFmpeg**.
4. **Preview Final Result**: Watch the rendered MP4 video directly alongside the synchronized handwriting timeline.
5. **Download Final MP4**: Download the final MP4 matching the original teacher narration duration.

---

## Project Structure

```text
TEACHFLOW AI/
├── assets/
│   └── original/             # Original PW slide, narration MP3, and reference MOV
├── backend/
│   ├── app/
│   │   ├── api/projects.py   # FastAPI endpoints (projects, upload, process, export)
│   │   ├── models/schemas.py # Pydantic data models
│   │   ├── processors/       # Image/OCR analyzer, Whisper transcriber, annotation planner
│   │   ├── renderers/        # Progressive digital-pen stroke & FFmpeg MP4 renderers
│   │   ├── services/         # Pipeline & project storage orchestration
│   │   ├── utils/            # Media validation, FFprobe, Google Drive fetch
│   │   ├── config.py
│   │   └── main.py
│   └── requirements.txt
├── frontend/
│   └── src/
│       ├── api/client.ts     # REST API client
│       ├── App.tsx           # Focused 5-step TeachFlow AI web interface
│       └── types.ts
├── docs/
│   ├── ARCHITECTURE.md
│   └── INTERVIEW_NOTES.md
├── tests/
│   └── test_pipeline.py      # End-to-end automated verification suite
├── submission/
│   ├── TeachFlow_AI_PW_Assignment_Final.mp4
│   ├── pw_assignment_annotations.json
│   └── screenshots/
├── DELIVERY_REPORT.md
└── README.md
```

---

## Running Locally (macOS Apple Silicon)

### Prerequisites
- Homebrew (`ffmpeg`, `python@3.11`, `uv`)
- Node.js 20+ & `npm`

### 1. Setup Environment
```bash
cp .env.example .env
```
No external API key is required by default — TeachFlow AI runs offline with `RapidOCR`, `faster-whisper`, and the deterministic SymPy/NLP planner. Setting `LLM_API_KEY` in `.env` enables optional LLM-assisted planning.

### 2. Backend (`http://127.0.0.1:8000`)
```bash
cd backend
uv venv --python /opt/homebrew/bin/python3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000
```

### 3. Frontend (`http://127.0.0.1:5173`)
```bash
cd frontend
npm install
npm run dev -- --host 127.0.0.1 --port 5173
```

---

## Automated Tests

```bash
export PATH="/opt/homebrew/bin:$PATH"
backend/.venv/bin/pytest -v tests/test_pipeline.py
```

## Public Netlify + Render Demo

The Netlify site serves the frontend and proxies `/api/*` requests to the Render
FastAPI service configured in `render.yaml` and `netlify.toml`.

1. In Render, create a Blueprint from this repository and deploy
   `render.yaml`. The service uses the free plan and temporary storage.
2. Optionally add `NVIDIA_API_KEY` in the Render dashboard's environment
   settings. Never commit the key. Without it, the backend uses its local
   fallback planner.
3. Connect this repository to Netlify and deploy using the existing
   `netlify.toml` configuration. Leave `VITE_API_BASE` unset or empty in
   Netlify so requests use the same-origin API proxy. If Render assigns a
   different service URL, update the API proxy target in `netlify.toml` and
   redeploy Netlify.

The free service may sleep between requests, has limited resources, and loses
uploaded projects when its instance restarts. The public API currently has no
authentication or rate limiting; do not expose a paid API key without
appropriate abuse controls.
