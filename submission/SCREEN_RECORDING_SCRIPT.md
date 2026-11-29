# TeachFlow AI — Screen Recording Demo Script (~90 Seconds)

Use QuickTime Player (`Cmd + Shift + 5`) or OBS to record a clean walkthrough of the running application at `http://127.0.0.1:5173/`.

## Preparation
Ensure both servers are running:
- Backend: `cd backend && .venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000`
- Frontend: `cd frontend && npm run dev -- --host 127.0.0.1 --port 5173`

## Recording Steps

1. **0:00–0:10 — Dashboard**:
   - Open `http://127.0.0.1:5173/`.
   - Show the **TeachFlow AI** Dashboard, system status (`FFmpeg Ready`, `Whisper small (int8)`), and click **Create Project** (or click **Load PW Assignment Files**).
2. **0:10–0:25 — Upload Original Assignment Files (Setup Screen)**:
   - Upload `assets/original/question_slide.png` (`1280×720`) and `assets/original/teacher_narration.mp3` (`70.81s`).
   - Play a couple seconds of the audio preview and point out the extracted dimensions and duration metadata.
   - Click **Start AI Processing**.
3. **0:25–0:40 — AI Pipeline Screen**:
   - Show all 4 real-time stages executing and completing:
     - Stage 1: Image Analysis & OCR (5 text blocks, 3 workspace zones)
     - Stage 2: Audio Transcription & Alignment (Whisper word-level timestamps)
     - Stage 3: Physics Understanding & Annotation Planning
     - Stage 4: Stroke Compilation & Sync Validation (100% sync score)
   - Click **Open Annotation Editor**.
4. **0:40–1:05 — Interactive Annotation Editor**:
   - Click **Play Preview** to show progressive digital-pen handwriting appearing in sync with the teacher's voice.
   - Toggle **OCR & Zones** briefly to show detected text boxes and free workspace zones.
   - Select an annotation on the timeline/list, change its color or position slightly, click **Save Changes**, and inspect the **Physics & Transcript** tab.
5. **1:05–1:30 — Export & Final MP4 Playback**:
   - Click **Export Video**, confirm `1080p Full HD` and `30 FPS`, and click **Render & Export MP4**.
   - Play the exported MP4 directly inside the **Final MP4 Preview** player and click **Download Final MP4** to show the playable downloaded file.
