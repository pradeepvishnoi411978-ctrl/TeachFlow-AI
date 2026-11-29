# TeachFlow AI — Technical Interview Preparation Notes

These concise answers explain the engineering choices and behavior implemented in TeachFlow AI at a clear, second-year Computer Science level.

---

### 1. What problem does TeachFlow AI solve?
Educators often record voice explanations over static question slides, or record manual tablet videos that are tedious to edit. TeachFlow AI automates turning a static question image and a teacher's voice narration into a synchronized digital-whiteboard video where handwritten equations, underlines, highlights, and final answers appear progressively right as the teacher speaks about them.

---

### 2. Why did you choose this architecture?
We separated the system into a **React + TypeScript frontend** (for responsive timeline editing and 60fps canvas playback) and a **Python + FastAPI backend** (for OpenCV, OCR, `faster-whisper`, SymPy, and FFmpeg). Most importantly, both the frontend preview and the FFmpeg exporter consume the **same normalized vector stroke JSON (`StrokePath`)**. That guarantees 100% consistency between what the teacher edits on screen and what gets exported to MP4.

---

### 3. How does the application understand teacher narration?
The backend uses **`faster-whisper`** (`small` model in `int8` mode with VAD filtering) to transcribe the audio and extract **word-level timestamps** (`word.start`, `word.end`). It also detects silent pauses between segments and extracts waveform amplitude peaks via FFmpeg. If word-level alignment is unavailable for any segment, it falls back cleanly to segment-level timestamps.

---

### 4. How do you identify important Physics concepts?
The planner combines two signals:
1. **Visual context from OCR**: Question text, multiple-choice options, equations, and coordinate pairs extracted by RapidOCR.
2. **Spoken cues from the transcript**: Phrases introducing given values, formulas (*"is given as"*, *"under root"*), substitutions, intermediate calculations, and final answers (*"option number C"*).
When an external LLM key is configured in `.env`, an LLM performs semantic extraction into strict JSON; otherwise, our local Physics NLP + SymPy engine handles extraction deterministically.

---

### 5. How are equations extracted and generated?
Equations come from both OCR blocks on the slide and spoken mathematical phrases in the narration (for example, `"under root of x2 minus x1 whole square"` is normalized into `d = √((x_2 - x_1)^2 + (y_2 - y_1)^2)`). Our stroke compiler parses square roots (`\sqrt{...}`), fractions (`\frac{a}{b}`), superscripts, subscripts, and arrows into hierarchical drawable strokes.

---

### 6. How do you decide where annotations appear?
`image_analyzer.py` projects all OCR text boxes and high-contrast graphic contours onto a `24×14` occupancy grid while intentionally ignoring faint background watermarks (such as the gray PW center watermark). It then finds the largest contiguous free rectangles (`BlankZone`s). Slide overlays (`underline`, `highlight`, `circle`) anchor directly to their target OCR sub-bounding boxes, while written solution steps flow vertically inside the primary blank workspace without overlapping question text or corner logos.

---

### 7. How do you synchronize annotations with audio?
Each annotation carries a `narration_segment` string. `planner.py` slides a matching window across Whisper's word-level timestamps using token recall and sequence similarity, enforcing chronological order (`min_start`). It also ensures two writing animations don't overlap simultaneously, clamps all timestamps within `[0, audio_duration]`, and outputs a `sync_score` plus any validation warnings.

---

### 8. How does progressive handwriting animation work?
Instead of fading in a static font string, `strokes.py` decomposes every character and math symbol into ordered pen-down polylines using `HersheyFonts` (`futural` vector strokes), smoothed with Chaikin corner-cutting and slight hand slant. Each stroke gets a proportional `[t_start, t_end]` slice based on arc length. At any frame time `t`, we interpolate points along the active stroke by exact arc length and draw a subtle glowing nib dot at the pen tip.

---

### 9. How do you prevent incorrect Physics annotations?
1. The planner is strictly grounded in OCR text and Whisper words — it never invents arbitrary numbers.
2. **SymPy** verifies numeric intermediate equalities (such as `√(9 + 16) = √25`) and flags arithmetic mismatches.
3. The final numeric answer is cross-checked against the selected multiple-choice option text, surfacing any discrepancy in `understanding.conflicts`.
4. All annotations are editable in the UI before final export.

---

### 10. How does the video renderer work?
`video_renderer.py` prepares the slide at target resolution (`1920×1080`, 30 FPS) and maintains a `2x` supersampled canvas (`3840×2160`) for smooth anti-aliased lines. Strokes that finish before time `t` are permanently baked onto a cached canvas so static frames cost almost zero CPU, while active strokes are drawn progressively and downsampled with `INTER_AREA`. Raw `bgr24` frames are piped straight into `ffmpeg`, which encodes H.264 (`yuv420p`) video muxed with AAC audio into a fast-start MP4.

---

### 11. What are the current limitations?
- The deterministic local NLP fallback handles common kinematics/coordinate-geometry phrasing very well, while arbitrary advanced Physics derivations benefit from configuring an LLM API key in `.env`.
- Very complex multi-line calculus integrals or matrices aren't laid out as 2D grids yet in the Hershey math renderer.
- First-time Whisper execution downloads the model weights (~461 MB) if not already cached.

---

### 12. How would you scale this for thousands of educational videos?
- Move pipeline stages (`OCR`, `Whisper`, `Planning`, `FFmpeg`) into asynchronous job queues (e.g., Celery/Redis or Cloud Tasks) with GPU workers (`faster-whisper` on CUDA/MPS and hardware-accelerated NVENC/VideoToolbox encoding).
- Store uploaded assets, project JSONs, and rendered MP4s in object storage (S3/GCS) with CDN caching.
- Keep Whisper and OCR models loaded in persistent worker memory to eliminate cold-start latency.

---

### 13. What would you improve next?
- Add forced phoneme alignment (e.g., WhisperX) for even tighter multi-speaker Hinglish/Hindi word boundaries.
- Expand the math renderer to support 2D matrices, definite integral limits, and automatic vector/free-body diagram drawing (forces, angles, coordinate plots) driven by physics entities.
- Add multi-slide / PDF deck support so an entire lecture deck can be converted in one batch.
