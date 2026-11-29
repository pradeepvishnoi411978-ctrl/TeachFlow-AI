# TeachFlow AI — Technical Audit & Root Cause Investigation Report

**Audit Date:** 2026-11-29  
**Workspace:** `/Users/sahilvishnoi-pradeep/Desktop/TEACHFLOW AI`  
**Audit Scope:** Strict read-only inspection & non-destructive diagnostic execution (zero source files modified).

---

## A. Current Application Architecture

### Frontend
- **Framework & Entry Points:** React 18.3.1 + TypeScript 5.6.3 + Vite 5.4.11 + Tailwind CSS 3.4.15 ([frontend/package.json](file:///Users/sahilvishnoi-pradeep/Desktop/TEACHFLOW%20AI/frontend/package.json), [frontend/src/main.tsx](file:///Users/sahilvishnoi-pradeep/Desktop/TEACHFLOW%20AI/frontend/src/main.tsx), [frontend/src/App.tsx](file:///Users/sahilvishnoi-pradeep/Desktop/TEACHFLOW%20AI/frontend/src/App.tsx)).
- **Dev Proxy:** `/api/*` proxies to `http://127.0.0.1:8000` ([frontend/vite.config.ts](file:///Users/sahilvishnoi-pradeep/Desktop/TEACHFLOW%20AI/frontend/vite.config.ts)).
- **API Client & Types:** Typed `fetch` wrapper in [frontend/src/api/client.ts](file:///Users/sahilvishnoi-pradeep/Desktop/TEACHFLOW%20AI/frontend/src/api/client.ts) and interfaces in [frontend/src/types.ts](file:///Users/sahilvishnoi-pradeep/Desktop/TEACHFLOW%20AI/frontend/src/types.ts).

### Backend
- **Framework & Entry Point:** FastAPI + Uvicorn ([backend/app/main.py](file:///Users/sahilvishnoi-pradeep/Desktop/TEACHFLOW%20AI/backend/app/main.py)) exposing CORS-enabled REST routes from [backend/app/api/projects.py](file:///Users/sahilvishnoi-pradeep/Desktop/TEACHFLOW%20AI/backend/app/api/projects.py).
- **API Routes (`backend/app/api/projects.py`):**
  - `GET /api/health` → `health_check()`
  - `GET /api/projects` → `list_projects()`
  - `POST /api/projects` → `create_project()`
  - `POST /api/projects/load-assignment` → `load_assignment_project()`
  - `GET /api/projects/{project_id}` → `get_project()`
  - `DELETE /api/projects/{project_id}` → `delete_project()`
  - `POST /api/projects/{project_id}/upload-image` → `upload_image()`
  - `POST /api/projects/{project_id}/upload-audio` → `upload_audio()`
  - `DELETE /api/projects/{project_id}/inputs/{kind}` → `remove_input()`
  - `POST /api/projects/{project_id}/import-gdrive` → `import_gdrive()`
  - `GET /api/projects/{project_id}/media/{kind}` → `serve_media()`
  - `POST /api/projects/{project_id}/process` → `process_project()` (spawns `_run_pipeline_background()` when `background=True`, or awaits `project_service.run_pipeline()` when `background=False`)
  - `PUT /api/projects/{project_id}/annotations` → `update_annotations()`
  - `POST /api/projects/{project_id}/annotations/{ann_id}/regenerate` → `regenerate_annotation()`
  - `POST /api/projects/{project_id}/export` → `export_project_video()`
  - `GET /api/projects/{project_id}/export-status` → `get_export_status()`
  - `GET /api/projects/{project_id}/exports/{export_id}/download` → `download_export()`
  - `GET /api/projects/{project_id}/report` → `get_processing_report()`

### Processing, Rendering & Storage Modules
- **Media Validation & Conversion:** [backend/app/utils/media.py](file:///Users/sahilvishnoi-pradeep/Desktop/TEACHFLOW%20AI/backend/app/utils/media.py) (`validate_image_file`, `convert_pdf_to_png`, `probe_audio_file`, `extract_waveform_peaks`, `download_from_url`).
- **Image Analysis & OCR:** [backend/app/processors/image_analyzer.py](file:///Users/sahilvishnoi-pradeep/Desktop/TEACHFLOW%20AI/backend/app/processors/image_analyzer.py) (`analyze_image`, `_get_ocr_engine`, `_classify_ocr_role`, `_split_inline_options`, `_extract_values_from_text`, `_find_blank_zones`).
- **Audio Decoding & Transcription:** [backend/app/processors/transcriber.py](file:///Users/sahilvishnoi-pradeep/Desktop/TEACHFLOW%20AI/backend/app/processors/transcriber.py) (`_decode_to_wav_16k`, `_get_whisper_model`, `transcribe_audio`).
- **Annotation Planner & Validation:** [backend/app/processors/planner.py](file:///Users/sahilvishnoi-pradeep/Desktop/TEACHFLOW%20AI/backend/app/processors/planner.py) (`generate_physics_plan`, `_call_llm_planner`, `_build_local_physics_plan`, `_build_general_solution_annotations`, `layout_and_validate_plan`, `_find_best_time_window`, `_spoken_math_to_notation`, `_verify_math_expression`).
- **Handwriting Stroke Compiler:** [backend/app/renderers/strokes.py](file:///Users/sahilvishnoi-pradeep/Desktop/TEACHFLOW%20AI/backend/app/renderers/strokes.py) (`generate_annotation_strokes`, `_layout_plain_token`, `_layout_math_expr_tracked`, `_compile_chunked_records`, `_allocate_stroke_timings`).
- **Video Renderer & Export:** [backend/app/renderers/video_renderer.py](file:///Users/sahilvishnoi-pradeep/Desktop/TEACHFLOW%20AI/backend/app/renderers/video_renderer.py) (`render_video_mp4`, `_prepare_background`, `_draw_stroke_on_canvas`, `compute_target_resolution`).
- **Persistence, Pipeline Orchestration & Caching:** No SQL/NoSQL database; JSON-on-disk persistence per project in `projects/<project_id>/project.json` and `projects/<project_id>/processing_report.json` managed by `ProjectService` ([backend/app/services/project_service.py](file:///Users/sahilvishnoi-pradeep/Desktop/TEACHFLOW%20AI/backend/app/services/project_service.py)). Exported `.mp4` files are written to `exports/<project_name>_<export_id>.mp4`.

---

## B. All Configured APIs & AI Models

| Component | Provider / Model | Configured? | Actually Called? | Working? |
|---|---|---|---|---|
| Image OCR | Local `rapidocr-onnxruntime` (`RapidOCR`) | Yes | Yes | **Partial / Weak on math**: reads clean typed prose, but corrupts math superscripts/subscripts (`(e^x + e^-x)` → `(e²+e-)`, `e^-x` → `er`) and reads smartboard UI chrome (`Menu`, `Select`, `20/68`) as formula/question/label noise. |
| Audio transcription | Local `faster-whisper` (`small`, `cpu`, `int8`, `vad_filter=False`, `word_timestamps=True`, FFmpeg 16kHz WAV decode) | Yes | Yes | **Broken on Hinglish/classroom speech**: works on clean synthetic English (`Test A`/`B`), but on real Hinglish Math audio (`a772e233c5`, 93.15s) auto-detected `hi`, emitted mixed Hindi/CJK/Spanish/Cyrillic gibberish, and **silently dropped 60.38s (`29.84s -> 90.22s`)**. |
| LLM / reasoning | OpenAI-compatible HTTP client (`LLM_API_KEY` / `OPENAI_API_KEY` / `GEMINI_API_KEY` via `httpx`); host env also has `NVIDIA_API_KEY` | **No** (all 3 supported keys `MISSING`; `NVIDIA_API_KEY` `PRESENT` but ignored in `resolve_llm_config()`) | **No** | **Not called** (`planner_mode` falls back 100% of the time to `local_nlp`). Note: `https://integrate.api.nvidia.com/v1/models` returned `HTTP 200` when probed with `NVIDIA_API_KEY`. |
| Annotation planning | Local regex/heuristic planner (`_build_local_physics_plan`) + SymPy arithmetic check + optional `_call_llm_planner` | Yes (offline local fallback active) | Yes (`_build_local_physics_plan` only) | **Broken for arbitrary uploads**: works for PW Distance demo (`is_distance_problem`), Ship/Lighthouse (`elev_dep_ctx`), and simple English `"X equals Y"` problems, but generates `0`–`1` trivial underlines or chopped words for Calculus/Hinglish/real uploads. |
| Handwriting generation | Local `HersheyFonts` (`scripts` cursive font) + Chaikin smoothing + stroke chunk timing | Yes | Yes | **Working** whenever valid `AnnotationItem`s reach it. |
| Video rendering | Local OpenCV (`cv2`, 2× supersampled) + `FFmpeg` (`libx264` CRF 18, `aac` 192k, original teacher audio) | Yes | Yes | **Working mechanically**, producing valid H.264/AAC MP4s — which makes empty/1-underline plans look like successful video exports. |

---

## C. APIs Actually Being Called

During any uploaded lesson in the current workspace:
1. **`GET /api/projects` & `GET /api/projects/{id}`** (local FastAPI state)
2. **`POST /api/projects/{id}/upload-image` & `upload-audio`** (PIL/FFprobe local validation)
3. **Local `RapidOCR()`** inside `analyze_image()`
4. **Local `ffmpeg` + `Faster-Whisper small (int8 CPU)`** inside `transcribe_audio()`
5. **Local Python regex planner `_build_local_physics_plan()`** inside `generate_physics_plan()` — **NO external LLM or Vision API is ever called** because `settings.resolve_llm_config()` returns `None`.
6. **Local `HersheyFonts` + `OpenCV` + `FFmpeg` MP4 encoder**

---

## D. Missing or Invalid API Configuration

Checked `backend/.env` (does not exist) and process environment variables (values not exposed):
- `LLM_API_KEY`: **MISSING**
- `LLM_BASE_URL`: **MISSING** (defaults to `https://api.openai.com/v1`)
- `LLM_MODEL`: **MISSING** (defaults to `gpt-4o-mini`)
- `OPENAI_API_KEY`: **MISSING**
- `GEMINI_API_KEY`: **MISSING**
- `NVIDIA_API_KEY`: **PRESENT** (length 70) and declared as a field on `Settings` in [config.py#L23](file:///Users/sahilvishnoi-pradeep/Desktop/TEACHFLOW%20AI/backend/app/config.py#L23), **but `Settings.resolve_llm_config()` ([config.py#L55-L78](file:///Users/sahilvishnoi-pradeep/Desktop/TEACHFLOW%20AI/backend/app/config.py#L55-L78)) never checks `self.NVIDIA_API_KEY`**. Because none of `LLM_API_KEY`, `OPENAI_API_KEY`, or `GEMINI_API_KEY` is set, `_call_llm_planner` is completely inactive.

> **Is LLM optional or mandatory right now?** In code, `_call_llm_planner` is treated as *optional* with a fallback to `_build_local_physics_plan`. In practice, **an AI reasoning/multimodal API is mandatory for arbitrary real teacher uploads**, because regexes cannot interpret calculus, non-template physics, OCR typos, or mixed Hinglish speech.

---

## E. Complete Upload-to-Video Execution Trace (Verified on Real Failed Upload `a772e233c5`)

Below is the exact execution trace observed in the user's latest real upload (`projects/a772e233c5`, uploaded `2026-11-29T15:47` IST, file `Screenshot 2026-11-29 at 3.40.19 PM.png` + `33WhatsApp Image 2026-11-29 at 15.43.22.mp3`):

| Stage | Input Received | Function Executed | Output Produced | Status & Next Stage |
|---|---|---|---|---|
| 1. Upload Handler | PNG (`2940×1648`, 1.12 MB) + MP3 (`48kHz stereo`, `93.152s`, mean `-14.5 dB`) | `upload_image()` → `attach_image()`, `upload_audio()` → `attach_audio()` | Files stored in `projects/a772e233c5/inputs/question.png` & `narration.mp3` | Succeeds; proceeds to pipeline |
| 2. Image Preprocessing | `question.png` (`2940×1648` smartboard photo with small white crop box at top-left `(e^x+e^-x)dy-(e^x-e^-x)dx=0`) | `analyze_image()` (dark smartboard `bg_gray` low; raw PNG passed directly to OpenCV & RapidOCR) | Reads whole screenshot without isolating smartboard UI toolbar chrome | Succeeds mechanically |
| 3. OCR Extraction | Raw OpenCV `img` | `_get_ocr_engine()(img)` + `_extract_values_from_text()` | **13 OCR blocks**, distorted math `(e²+e-) dy -(er-e-) dx=0`, toolbar noise (`ActivatePro...`, `Menu`, `Select`, `Pen`, `Undo`), and extracted **1 bogus value**: `{'text': 'x=0', 'kind': 'equation'}` | **Partial degradation #1** (math superscripts corrupted; UI chrome captured); continues |
| 4. Audio Decoding | `narration.mp3` (`93.152s`, `-14.5 dB` clear voice) | `_decode_to_wav_16k()` (`ffmpeg -ar 16000 -ac 1 pcm_s16le`) | Decodes clean 16kHz mono PCM WAV | Succeeds; proceeds |
| 5. Transcription | 16kHz WAV (`93.152s`) | `WhisperModel("small", "cpu", "int8").transcribe(..., vad_filter=False, condition_on_previous_text=False)` | Detected `language="hi"`. Produced 17 mangled segments (`किई क्我也 dobre`, `एकी powerie-x`, `जீ चेंकद στο Fre Teddy`) and **stopped transcribing from `29.84s` to `90.22s` (60.38s missing!)** | **CRITICAL FAILURE #1** (unusable multilingual hallucination + 60s hole); still returns 17 segments so pipeline proceeds |
| 6. Timestamp Extraction | Mangled 17 segments (`0.00s–91.62s`) | `transcribe_audio()` word timestamps | Attaches timestamps to hallucinated/Hindi tokens | Proceeds with bad tokens |
| 7. Annotation Planner | OCR `'x=0'` + mangled Hinglish transcript + `llm_cfg=None` | `generate_physics_plan()` → `_build_local_physics_plan()` → `_build_general_solution_annotations()` | Reading matcher underlines `'x=0'` `[7.78->8.78]`. Solution matcher finds `0` equations (`m_eq`, `2c`, `trig` all miss). **Total: 1 annotation (`a1: underline 'x=0'`)**, `formulas=[]`, `solution_steps=[]`, `final_answer=''` | **CRITICAL FAILURE #2** (`len(annotations) == 1` only!) |
| 8. JSON Validation | 1-item plan (`a1` only for `93.15s` video) | `layout_and_validate_plan()` + `run_pipeline()` check (`len(anns) == 0`) | `validation_issues = []`, **`sync_score = 1.0` (100%!)** because validation only blocks **`0`** annotations (`len == 0`), NOT degenerate 1-underline plans! | **False pass**; proceeds to strokes |
| 9. Stroke Generation | `[a1]` | `generate_annotation_strokes(a1)` | Compiles `1` red underline stroke (`total_strokes = 1`) | Succeeds (`> 0` check passes!) |
| 10. Timeline Sync | 1 stroke `[7.78s–8.78s]` | `run_pipeline()` stage `sync` | Reports `"Synced 1 steps (100% score)."` | False pass |
| 11. Video Rendering | Raw screenshot + `narration.mp3` + 1 stroke | `export_mp4()` → `render_video_mp4()` → `_verify_rendered_mp4()` | Writes [Question_1_83daa9bb.mp4](file:///Users/sahilvishnoi-pradeep/Desktop/TEACHFLOW%20AI/exports/Question_1_83daa9bb.mp4) (`3,452,807 bytes`, `92.98s`). Only 1s underline appears at `t=7.78s`; remaining 92s have **zero explanations**. | Marks **`status="exported"`** |

**First Stage Where Useful Data Fails:**
- **Stage 3 (OCR)** corrupts the math equation into `'x=0'` (destroying calculus symbols).
- **Stage 5 (Transcription)** fails fatally on real Indian Hinglish/code-switched math speech (hallucinations + 60s drop).
- **Stage 7 & 8 (Planner + Validation)** fail permanently: `_build_local_physics_plan` has zero reasoning ability without an LLM, and the validation gate lets a single 1-second underline pass as `"100% synced"`.

---

## F. Exact Reason Annotations Are Missing (or Degenerate to 1 Underline)

1. **No AI Reasoning Model is Active:** `resolve_llm_config()` returns `None` (`NVIDIA_API_KEY` ignored, no OpenAI/Gemini key). Every arbitrary upload relies solely on `_build_local_physics_plan()` (`planner.py`).
2. **Regex Solution Extraction Cannot Understand Real Math/Science/Hinglish:**
   - `_build_general_solution_annotations()` only writes equations if English Whisper text matches hardcoded `"triangle ADC"`/`"triangle BDC"` trig patterns OR inline `LHS = RHS` ASCII equations containing spoken `"is equal to"` / `"="` + digits/operators (`<= 40 chars`) — even in clean English **Test A** (`(e^x + e^-x) dy - (e^x - e^-x) dx = 0`), it produced bogus `given_values=['x = 0']` and a chopped `"y = log of e power x + e power -"` string!
   - When the teacher speaks Hinglish (`a772e233c5`), Whisper `small` outputs garbled Devanagari/CJK words (`जீ चेंकद`, `एकी power`) and skips `29.84s–90.22s`, so **zero solution steps, zero formulas, and zero conceptual notes** are extracted.
3. **Validation Gate Blind Spot:** Checking only `len(annotations) == 0` lets any accidental 1-underline artifact (like `'x=0'`) slip past Stages 7–9, report `100% sync score`, and export a 93-second almost-static video as `"exported"`.

---

## G. Exact Reason Old / Repeated Videos Occur

Inspection of `projects/`, `exports/`, [App.tsx](file:///Users/sahilvishnoi-pradeep/Desktop/TEACHFLOW%20AI/frontend/src/App.tsx), [projects.py](file:///Users/sahilvishnoi-pradeep/Desktop/TEACHFLOW%20AI/backend/app/api/projects.py), and [project_service.py](file:///Users/sahilvishnoi-pradeep/Desktop/TEACHFLOW%20AI/backend/app/services/project_service.py) explains both forms of repeated-video behavior:

1. **Deterministic Repetition on Re-Uploaded Questions (Observed Fact):**
   - Look at `exports/` on disk: three separate runs produced **byte-for-byte identical MP4 files** (`6,816,670 bytes`: `PW_Assignment___Distance_Between_Two_Poi_9b8a327a.mp4`, `2992da63.mp4`, `efd5a658.mp4`). Because OCR, Whisper, `local_nlp`, and stroke generation (`seed = abs(hash(ann.id))`) are strictly deterministic within a running server, uploading the same question again generates the **exact same minimal/template video every single time**, even after refreshing.
2. **`ProcessRequest.force_rerun` Defaults to `False` (`projects.py#L28`):**
   - If `/process` is invoked with default body (`force_rerun=False`), `run_pipeline()` skips `analyze_image()` and `transcribe_audio()` and reuses cached JSON in `project.json`. (Note: the React UI in [client.ts#L86](file:///Users/sahilvishnoi-pradeep/Desktop/TEACHFLOW%20AI/frontend/src/api/client.ts#L86) sends `force_rerun: true`.)
3. **Auto-Selection of Previous Project on Refresh (`App.tsx#L37-L42`):**
   - Reloading the browser automatically loads `list[0]` (the latest updated project) via `refreshProjects()`, and `ensureProject()` (`App.tsx#L86-L91`) attaches new uploads into the existing `activeProject` unless the user explicitly clicks `+ New Lesson`.
4. **Missing Cache-Control & Render-Loop Cancellation:**
   - `serve_media()` and `download_export()` in [projects.py](file:///Users/sahilvishnoi-pradeep/Desktop/TEACHFLOW%20AI/backend/app/api/projects.py#L167-L294) return `FileResponse` without `Cache-Control: no-store`.
   - `render_video_mp4()` (`video_renderer.py#L297-L343`) has no mid-loop cancellation check: if a user starts a new upload/job while a 90s FFmpeg render thread is running, the old thread keeps rendering until completion, while `_export_progress` lives purely in memory.

---

## H. Demo vs. Real-Upload Differences

Both demo (`Load PW Assignment`) and real uploads flow through `run_pipeline()` and `export_mp4()`, **however the planner contains two hardcoded demo/previous-question fast paths** inside [planner.py](file:///Users/sahilvishnoi-pradeep/Desktop/TEACHFLOW%20AI/backend/app/processors/planner.py):

1. **Built-in Demo Special Case (`planner.py#L819-L1044`):**
   - Triggered by `is_distance_problem = "under root" in lower_text and ("x2" in lower_text or "x 2" in lower_text)`.
   - Contains hardcoded target equations (`d = √((x_2 - x_1)^2 + (y_2 - y_1)^2)`, `(4 - 1)^2 + (6 - 2)^2`, `=> d = √(3^2 + 4^2)`, `= √(9 + 16) = √25`), hardcoded timestamp floor hints (`min_t=max(12.5, last_t)`, `25.0`, `35.0`, `44.9`, `51.8`, `56.5`, `60.0`), and custom word-chunk stroke splits (`speech_chunks`). Real uploads never get this.
2. **Previous Ship & Lighthouse Hardcoded Script (`planner.py#L257-L382`):**
   - Triggered by `elev_dep_ctx` / `trig_ctx` (`triangle ADC`, `10/CD`, `triangle BDC`, `h/CD`, `10 + 30`), paired with a bespoke `trig:elev=...` diagram template in [strokes.py#L833-L877](file:///Users/sahilvishnoi-pradeep/Desktop/TEACHFLOW%20AI/backend/app/renderers/strokes.py#L833-L877).
3. **Why This Causes the Illusion:**
   - The demo passes tests (`4/4` in `test_pipeline.py`) and looks effortless because its exact narration phrases and timing bounds are hardcoded in `planner.py`, whereas real uploaded problems (`a772e233c5`, Test A) only receive generic keyword regexes.

---

## I. Current Planner Capabilities & Limitations

- **What It Can Do:**
  - Align simple English typed questions with clean values (`10 kg`, `5 m/s`, `a) 25 J`) and simple single-variable spoken equations (`v = u + at`, `k = 1/2 * m * v^2`) into `HersheyFonts` script strokes + MCQ option ticks/circles.
- **Critical Limitations:**
  - **Zero genuine vision comprehension:** `generate_physics_plan()` never shows the question image pixels to any vision model when LLM is unconfigured (and even `_call_llm_planner()` only sends OCR text + blank zones, NOT the actual image!).
  - **Zero mathematical derivation capability:** Cannot rearrange differential equations, integrate, handle calculus/organic/vector notation, or solve unseen questions independently of exact `"LHS equals RHS"` phrasing.
  - **No Hindi/Hinglish spoken math parsing:** Relies solely on English regex keywords (`equals`, `plus`, `minus`, `times`, `option B`) — completely fails when Whisper transcribes Hinglish in Devanagari (`किई`, `अक्ज पलस`).
  - **UI chrome distraction:** Treats screenshot toolbars (`Menu`, `Select`, `Activate Pro`, `20/68`) as slide text (`ocr_1..ocr_13`) instead of cropping/ignoring peripheral chrome.

---

## J. Is a New API Genuinely Required? (Comparison & Minimal Recommendation)

**Yes — relying solely on local `RapidOCR` + `Faster-Whisper small` + regexes cannot reliably understand real teacher smartboard screenshots and Hinglish narration.**

Comparing practical options (without modifying any code yet):

| Need | Option 1 (Keep Offline / Free Local Only) | Option 2 (**NVIDIA NIM API — Already Available via Env `NVIDIA_API_KEY`**) | Option 3 (Google Gemini `gemini-2.5-flash` / `gemini-2.0-flash`) | Option 4 (OpenAI `gpt-4o-mini` + `gpt-4o-transcribe` / `whisper-1`) |
|---|---|---|---|---|
| **Image + Math Equation Understanding** | Weak (`RapidOCR` mangles `e^x`, matrices, integrals, handwriting) | **Strong** if paired with Vision VLM (e.g. Llama-3.2 Vision / Qwen-VL on NIM) | **Best overall** natively multimodal: accepts **image + raw MP3/audio** directly in one API | **Strong** Vision (`gpt-4o-mini`), requires separate audio STT call (`whisper-1` / `gpt-4o-mini-transcribe`) |
| **Hinglish Classroom Audio** | **Broken** (`small int8` skips 60s & hallucinates CJK/Spanish; `large-v3` locally is heavy/slow on CPU) | Text NIM only (still needs better STT: e.g. `faster-whisper medium`/`large-v3` or Groq/OpenAI/Gemini audio) | **Native multimodal audio** understands Hindi + English + Math (`e की power x dy`) cleanly | Strong (`whisper-1` / `gpt-4o-transcribe`), separate request & billing |
| **Availability in Current Setup** | Installed | **`NVIDIA_API_KEY` already present & `HTTP 200` on `/v1/models`** | Key currently missing | Key currently missing |
| **Relative Cost** | \$0 | Free tier / NIM credits (already provisioned) | Very low (~fraction of a cent/lesson) | Moderate per image + audio minute |
| **Integration Effort** | N/A | **Low** (wire `NVIDIA_API_KEY` into `resolve_llm_config()` + upgrade local Whisper or use Groq/Gemini STT) | **Very Low** (single multimodal `image + audio/transcript` call + timestamps) | Low–Medium |

**Smallest Practical Set Needed:**
1. **Wire a Vision + Reasoning LLM (`1 API`):** Either **Google Gemini (`gemini-2.5-flash`)** (which can natively listen to Hinglish teacher audio *and* look at the question screenshot simultaneously) OR **wire the already-present `NVIDIA_API_KEY`** with a vision+text model so image equations `(e^x + e^-x) dy - (e^x - e^-x) dx = 0` are read accurately instead of `'x=0'`.
2. **Fix Hinglish Math Audio Transcription:** Upgrade/fix transcription parameters (`language="en"` or `prompt="Physics Mathematics Hinglish lecture: dx, dy, e^x, sin, cos, tan, log, integrate"` + `faster-whisper medium` or cloud STT such as Gemini / Groq Whisper `large-v3`) **and** verify timestamp coverage (`last_seg_end` vs `duration`) so 60-second silent drops are flagged rather than ignored.
3. **Enforce Solution Completeness Validation:** Reject degenerate `1-underline` / `0-solution-step` plans when the teacher spoke for >15 seconds (`duration > 15s` with `solution_steps == 0` / `stroke_count < 15`), instead of exporting a fake `"100% synced"` video.

---

## K. Recommended Permanent Technical Architecture (Design Only — Not Implemented)

1. **True Multimodal Context to Planner (`planner.py`):** Pass both the **cropped/cleaned question image (base64)** and **OCR bounding boxes** + **word-timestamped transcript** to a Vision-capable LLM (structured JSON schema), while retaining `local_nlp` strictly as an offline backup — never hardcoded per demo question.
2. **Robust Audio Pipeline (`transcriber.py`):** Switch from `small` (`auto`) default to `medium` / multilingual Hinglish math prompt (`initial_prompt` with math symbols + disabling aggressive probability/compression skips) or cloud Whisper `large-v3` / Gemini audio, plus add coverage validation (`covered_speech_ratio`).
3. **Slide Content vs. Toolbar Chrome Filtering (`image_analyzer.py`):** Detect smartboard peripheral chrome (`Menu`, `Select`, `Pen`, top ads, page numbers `20/68`) and keep OCR focused on the problem canvas, plus support LaTeX math symbol normalization cleanly.
4. **Meaningful Validation Gate (`project_service.py`):** Treat a video >15s long with zero solution/concept steps (`len(solution_steps) == 0` and `< 2` meaningful content annotations) as a planning failure rather than letting a single 1s underline mark the export `"100% synced"`.
5. **No-Cache Media Serving & Explicit Fresh Job Handling (`projects.py`, `App.tsx`):** Add `Cache-Control: no-store` on `/media/*` and `/download`, add cooperative cancel flag inside `render_video_mp4()`, and require explicit `"New Upload"` project creation when replacing inputs after export.

---

## L. Files and Functions Needing Modification (Future Phase)

1. [backend/app/config.py](file:///Users/sahilvishnoi-pradeep/Desktop/TEACHFLOW%20AI/backend/app/config.py): `Settings.resolve_llm_config()`, `Settings.WHISPER_MODEL` / vision model config.
2. [backend/app/processors/transcriber.py](file:///Users/sahilvishnoi-pradeep/Desktop/TEACHFLOW%20AI/backend/app/processors/transcriber.py): `transcribe_audio()`, `_get_whisper_model()` (Hinglish prompt, decoding thresholds, large gaps detection).
3. [backend/app/processors/image_analyzer.py](file:///Users/sahilvishnoi-pradeep/Desktop/TEACHFLOW%20AI/backend/app/processors/image_analyzer.py): `analyze_image()`, `_classify_ocr_role()`, `_extract_values_from_text()` (smartboard toolbar filtering & math expression preservation).
4. [backend/app/processors/planner.py](file:///Users/sahilvishnoi-pradeep/Desktop/TEACHFLOW%20AI/backend/app/processors/planner.py): `_call_llm_planner()` (send actual question image + audio/transcript context), remove hardcoded demo-only bias where appropriate, improve general math/Hinglish local fallback.
5. [backend/app/services/project_service.py](file:///Users/sahilvishnoi-pradeep/Desktop/TEACHFLOW%20AI/backend/app/services/project_service.py) & [backend/app/renderers/video_renderer.py](file:///Users/sahilvishnoi-pradeep/Desktop/TEACHFLOW%20AI/backend/app/renderers/video_renderer.py): stricter plan completeness validation (block 1-underline silent exports), cooperative FFmpeg loop cancellation.
6. [backend/app/api/projects.py](file:///Users/sahilvishnoi-pradeep/Desktop/TEACHFLOW%20AI/backend/app/api/projects.py): `Cache-Control: no-store` on `serve_media()` and `download_export()`.

---

## M. Priority Order for Fixing

1. **P0 — Fix Hinglish + Math Transcription (`transcriber.py`)**: Without accurate transcription across full audio duration (eliminating the 60s gap & CJK/Devanagari garbling seen in `a772e233c5`), no planner can synchronize annotations accurately.
2. **P0 — Enable Vision + Reasoning LLM Planner (`config.py` + `planner.py`)**: Wire `NVIDIA_API_KEY` (or Gemini `gemini-2.5-flash` / OpenAI) and send the question image directly so math expressions (`(e^x + e^-x) dy - ...`), diagrams, and Hinglish explanations produce accurate step-by-step whiteboard equations.
3. **P1 — Block Degenerate 1-Annotation / Unsynced Exports (`project_service.py`)**: Prevent a 93-second lecture with only 1s underline from passing as `"exported"` / `"100% sync score"`.
4. **P1 — Smartboard Toolbar Filtering & Clean Math OCR (`image_analyzer.py`)**: Stop smartboard menus (`ActivatePro`, `Undo`, `20/68`) and naive `x=0` regex matches from polluting OCR values.
5. **P2 — No-Cache Headers & Mid-Render Job Cancellation (`projects.py`, `video_renderer.py`)**: Eliminate stale media cache headers and background render overlap.

---

## N. Actual Tests Performed & Results (Read-Only Diagnostic Run)

### 1. Real User Upload Inspection (`projects/a772e233c5` — Differential Equation in Hinglish)
- **Image:** `projects/a772e233c5/inputs/question.png` (`1,121,862 bytes`, SHA256 `fd63e4174543e034d371b134f649a0e4fbaf11b005ed215cb1e641ce6460b1c3`)
- **Audio:** `projects/a772e233c5/inputs/narration.mp3` (`3,726,085 bytes`, SHA256 `41cf0751b2718c7df4711c87dda43d4b35e260d8a53e2e18b3051e65b88943b7`, `93.152s`, `mean_volume=-14.5 dB`)
- **OCR Output:** `13` blocks, equation distorted to `(e²+e-) dy -(er-e-) dx=0`, extracted 1 value `'x=0'`.
- **Transcript Output:** `hi` language, `17` garbled segments (`किई क्我也 dobre` ... `जீ चेंकद στο Fre Teddy`), **`60.38s` (`29.84s–90.22s`) completely missing**.
- **Planner Output:** `1` annotation (`a1: underline 'x=0'` `[7.78s–8.78s]`), `1` stroke total, `solution_steps=[]`.
- **Exported MP4:** `exports/Question_1_83daa9bb.mp4` (`3,452,807 bytes`, SHA256 `c3210af6bd7d30edfabb278a86d5d6518fed5de304937161f6268dd115f8daee`, `1920x1080`, `92.98s`). Frame diff vs raw slide stayed essentially constant after `8.2s` (`25,666` → `25,975 px` through `90s`, vs `25,298 px` baseline YUV420p resize diff at `4.0s`) — confirming **zero solution handwriting appeared anywhere in the 93s video**.

### 2. Test A — Clean Differential Equation (Never-Processed PNG + Clean English MP3)
- **Image SHA256:** `add6501861874fbe...` | **Audio SHA256:** `bfb43f4d7bf74f6e...`
- **OCR Output:** `['Solve:(e^x+e^-x) dy- (e^x-e^-x) dx = 0', 'Find general solution y in terms of x.']`
- **Transcript (`en`, `22.222s`, `7` segs):** Full clean English calculus explanation.
- **Planner Output (`local_nlp`):** `2` annotations (`36` strokes): `a1` (`underline 'Solve'`), `s1` (`equation 'y = log of e power x + e power -'` — truncated English prose, bogus `given_values=['x = 0']`, `final_answer=''`).
- **Exported MP4:** `1280x720`, `22.22s`, `405,842 bytes`, SHA256 `d30cb546ac4f6a74...`, end-frame diff `4,762 px`. **Result:** Rendered video was distinct, but planner output was mathematically incomplete and garbled.

### 3. Test B — Kinetic Energy Numerical MCQ (Never-Processed PNG + Clean English MP3)
- **Image SHA256:** `be4fe9d3fb0d16dc...` | **Audio SHA256:** `eb349546efddd3d9...`
- **OCR Output:** `['Q. A body of mass 4 kg moves with velocity 5 m/s.', 'Find its kinetic energy K.', 'a)25J', 'b)50 J', 'c)100J', 'd)10 J']`
- **Transcript (`en`, `26.79s`, `4` segs):** Clean English numerical + option explanation.
- **Planner Output (`local_nlp`):** `12` annotations (`102` strokes): `a1–a3` underlines, `a4–a7` option ticks, `s1` (`'k = 1 / 2 * m * v ^2'`), `s2` (`'k = 0.5 * 4 * 25 final'`), `s3` (`'answer K = 50 J'`), `opt_final_hl` (`'b)50 J'`), `opt_final_circle` (`'(B)'`).
- **Exported MP4:** `1280x720`, `26.79s`, `560,395 bytes`, SHA256 `0f48c50f383fa755...`, end-frame diff `15,169 px`. **Result:** Distinct video with full annotations, though prose leakage (`final`, `answer`) appeared in equations.

### 4. Built-in Demo & NVIDIA Endpoint Check
- **Demo Assets:** `assets/original/question_slide.png` (`sha256: b4422f2a...`) & `teacher_narration.mp3` (`sha256: 22e97f81...`) rely on bespoke `is_distance_problem` logic (`planner.py#L819-L1044`).
- **NVIDIA API Models Probe:** `GET https://integrate.api.nvidia.com/v1/models` with env `NVIDIA_API_KEY` returned `HTTP 200`.

---

## O. What Remains Unverified

1. **Inference Quota / Latency on Specific NVIDIA NIM Chat & Vision Models:** Only `GET /v1/models` (`HTTP 200`) was probed; no chat/vision completion request was sent during this audit.
2. **Hinglish Audio Recovery Accuracy with `faster-whisper medium`/`large-v3` or Cloud STT on `a772e233c5/inputs/narration.mp3`:** Not executed yet (audit strictly avoided changing transcription code/settings).
3. **Live Browser Reload / Network Header Timing Under Simultaneous Concurrent Tabs:** Verified statically from `FileResponse` / `App.tsx` code and historical identical-byte exports in `exports/`, not re-reproduced in an active multi-tab race during this read-only audit.

---

**Ready for your approval** before implementing the fixes prioritized in Section M.
