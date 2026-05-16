# PhotoLove Agent

PhotoLove Agent is a local AI photo-retouching agent demo built for Stage 1 of the project plan.

It uses:

- Streamlit for the local UI
- Ollama for local LLM / vision model calls
- LangGraph for the agent workflow
- Pillow and OpenCV for free rule-based image editing
- Local JSON files for preference and feedback memory

Stage 1 editing supports global tuning plus lightweight face-aware retouching:

- brightness, contrast, saturation, warmth
- smoothing, sharpening, vignette
- face slimming, chin refinement, eye brightening, lip tint, face softening

## Stage 1 Models

Pull the local Ollama models first:

```bash
ollama pull qwen2.5
ollama pull llava
```

## Install

```bash
python -m pip install -e .
```

## Run

```bash
python -m streamlit run app.py
```

Then open:

```text
http://localhost:8501
```

## Workflow

```text
Upload photo
  -> Photo analysis with Ollama vision model
  -> Load preference memory
  -> Generate edit plans with Ollama text model
  -> Create 3 edited versions with Pillow / OpenCV
  -> Evaluate results
  -> Save user feedback
```

Feedback is saved in two forms:

- a readable `feedback_summary`
- executable `operation_preferences` that are blended into the next edit plans

Older text-only feedback is migrated into initial operation preferences when the profile is loaded.

## Privacy

Stage 1 runs locally. Uploaded photos, edited outputs, profiles, and feedback are stored under `data/`, which is ignored by git.

The Streamlit sidebar includes local data controls:

- `Clean Old Photos`: keep only the most recent photo runs
- `Clear Image Cache`: delete uploaded images and generated outputs while keeping feedback/profile memory
- `Reset Preference Memory`: reset the current profile while keeping the raw feedback history
- `Delete All Feedback Memory`: delete feedback history and reset the profile
