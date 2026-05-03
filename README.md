# Foreign Whispers

**Submitted by:** Swati Singh (ss20478) and Shini Agarwal (sa9899)

## Project Overview

This project implements an end-to-end automated video dubbing pipeline. It takes an English source video (e.g., a YouTube interview), transcribes the audio, translates it to a target language (Spanish), performs speaker diarization to assign unique voices to different speakers, synthesizes the translated text into time-aligned speech, and stitches it all back together with perfectly synced subtitles.

---

## Major Work Done & Strategies

### 1. Speaker Diarization & Voice Propagation (Notebook 4)
*   **Strategy Used:** We integrated `pyannote.audio` to identify discrete speaker segments in the original audio. Instead of just isolating audio, we wrote a unified `_propagate_speakers` pipeline that intelligently injects these speaker labels (`SPEAKER_00`, `SPEAKER_01`, etc.) directly into both the Youtube Captions transcription JSON and the Translation JSON. 
*   **Challenges Faced:** The primary challenge was ensuring that the diarization output perfectly mapped onto the existing segments without corrupting the JSON schema or losing text. We had to implement a robust intersection algorithm to assign the "best" speaker to each pre-defined segment to maintain downstream compatibility.

### 2. TTS, Voice Cloning & Temporal Alignment (Notebook 5)
*   **Strategy Used:** To make the dubbing sound natural, we mapped the propagated speaker labels to specific reference `.wav` files. This allows the Chatterbox TTS engine to perform zero-shot voice cloning, giving each speaker a distinct voice. We also implemented time-stretching and alignment so the translated Spanish audio correctly fits within the visual timing constraints of the original English speaker.
*   **Challenges Faced:** 
    *   **Lazy Loading:** Initially, eager initialization of the heavy fallback Coqui TTS model at API startup caused the FastAPI server to hang or become "unreachable." We resolved this by refactoring the pipeline to use lazy initialization—only loading the TTS model after cache checks.
    *   **Concurrency Race Conditions:** To speed up generation, we utilized a `ThreadPoolExecutor` to synthesize segments concurrently. However, when multiple threads attempted to upload the exact same reference voice file (e.g., `SPEAKER_00.wav`) to the Chatterbox `/upload` endpoint simultaneously, it caused a file-locking race condition resulting in `500 Internal Server Errors` and silent audio generation. We engineered a workaround by attaching unique UUIDs to the metadata filename during upload, completely bypassing the server-side collision.

### 3. Video Stitching & Subtitles (Integration)
*   **Strategy Used:** For the final assembly, we used `ffmpeg` to remux the synthesized audio track into the original video container without re-encoding the video frames (`-c:v copy`). This ensures the dubbing process is instantaneous and lossless for video quality.

---

## Execution
The entire pipeline is successfully containerized and orchestrated via Docker, delegating GPU-heavy tasks (Whisper and Chatterbox TTS) to dedicated hardware while the API orchestrates the data flow. We used Lightning AI services to acquire GPU instances for running our models.