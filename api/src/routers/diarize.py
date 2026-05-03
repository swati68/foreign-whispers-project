"""POST /api/diarize/{video_id} — speaker diarization (issue fw-lua)."""

import asyncio
import json
import subprocess

from fastapi import APIRouter, HTTPException

from api.src.core.config import settings
from api.src.core.dependencies import resolve_title
from api.src.schemas.diarize import DiarizeResponse
from api.src.services.alignment_service import AlignmentService
from foreign_whispers.diarization import assign_speakers

router = APIRouter(prefix="/api")

_alignment_service = AlignmentService(settings=settings)


def _propagate_speakers(title: str, diar_segments: list[dict]) -> None:
    """Assign speaker labels to both the whisper transcription and translation JSONs."""
    for path in (
        settings.transcriptions_dir / f"{title}.json",
        settings.translations_dir / f"{title}.json",
    ):
        if path.exists():
            data = json.loads(path.read_text())
            data["segments"] = assign_speakers(data.get("segments", []), diar_segments)
            path.write_text(json.dumps(data))


@router.post("/diarize/{video_id}", response_model=DiarizeResponse)
async def diarize_endpoint(video_id: str):
    """Run speaker diarization on a video's audio track.

    Steps:
    1. Extract audio from video via ffmpeg
    2. Run pyannote diarization
    3. Cache and return speaker segments
    """
    title = resolve_title(video_id)
    if title is None:
        raise HTTPException(status_code=404, detail=f"Video {video_id} not found")

    diar_dir = settings.diarizations_dir
    diar_dir.mkdir(parents=True, exist_ok=True)
    diar_path = diar_dir / f"{title}.json"

    if diar_path.exists():
        # Load cached diarization
        data = json.loads(diar_path.read_text())
        speakers = data.get("speakers", [])
        diar_segments = data.get("segments", [])
        skipped = True
    else:
        # ---- YOUR CODE HERE ----
        # Step 1: Extract audio from video
        video_path = settings.videos_dir / f"{title}.mp4"
        audio_path = diar_dir / f"{title}.wav"
        subprocess.run([
            "ffmpeg", "-i", str(video_path),
            "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-y", str(audio_path)
        ], check=True)

        # Step 2: Run diarization
        diar_segments = _alignment_service.diarize(str(audio_path))

        # Step 3: Extract unique speakers
        speakers = sorted(set(s["speaker"] for s in diar_segments))

        # Step 4: Cache result
        result = {"speakers": speakers, "segments": diar_segments}
        diar_path.write_text(json.dumps(result))
        skipped = False

    # --- TASK 3.1: Propagate speakers into transcription + translation ---
    _propagate_speakers(title, diar_segments)

    return DiarizeResponse(
        video_id=video_id, speakers=speakers, segments=diar_segments, skipped=skipped
    )