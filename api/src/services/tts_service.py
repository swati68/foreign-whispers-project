"""HTTP-agnostic service wrapping TTS engine functions."""

import pathlib
from pathlib import Path
from typing import Any
import json
import re

from api.src.services.tts_engine import text_file_to_speech as tts_text_file_to_speech


class TTSService:
    """Thin wrapper around the TTS pipeline.

    Accepts *ui_dir* and a pre-loaded *tts_engine* via constructor injection.
    """

    def __init__(self, ui_dir: Path, tts_engine: Any) -> None:
        self.ui_dir = ui_dir
        self.tts_engine = tts_engine

    def text_file_to_speech(self, source_path: str, output_path: str, *, alignment: bool | None = None, speaker_wav: str | None = None, voice_map: dict | None = None) -> None:
        """Generate time-aligned TTS audio from a translated JSON transcript."""
        # # 1. Load the transcript and available voices
        # with open(source_path) as f:
        #     data = json.load(f)
            
        # segments = data.get("segments", [])
        # lang = data.get("language", "es")
        
        # speakers_dir = self.ui_dir.parent / "speakers" / lang
        # available_voices = sorted([f.name for f in speakers_dir.glob("*.wav")]) if speakers_dir.exists() else []
        # speaker_to_voice = {}
        
        # # 2. Create an interceptor to dynamically inject the speaker_wav argument
        # class SpeakerWrapper:
        #     def __init__(self, base_engine):
        #         self.base = base_engine
                
        #     def tts_to_file(self, text: str, file_path: str, **kwargs):
        #         # Extract segment index from file_path (e.g. "seg_0.wav")
        #         match = re.search(r"seg_(\d+)\.wav$", file_path)
                
        #         # Only inject voices if the base engine is ChatterboxClient
        #         if match and self.base and type(self.base).__name__ == "ChatterboxClient":
        #             idx = int(match.group(1))
        #             if idx < len(segments):
        #                 speaker = segments[idx].get("speaker", "SPEAKER_00")
                        
        #                 # Map each new speaker to the next available voice (round-robin strategy)
        #                 if speaker not in speaker_to_voice:
        #                     if available_voices:
        #                         v = available_voices[len(speaker_to_voice) % len(available_voices)]
        #                         speaker_to_voice[speaker] = f"{lang}/{v}"
        #                     else:
        #                         speaker_to_voice[speaker] = ""
                                
        #                 voice_file = speaker_to_voice[speaker]
        #                 if voice_file:
        #                     kwargs["speaker_wav"] = voice_file
                            
        #         # Pass the modified kwargs through to the real engine
        #         if self.base:
        #             return self.base.tts_to_file(text, file_path, **kwargs)
                
        # # 3. Pass the wrapper into the time-stretching pipeline
        # wrapper = SpeakerWrapper(self.tts_engine) if self.tts_engine else None
        # tts_text_file_to_speech(source_path, output_path, wrapper, alignment=alignment, speaker_wav=speaker_wav)
        tts_text_file_to_speech(source_path, output_path, self.tts_engine, alignment=alignment, speaker_wav=speaker_wav, voice_map=voice_map)
        #tts_text_file_to_speech(source_path, output_path, self.tts_engine, alignment=alignment)


    @staticmethod
    def title_for_video_id(video_id: str, search_dir: pathlib.Path) -> str | None:
        """Find a title by scanning *search_dir* for JSON files."""
        for f in search_dir.glob("*.json"):
            return f.stem
        return None

    def compute_alignment(
        self,
        en_transcript: dict,
        es_transcript: dict,
        silence_regions: list[dict],
        max_stretch: float = 1.4,
    ) -> list:
        """Run global alignment over EN and ES transcripts.

        Returns list[AlignedSegment].  Combines compute_segment_metrics and
        global_align into a single facade call for use by the align router.
        """
        from foreign_whispers.alignment import compute_segment_metrics, global_align
        metrics = compute_segment_metrics(en_transcript, es_transcript)
        return global_align(metrics, silence_regions, max_stretch)
