"""Clip-level alignment quality metrics.

Extracted from notebooks/foreign_whispers_pipeline.ipynb (M8-align).
Imports from foreign_whispers.alignment — no other dependencies.
"""
import statistics as _stats

from foreign_whispers.alignment import (
    AlignAction,
    AlignedSegment,
    SegmentMetrics,
    decide_action,
)


def clip_evaluation_report(
    metrics: list[SegmentMetrics],
    aligned: list[AlignedSegment],
) -> dict:
    """Return a summary dict of alignment quality metrics for one clip.

    Keys:
        mean_abs_duration_error_s: Mean |predicted_tts_s - source_duration_s| per segment.
        pct_severe_stretch: % of aligned segments with stretch_factor > 1.4.
        n_gap_shifts: Number of segments resolved via gap-shift.
        n_translation_retries: Number of segments that required re-ranking.
        total_cumulative_drift_s: End-to-end drift introduced by gap-shifts.
    """
    if not metrics:
        return {
            "mean_abs_duration_error_s": 0.0,
            "pct_severe_stretch":        0.0,
            "n_gap_shifts":              0,
            "n_translation_retries":     0,
            "total_cumulative_drift_s":  0.0,
        }

    errors    = [abs(m.predicted_tts_s - m.source_duration_s) for m in metrics]
    n_severe  = sum(1 for a in aligned if a.stretch_factor > 1.4)
    n_shifted = sum(1 for a in aligned if a.action == AlignAction.GAP_SHIFT)
    n_retry   = sum(1 for m in metrics if decide_action(m) == AlignAction.REQUEST_SHORTER)
    drift     = (
        aligned[-1].scheduled_end - aligned[-1].original_end
        if aligned else 0.0
    )

    return {
        "mean_abs_duration_error_s": round(_stats.mean(errors), 3),
        "pct_severe_stretch":        round(100 * n_severe / max(len(metrics), 1), 1),
        "n_gap_shifts":              n_shifted,
        "n_translation_retries":     n_retry,
        "total_cumulative_drift_s":  round(drift, 3),
    }

import math

def _calculate_wer(reference: str, hypothesis: str) -> float:
    """Calculate Word Error Rate (WER) using difflib as a fast Levenshtein proxy."""
    import difflib
    ref_words = reference.lower().split()
    hyp_words = hypothesis.lower().split()
    if not ref_words: return 0.0
    
    matcher = difflib.SequenceMatcher(None, ref_words, hyp_words)
    # 1.0 - ratio() gives a good 0-1 proxy for error rate
    return 1.0 - matcher.ratio()

def _cosine_similarity(v1: list[float], v2: list[float]) -> float:
    """Calculate cosine similarity between two embedding vectors."""
    if not v1 or not v2: return 0.0
    dot = sum(a * b for a, b in zip(v1, v2))
    mag1 = math.sqrt(sum(a * a for a in v1))
    mag2 = math.sqrt(sum(b * b for b in v2))
    if mag1 * mag2 == 0: return 0.0
    return dot / (mag1 * mag2)

def generate_quality_scorecard(
    metrics: list[SegmentMetrics],
    aligned: list[AlignedSegment],
    stt_roundtrip_texts: list[str] = None,
    source_embeddings: list[list[float]] = None,
    target_embeddings: list[list[float]] = None,
) -> dict:
    """Multi-dimensional dubbing quality scorecard.
    
    Evaluates across 4 core dimensions:
    1. Timing Accuracy: Drift and severe stretch percentage
    2. Intelligibility: STT Round-trip Word Error Rate (WER)
    3. Semantic Fidelity: Embedding cosine similarity
    4. Naturalness: Variance in speaking rate (syllables/sec)
    """
    # 1. Timing Accuracy (Reuse the existing function)
    timing = clip_evaluation_report(metrics, aligned)
    
    # 2. Naturalness (Speaking Rate Variance)
    # A high variance means the speaker constantly speeds up and slows down unnaturally
    rates = []
    for a in aligned:
        dur = a.scheduled_end - a.scheduled_start
        if dur > 0:
            # We use chars/3 as a rough syllable proxy for general speaking rate
            rates.append((len(a.text) / 3.0) / dur)
    
    rate_variance = _stats.variance(rates) if len(rates) > 1 else 0.0
    
    # 3. Intelligibility (STT Round-trip)
    # Compare what the TTS was supposed to say vs what Whisper heard it say
    mean_wer = None
    if stt_roundtrip_texts and len(stt_roundtrip_texts) == len(aligned):
        wers = [
            _calculate_wer(a.text, stt) 
            for a, stt in zip(aligned, stt_roundtrip_texts)
        ]
        mean_wer = _stats.mean(wers)
        
    # 4. Semantic Fidelity (Embeddings)
    # Ensure the translated text means the exact same thing as the source text
    mean_sim = None
    if source_embeddings and target_embeddings and len(source_embeddings) == len(target_embeddings):
        sims = [
            _cosine_similarity(src, tgt)
            for src, tgt in zip(source_embeddings, target_embeddings)
        ]
        mean_sim = _stats.mean(sims)

    # Compile the final scorecard
    return {
        "Timing Accuracy": {
            "Total Drift (s)": timing["total_cumulative_drift_s"],
            "Severe Stretch %": timing["pct_severe_stretch"],
            "Mean Error (s)": timing["mean_abs_duration_error_s"]
        },
        "Naturalness": {
            "Speaking Rate Variance": round(rate_variance, 3),
        },
        "Intelligibility": {
            "STT Round-trip WER": round(mean_wer, 3) if mean_wer is not None else "N/A (Provide STT texts)",
        },
        "Semantic Fidelity": {
            "Embedding Similarity": round(mean_sim, 3) if mean_sim is not None else "N/A (Provide embeddings)",
        }
    }