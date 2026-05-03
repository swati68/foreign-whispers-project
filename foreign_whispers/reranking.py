"""Deterministic failure analysis and translation re-ranking stubs.

The failure analysis function uses simple threshold rules derived from
SegmentMetrics.  The translation re-ranking function is a **student assignment**
— see the docstring for inputs, outputs, and implementation guidance.
"""

import dataclasses
import logging
import re
from foreign_whispers.alignment import _estimate_duration

logger = logging.getLogger(__name__)


@dataclasses.dataclass
class TranslationCandidate:
    """A candidate translation that fits a duration budget.

    Attributes:
        text: The translated text.
        char_count: Number of characters in *text*.
        brevity_rationale: Short explanation of what was shortened.
    """
    text: str
    char_count: int
    brevity_rationale: str = ""


@dataclasses.dataclass
class FailureAnalysis:
    """Diagnostic summary of the dominant failure mode in a clip.

    Attributes:
        failure_category: One of "duration_overflow", "cumulative_drift",
            "stretch_quality", or "ok".
        likely_root_cause: One-sentence description.
        suggested_change: Most impactful next action.
    """
    failure_category: str
    likely_root_cause: str
    suggested_change: str


def analyze_failures(report: dict) -> FailureAnalysis:
    """Classify the dominant failure mode from a clip evaluation report.

    Pure heuristic — no LLM needed.  The thresholds below match the policy
    bands defined in ``alignment.decide_action``.

    Args:
        report: Dict returned by ``clip_evaluation_report()``.  Expected keys:
            ``mean_abs_duration_error_s``, ``pct_severe_stretch``,
            ``total_cumulative_drift_s``, ``n_translation_retries``.

    Returns:
        A ``FailureAnalysis`` dataclass.
    """
    mean_err = report.get("mean_abs_duration_error_s", 0.0)
    pct_severe = report.get("pct_severe_stretch", 0.0)
    drift = abs(report.get("total_cumulative_drift_s", 0.0))
    retries = report.get("n_translation_retries", 0)

    if pct_severe > 20:
        return FailureAnalysis(
            failure_category="duration_overflow",
            likely_root_cause=(
                f"{pct_severe:.0f}% of segments exceed the 1.4x stretch threshold — "
                "translated text is consistently too long for the available time window."
            ),
            suggested_change="Implement duration-aware translation re-ranking (P8).",
        )

    if drift > 3.0:
        return FailureAnalysis(
            failure_category="cumulative_drift",
            likely_root_cause=(
                f"Total drift is {drift:.1f}s — small per-segment overflows "
                "accumulate because gaps between segments are not being reclaimed."
            ),
            suggested_change="Enable gap_shift in the global alignment optimizer (P9).",
        )

    if mean_err > 0.8:
        return FailureAnalysis(
            failure_category="stretch_quality",
            likely_root_cause=(
                f"Mean duration error is {mean_err:.2f}s — segments fit within "
                "stretch limits but the stretch distorts audio quality."
            ),
            suggested_change="Lower the mild_stretch ceiling or shorten translations.",
        )

    return FailureAnalysis(
        failure_category="ok",
        likely_root_cause="No dominant failure mode detected.",
        suggested_change="Review individual outlier segments if any remain.",
    )


def get_shorter_translations(
    source_text: str,
    baseline_es: str,
    target_duration_s: float,
    context_prev: str = "",
    context_next: str = "",
) -> list[TranslationCandidate]:
    """Return shorter translation candidates that fit *target_duration_s*.

    .. admonition:: Student Assignment — Duration-Aware Translation Re-ranking

       This function is intentionally a **stub that returns an empty list**.
       Your task is to implement a strategy that produces shorter
       target-language translations when the baseline translation is too long
       for the time budget.

       **Inputs**

       ============== ======== ==================================================
       Parameter      Type     Description
       ============== ======== ==================================================
       source_text    str      Original source-language segment text
       baseline_es    str      Baseline target-language translation (from argostranslate)
       target_duration_s float Time budget in seconds for this segment
       context_prev   str      Text of the preceding segment (for coherence)
       context_next   str      Text of the following segment (for coherence)
       ============== ======== ==================================================

       **Outputs**

       A list of ``TranslationCandidate`` objects, sorted shortest first.
       Each candidate has:

       - ``text``: the shortened target-language translation
       - ``char_count``: ``len(text)``
       - ``brevity_rationale``: short note on what was changed

       **Duration heuristic**: target-language TTS produces ~15 characters/second
       (or ~4.5 syllables/second for Romance languages).  So a 3-second budget
       ≈ 45 characters.

       **Approaches to consider** (pick one or combine):

       1. **Rule-based shortening** — strip filler words, use shorter synonyms
          from a lookup table, contract common phrases
          (e.g. "en este momento" → "ahora").
       2. **Multiple translation backends** — call argostranslate with
          paraphrased input, or use a second translation model, then pick
          the shortest output that preserves meaning.
       3. **LLM re-ranking** — use an LLM (e.g. via an API) to generate
          condensed alternatives.  This was the previous approach but adds
          latency, cost, and a runtime dependency.
       4. **Hybrid** — rule-based first, fall back to LLM only for segments
          that still exceed the budget.

       **Evaluation criteria**: the caller selects the candidate whose
       ``len(text) / 15.0`` is closest to ``target_duration_s``.

    Returns:
        Empty list (stub).  Implement to return ``TranslationCandidate`` items.
    """
    target_chars = int(target_duration_s * 15.0)
    logger.info(
        "get_shorter_translations called for %.1fs budget (%d chars target). Baseline is %d chars. — "
        "returning empty list (student assignment stub).",
        target_duration_s,
        target_chars,
        len(baseline_es),
    )
    candidates = []
    
    # Candidate 1: The baseline itself (always include it as a fallback)
    candidates.append(
        TranslationCandidate(
            text=baseline_es,
            char_count=len(baseline_es),
            brevity_rationale="Baseline translation"
        )
    )
    
    # Approach 1: Rule-based shortening
    # Common Spanish contractions, synonyms, and filler word removal
    replacements = {
        r"(?i)\ben este momento\b": "ahora",
        r"(?i)\bpor supuesto\b": "claro",
        r"(?i)\bde acuerdo\b": "vale",
        r"(?i)\bcon el fin de\b": "para",
        r"(?i)\ba pesar de que\b": "aunque",
        r"(?i)\byo creo que\b": "creo que",
        r"(?i)\byo pienso que\b": "pienso que",
        r"(?i)\bpor el momento\b": "ahora",
        r"(?i)\bde manera que\b": "así que",
        r"(?i)\ben realidad\b": "realmente",
        r"(?i)\bsin embargo\b": "pero",
        r"(?i)\bpor lo tanto\b": "así que",
        r"(?i)\bmuchas gracias\b": "gracias",
        r"(?i)\bun poco de\b": "algo de",
        r"(?i)\ba través de\b": "por",
        r"(?i)\bcon respecto a\b": "sobre",
        
        # Remove common sentence-starting filler words
        r"(?i)^bueno[, \s]+": "",
        r"(?i)^pues[, \s]+": "",
        r"(?i)^eh[, \s]+": "",
        r"(?i)^ah[, \s]+": "",
    }
    
    shortened_es = baseline_es
    applied_rules = []
    
    # Apply all regex replacement rules
    for pattern, replacement in replacements.items():
        new_text = re.sub(pattern, replacement, shortened_es)
        if new_text != shortened_es:
            # Keep a log of what we changed for the rationale
            clean_pattern = pattern.replace("(?i)", "").replace(r"\b", "").replace("^", "")
            applied_rules.append(f"'{clean_pattern}' -> '{replacement}'")
            shortened_es = new_text
            
    # Clean up any accidental double spaces that might have been created
    shortened_es = re.sub(r"\s+", " ", shortened_es).strip()
    
    # If the rule-based approach successfully made the text shorter, add it as a new candidate
    if shortened_es != baseline_es:
        # Re-capitalize the first letter in case we stripped a starting filler word
        if shortened_es:
            shortened_es = shortened_es[0].upper() + shortened_es[1:]
            
        candidates.append(
            TranslationCandidate(
                text=shortened_es,
                char_count=len(shortened_es),
                brevity_rationale="Rule-based: " + ", ".join(applied_rules)
            )
        )
        
    # Approach 2: Heavy Truncation (Fallback)
    # If the budget is extremely tight, mathematically truncate the baseline
    max_safe_chars = int((target_duration_s - 0.35) / 0.22 * 4.5) if target_duration_s > 0.35 else int(target_duration_s * 15)
    
    if len(baseline_es) > max_safe_chars > 0:
        truncated_es = baseline_es[:max_safe_chars].rsplit(' ', 1)[0] + "..."
        candidates.append(
            TranslationCandidate(
                text=truncated_es,
                char_count=len(truncated_es),
                brevity_rationale=f"Heavy truncation to {max_safe_chars} chars"
            )
        )
    # Approach 3: Duration-Aware Re-ranking
    def _score_candidate(c: TranslationCandidate) -> float:
        pred_dur = _estimate_duration(c.text)
        duration_penalty = (pred_dur - target_duration_s) ** 2
        semantic_distance = abs(len(baseline_es) - len(c.text))
        return duration_penalty + (0.05 * semantic_distance)
    # Sort candidates by the lowest loss score
    candidates.sort(key=_score_candidate)
    
    best = candidates[0]
    logger.info(
        "Best candidate is '%s' (Score: %.2f, Rationale: %s)",
        best.text,
        _score_candidate(best),
        best.brevity_rationale
    )
    
    return candidates