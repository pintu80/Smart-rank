"""
scorer.py
---------
Scores each candidate against a job description using 5 signals,
combines them into one composite score, and generates a plain-English
explanation for every ranking decision.

Scoring weights:
  Semantic fit    35%
  Skill match     25%
  Experience      20%
  Behavioural     12%
  Education        8%

Team Aaravian | INDIA RUNS Hackathon 2026
"""

import math
from src.embeddings.embedder import embed, embed_many, semantic_similarity

# ── Signal weights (must add up to 1.0) ──────────────────────────────────────
WEIGHTS = {
    "semantic":     0.35,
    "skill":        0.25,
    "experience":   0.20,
    "behavioural":  0.12,
    "education":    0.08,
}

# ── Education level scores ────────────────────────────────────────────────────
EDUCATION_SCORES = {
    "phd":        1.0,
    "doctorate":  1.0,
    "masters":    0.85,
    "mba":        0.85,
    "mtech":      0.85,
    "msc":        0.85,
    "bachelors":  0.70,
    "btech":      0.70,
    "be":         0.70,
    "bsc":        0.70,
    "diploma":    0.50,
    "12th":       0.35,
    "10th":       0.20,
}


# ── Individual signal scorers ─────────────────────────────────────────────────

def score_semantic(jd_vec, candidate_vec) -> float:
    """
    How well does the candidate's profile meaning match the JD?
    Returns a value between 0 and 1.
    """
    raw = semantic_similarity(jd_vec, candidate_vec)
    # Clip to 0-1 just in case of floating point edge cases
    return max(0.0, min(1.0, raw))


def score_skills(required_skills: list[str], candidate_skills: list[str]) -> float:
    """
    What fraction of the required skills does the candidate have?
    Returns 0 if no skills are required (to avoid division by zero).
    """
    if not required_skills:
        return 0.5  # No requirements listed — give a neutral score

    required = set(required_skills)
    candidate = set(candidate_skills)

    matched = required & candidate
    return len(matched) / len(required)


def score_experience(required_years: float, candidate_years: float) -> float:
    """
    How well does the candidate's experience match the requirement?
    - Exactly meeting the requirement = 0.85
    - More than required = up to 1.0 (with diminishing returns)
    - Below requirement = scaled down proportionally
    """
    if required_years <= 0:
        # No experience required — give everyone a decent score
        return 0.75

    if candidate_years >= required_years:
        # Over-qualified bonus, capped at 1.0
        surplus_ratio = (candidate_years - required_years) / max(required_years, 1)
        bonus = min(0.15, surplus_ratio * 0.05)
        return min(1.0, 0.85 + bonus)
    else:
        # Under-qualified — proportional penalty
        return (candidate_years / required_years) * 0.85


def score_behavioural(last_active_days_ago: float) -> float:
    """
    How recently active is the candidate?
    Uses exponential decay: score drops off as days increase.
    - Active within 7 days  → ~1.0
    - Active within 30 days → ~0.72
    - Active within 90 days → ~0.40
    - 365+ days             → ~0.03
    """
    decay_rate = 0.01
    return math.exp(-decay_rate * last_active_days_ago)


def score_education(education_text: str) -> float:
    """
    Returns a score based on the candidate's highest education level.
    Checks for keywords in the education text.
    """
    for keyword, score in EDUCATION_SCORES.items():
        if keyword in education_text:
            return score
    return 0.5  # Unknown or not specified — neutral score


# ── Main scoring function ─────────────────────────────────────────────────────

def build_explanation(
    semantic: float,
    skill: float,
    experience: float,
    behavioural: float,
    education: float,
    required_skills: list[str],
    candidate_skills: list[str],
    required_years: float,
    candidate_years: float,
) -> str:
    """
    Builds a one-line human-readable explanation of the ranking.
    """
    parts = []

    if semantic >= 0.80:
        parts.append("strong semantic match with the job description")
    elif semantic >= 0.60:
        parts.append("moderate semantic match with the job description")
    else:
        parts.append("low semantic match with the job description")

    matched_skills = set(required_skills) & set(candidate_skills)
    if skill >= 0.80:
        parts.append(f"high skill overlap ({len(matched_skills)}/{len(required_skills)} required skills matched)")
    elif skill >= 0.50:
        parts.append(f"partial skill overlap ({len(matched_skills)}/{len(required_skills)} required skills matched)")
    else:
        parts.append(f"low skill overlap ({len(matched_skills)}/{len(required_skills)} required skills matched)")

    if candidate_years >= required_years and required_years > 0:
        parts.append(f"{int(candidate_years)} years of experience meets the requirement")
    elif required_years > 0:
        parts.append(f"experience below requirement ({int(candidate_years)} vs {int(required_years)} years needed)")

    if behavioural >= 0.70:
        parts.append("recently active profile")
    elif behavioural >= 0.30:
        parts.append("moderately active profile")
    else:
        parts.append("profile not recently active")

    return ". ".join(parts).capitalize() + "."


def score_candidate(jd: dict, candidate: dict, jd_vec, candidate_vec) -> dict:
    """
    Scores a single candidate against the JD and returns a full result dict.
    """
    sem   = score_semantic(jd_vec, candidate_vec)
    skill = score_skills(jd["required_skills"], candidate["skills"])
    exp   = score_experience(jd["min_experience_years"], candidate["experience_years"])
    beh   = score_behavioural(candidate["last_active_days_ago"])
    edu   = score_education(candidate["education"])

    composite = (
        WEIGHTS["semantic"]    * sem   +
        WEIGHTS["skill"]       * skill +
        WEIGHTS["experience"]  * exp   +
        WEIGHTS["behavioural"] * beh   +
        WEIGHTS["education"]   * edu
    )

    explanation = build_explanation(
        sem, skill, exp, beh, edu,
        jd["required_skills"],
        candidate["skills"],
        jd["min_experience_years"],
        candidate["experience_years"],
    )

    return {
        "candidate_id":       candidate["candidate_id"],
        "name":               candidate["name"],
        "composite_score":    round(composite, 4),
        "semantic_score":     round(sem, 4),
        "skill_match_score":  round(skill, 4),
        "experience_score":   round(exp, 4),
        "behavioural_score":  round(beh, 4),
        "education_score":    round(edu, 4),
        "explanation":        explanation,
    }


def rank_candidates(jd: dict, candidates: list[dict]) -> list[dict]:
    """
    Scores all candidates against the JD and returns them sorted by
    composite_score (highest first), with rank numbers added.
    """
    print(f"Embedding job description ...")
    jd_vec = embed(jd["full_text"])

    print(f"Embedding {len(candidates)} candidate profiles ...")
    candidate_texts = [c["full_text"] for c in candidates]
    candidate_vecs  = embed_many(candidate_texts)

    print("Scoring candidates ...")
    results = []
    for i, candidate in enumerate(candidates):
        result = score_candidate(jd, candidate, jd_vec, candidate_vecs[i])
        results.append(result)

    # Sort by composite score, highest first
    results.sort(key=lambda x: x["composite_score"], reverse=True)

    # Add rank numbers
    for rank, result in enumerate(results, start=1):
        result["rank"] = rank

    # Reorder keys so rank is first
    ordered = []
    for r in results:
        ordered.append({
            "rank":              r["rank"],
            "candidate_id":      r["candidate_id"],
            "name":              r["name"],
            "composite_score":   r["composite_score"],
            "semantic_score":    r["semantic_score"],
            "skill_match_score": r["skill_match_score"],
            "experience_score":  r["experience_score"],
            "behavioural_score": r["behavioural_score"],
            "education_score":   r["education_score"],
            "explanation":       r["explanation"],
        })

    return ordered
