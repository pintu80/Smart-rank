"""
parser.py
---------
Parses job descriptions and candidate profiles into a clean,
normalised format that the rest of the pipeline can work with.

Team Aaravian | INDIA RUNS Hackathon 2026
"""

import re
from typing import Any


def parse_job_description(jd: dict) -> dict:
    """
    Takes a raw job description dict and returns a cleaned version.
    Lowercases skills and strips extra whitespace from text fields.
    """
    description_text = jd.get("description", "")
    title = jd.get("title", "")

    # Combine title + description so the embedding captures both
    full_text = f"{title}. {description_text}".strip()
    full_text = re.sub(r"\s+", " ", full_text)

    # Normalise required skills to lowercase for consistent matching
    raw_skills = jd.get("required_skills", [])
    skills = [s.strip().lower() for s in raw_skills if s.strip()]

    min_exp = jd.get("min_experience_years", 0)
    try:
        min_exp = float(min_exp)
    except (TypeError, ValueError):
        min_exp = 0.0

    return {
        "job_id":                jd.get("job_id", "JD_UNKNOWN"),
        "title":                 title,
        "full_text":             full_text,
        "required_skills":       skills,
        "min_experience_years":  min_exp,
    }


def parse_candidate(candidate: dict) -> dict:
    """
    Takes a raw candidate dict and returns a cleaned version.
    Handles missing fields gracefully so the scorer never crashes.
    """
    # Build a single text blob from name + summary for embedding
    name    = candidate.get("name", "")
    summary = candidate.get("summary", "")
    full_text = f"{name}. {summary}".strip()
    full_text = re.sub(r"\s+", " ", full_text)

    # Normalise skills
    raw_skills = candidate.get("skills", [])
    skills = [s.strip().lower() for s in raw_skills if s.strip()]

    # Experience years — default 0 if missing or unparseable
    try:
        experience_years = float(candidate.get("experience_years", 0) or 0)
    except (TypeError, ValueError):
        experience_years = 0.0

    # Days since last active — default 365 (treat as inactive) if missing
    try:
        last_active = float(candidate.get("last_active_days_ago", 365) or 365)
    except (TypeError, ValueError):
        last_active = 365.0

    # Education level — simple text field, lowercase for consistency
    education = str(candidate.get("education", "")).strip().lower()

    return {
        "candidate_id":        candidate.get("candidate_id", "C_UNKNOWN"),
        "name":                name,
        "full_text":           full_text,
        "skills":              skills,
        "experience_years":    experience_years,
        "last_active_days_ago": last_active,
        "education":           education,
    }


def parse_dataset(data: dict) -> tuple[dict, list[dict]]:
    """
    Parses a full dataset dict (with 'job_description' and 'candidates' keys)
    and returns a (parsed_jd, list_of_parsed_candidates) tuple.
    """
    raw_jd         = data.get("job_description", {})
    raw_candidates = data.get("candidates", [])

    parsed_jd   = parse_job_description(raw_jd)
    parsed_cands = [parse_candidate(c) for c in raw_candidates]

    return parsed_jd, parsed_cands
