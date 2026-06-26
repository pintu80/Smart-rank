# SmartRank AI — Intelligent Candidate Discovery
**Team Aaravian | INDIA RUNS × Redrob AI × Hack2Skill | Track 01 — Data & AI Challenge**

---

## What This Does

SmartRank AI ranks job candidates intelligently. Instead of matching keywords, it understands the *meaning* of a job description and finds candidates who truly fit — even if they use different words to describe the same skills.

It combines:
- **Semantic similarity** (Sentence-BERT) — understands meaning, not just words
- **Skill matching** — checks required skills against candidate profiles
- **Experience scoring** — evaluates years and domain relevance
- **Behavioural signals** — recency and activity of profiles
- **Explainability** — tells you *why* each candidate was ranked where they are

---

## Project Structure

```
smartrank/
├── src/
│   ├── parsers/
│   │   └── parser.py          # Parses job descriptions and candidate profiles
│   ├── embeddings/
│   │   └── embedder.py        # Sentence-BERT semantic embeddings
│   ├── scoring/
│   │   └── scorer.py          # Multi-signal scoring and ranking
│   └── api/
│       └── app.py             # FastAPI endpoint (optional)
├── data/
│   └── sample_data.json       # Sample dataset for testing
├── notebooks/
│   └── eda_and_ranking.ipynb  # EDA + full walkthrough notebook
├── outputs/
│   └── (ranked output files go here)
├── main.py                    # Run this to rank candidates
├── requirements.txt
└── README.md
```

---

## Setup

### 1. Clone the repo
```bash
git clone https://github.com/pintu80/smartrank.git
cd smartrank
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the ranker
```bash
python main.py
```

This will read from `data/sample_data.json` and write ranked output to `outputs/ranked_candidates.json` and `outputs/ranked_candidates.csv`.

---

## Input Format

The system expects a JSON file with a job description and a list of candidates:

```json
{
  "job_description": {
    "job_id": "JD_001",
    "title": "Machine Learning Engineer",
    "description": "We are looking for an ML engineer with Python, TensorFlow...",
    "required_skills": ["Python", "TensorFlow", "Machine Learning"],
    "min_experience_years": 2
  },
  "candidates": [
    {
      "candidate_id": "C_001",
      "name": "Candidate A",
      "summary": "Data scientist with 3 years of Python and deep learning experience.",
      "skills": ["Python", "PyTorch", "Scikit-learn"],
      "experience_years": 3,
      "last_active_days_ago": 5
    }
  ]
}
```

> **Note:** Replace `data/sample_data.json` with the actual Redrob challenge dataset.

---

## Output Format

Results are saved to `outputs/ranked_candidates.json`:

```json
{
  "job_id": "JD_001",
  "total_candidates": 50,
  "ranked_candidates": [
    {
      "rank": 1,
      "candidate_id": "C_001",
      "composite_score": 0.91,
      "semantic_score": 0.88,
      "skill_match_score": 0.92,
      "experience_score": 0.85,
      "behavioural_score": 0.95,
      "explanation": "Strong semantic fit with JD. 92% skill overlap. 3 years relevant experience. Recently active."
    }
  ]
}
```

---

## How Scoring Works

| Signal | Weight | How It's Calculated |
|--------|--------|---------------------|
| Semantic Fit | 35% | Cosine similarity between JD and profile embeddings (SBERT) |
| Skill Match | 25% | % of required skills found in candidate profile |
| Experience | 20% | Years of experience vs requirement, capped at 1.0 |
| Behavioural | 12% | Recency score — more recently active = higher score |
| Education | 8% | Degree level bonus |

---

## Tech Stack

| Component | Library |
|-----------|---------|
| Semantic Embeddings | sentence-transformers (all-MiniLM-L6-v2) |
| NLP / Parsing | spaCy |
| Data Processing | pandas, numpy |
| API (optional) | FastAPI |
| Output | JSON, CSV |

---

## Team

**Team Aaravian** — INDIA RUNS Hackathon, June 2026
