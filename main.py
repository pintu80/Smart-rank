"""
main.py
-------
Entry point for SmartRank AI.

Run this to rank candidates against a job description:
    python main.py

Output files will be saved to the outputs/ folder.

Team Aaravian | INDIA RUNS Hackathon 2026
"""

import json
import os
import pandas as pd
from src.parsers.parser import parse_dataset
from src.scoring.scorer import rank_candidates


def main():
    # ── 1. Load dataset ───────────────────────────────────────────────────────
    data_path = "data/sample_data.json"
    print(f"\nLoading dataset from: {data_path}")

    with open(data_path, "r") as f:
        data = json.load(f)

    # ── 2. Parse ──────────────────────────────────────────────────────────────
    print("Parsing job description and candidate profiles ...")
    jd, candidates = parse_dataset(data)

    print(f"  Job: {jd['title']} (ID: {jd['job_id']})")
    print(f"  Candidates: {len(candidates)}")

    # ── 3. Rank ───────────────────────────────────────────────────────────────
    print("\nRanking candidates ...")
    ranked = rank_candidates(jd, candidates)

    # ── 4. Save JSON output ───────────────────────────────────────────────────
    os.makedirs("outputs", exist_ok=True)

    output = {
        "job_id":            jd["job_id"],
        "job_title":         jd["title"],
        "total_candidates":  len(ranked),
        "ranked_candidates": ranked,
    }

    json_path = "outputs/ranked_candidates.json"
    with open(json_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nJSON output saved to: {json_path}")

    # ── 5. Save XLSX output ───────────────────────────────────────────────────
    df = pd.DataFrame(ranked)

    # Rename columns to be human-readable in Excel
    df = df.rename(columns={
        "rank":              "Rank",
        "candidate_id":      "Candidate ID",
        "name":              "Name",
        "composite_score":   "Composite Score",
        "semantic_score":    "Semantic Score",
        "skill_match_score": "Skill Match Score",
        "experience_score":  "Experience Score",
        "behavioural_score": "Behavioural Score",
        "education_score":   "Education Score",
        "explanation":       "Explanation",
    })

    xlsx_path = "outputs/ranked_candidates.xlsx"
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Ranked Candidates")

        # Auto-fit column widths
        worksheet = writer.sheets["Ranked Candidates"]
        for col in worksheet.columns:
            max_len = max(len(str(cell.value or "")) for cell in col)
            col_letter = col[0].column_letter
            worksheet.column_dimensions[col_letter].width = min(max_len + 4, 60)

    print(f"XLSX output saved to:  {xlsx_path}")

    # ── 6. Print top 5 to terminal ────────────────────────────────────────────
    print("\n── Top 5 Candidates ─────────────────────────────────────────────")
    for r in ranked[:5]:
        print(f"  #{r['rank']}  {r['name']:<20}  Score: {r['composite_score']:.4f}")
        print(f"       {r['explanation']}")
        print()

    print("Done. Check the outputs/ folder for full results.")


if __name__ == "__main__":
    main()
