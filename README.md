# LinkedIn Post Performance Prototype

Small Python prototype that scores a LinkedIn post and profiles the visible audience against a climate-tech ideal customer profile (ICP).

## Contents
- `data/post_klarna.json` – hand-captured post copy, engagement metrics, and sample audience details.
- `analysis/klarna_post_analysis.py` – feature extraction, performance scoring, and audience relevance heuristics.
- `outputs/` – generated CSV and JSON summaries after running the script.

## Quick Start
1. Ensure Python 3.9+ is available.
2. (Optional) create and activate a virtual environment.
3. Run the analysis:
   ```bash
   python analysis/klarna_post_analysis.py
   ```
4. Review results in:
   - `outputs/post_features.csv`
   - `outputs/audience_relevance.csv`
   - `outputs/post_summary.json`

## Notes
- Sentiment and audience relevance rely on lightweight keyword heuristics—perfect for prototyping, easy to swap with richer models later.
- Replace `data/post_klarna.json` with new post snapshots to analyze additional content.

