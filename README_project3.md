# Project 3 — AI Recommendation Logic 🎯
**DecodeLabs Industrial Training Kit | Batch 2026**

## Goal
Build a Tech Stack Recommender using Content-Based Filtering (TF-IDF + Cosine Similarity) that maps user skills to the most relevant job roles.

## How to Run
> No dependencies required — pure Python standard library.

```bash
python recommender.py
```

## Pipeline (4-Step)
```
Step 1 — Ingestion  → User inputs 3+ skills (minimum for data density)
Step 2 — Scoring    → TF-IDF vectors + Cosine Similarity vs 20 job roles
Step 3 — Sorting    → Descending by similarity score
Step 4 — Filtering  → Top-3 results (prevents choice overload)
```

## Key Concepts
| Concept | Why It Matters |
|---|---|
| Content-Based Filtering | No user history needed — avoids Cold Start problem |
| TF-IDF Weighting | Rare skills (e.g. `PyTorch`) score higher than generic ones (e.g. `Python`) |
| Cosine Similarity | Magnitude-invariant — measures skill orientation, not vector size |
| Shared Vocabulary | Item and user features must map to the exact same vocab space |

## Dataset
`raw_skills.csv` — 20 job roles, 10 skills each, 105 unique skills in vocabulary.

## Example
```
Your skills: Python, TensorFlow, Machine_Learning, SQL

🥇 Data Scientist        [████████████░░░░░░░░░░░░░░░░░░] 40.9% match
🥈 NLP Engineer          [█████████░░░░░░░░░░░░░░░░░░░░░] 32.0% match
🥉 Computer Vision Eng.  [███░░░░░░░░░░░░░░░░░░░░░░░░░░░] 12.1% match
```

## File Structure
```
project3/
├── recommender.py   ← main script
└── raw_skills.csv   ← dataset (must be in same folder)
```
