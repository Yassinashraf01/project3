"""
Project 3: AI Recommendation Logic — Tech Stack Recommender
DecodeLabs Industrial Training Kit - Batch 2026

Pipeline (4-Step):
  1. Ingestion  → Accept 3+ user skills
  2. Scoring    → TF-IDF + Cosine Similarity vs every job role
  3. Sorting    → Descending by similarity score
  4. Filtering  → Return Top-3 (prevent choice overload)

Approach: Content-Based Filtering
  - No historical user data needed (avoids Cold Start problem)
  - New items are immediately recommendable from their metadata
  - TF-IDF rewards specific/rare skills, penalizes generic ones
  - Cosine Similarity is magnitude-invariant (measures orientation, not size)
"""

import csv
import math
import os


# ══════════════════════════════════════════════════════════════════════════════
#  DATASET LOADER
# ══════════════════════════════════════════════════════════════════════════════

def load_dataset(filepath: str) -> dict:
    """
    Load raw_skills.csv → { "Data Scientist": ["Python", "SQL", ...], ... }
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Dataset not found: {filepath}\n"
            "Make sure raw_skills.csv is in the same folder as recommender.py"
        )

    dataset = {}
    with open(filepath, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            role   = row["job_role"].strip()
            skills = [s.strip() for s in row["skills"].split() if s.strip()]
            if role and skills:
                dataset[role] = skills

    print(f"✅ Loaded {len(dataset)} job roles from '{os.path.basename(filepath)}'\n")
    return dataset


# ══════════════════════════════════════════════════════════════════════════════
#  TF-IDF VECTORIZER  (manual implementation — no sklearn)
# ══════════════════════════════════════════════════════════════════════════════

class TFIDFVectorizer:
    """
    Manual TF-IDF to demonstrate the math:

    TF(t, d)  = count(t in d) / total_terms(d)
    IDF(t)    = log( N / df(t) )
    TF-IDF    = TF × IDF

    The log in IDF dampens the penalty logarithmically so values stay comparable.
    Unique, descriptive skills get high weight; generic skills get low weight.

    CRITICAL: Item features and user features must share the EXACT same vocabulary.
    Naming mismatches (e.g. 'Web_Design' vs 'Frontend_Development') break the math.
    """

    def __init__(self):
        self.vocabulary: list  = []
        self.idf: dict         = {}
        self.N: int            = 0

    def fit(self, documents: list) -> None:
        """Build shared vocabulary and compute IDF scores from item corpus."""
        self.N = len(documents)

        # Shared vocabulary
        vocab_set = set()
        for doc in documents:
            vocab_set.update(t.lower() for t in doc)
        self.vocabulary = sorted(vocab_set)

        # Document frequency per term
        df = {t: 0 for t in self.vocabulary}
        for doc in documents:
            seen = {t.lower() for t in doc}
            for t in seen:
                if t in df:
                    df[t] += 1

        # IDF = log(N / df)
        self.idf = {
            t: math.log(self.N / (df[t] if df[t] > 0 else 1))
            for t in self.vocabulary
        }

    def transform(self, document: list) -> list:
        """Vectorize a document into a TF-IDF weighted dense vector."""
        terms = [t.lower() for t in document]
        total = len(terms) or 1

        tf = {}
        for t in terms:
            tf[t] = tf.get(t, 0) + 1 / total

        return [tf.get(t, 0.0) * self.idf.get(t, 0.0) for t in self.vocabulary]

    def fit_transform(self, documents: list) -> list:
        self.fit(documents)
        return [self.transform(doc) for doc in documents]


# ══════════════════════════════════════════════════════════════════════════════
#  COSINE SIMILARITY
# ══════════════════════════════════════════════════════════════════════════════

def cosine_similarity(a: list, b: list) -> float:
    """
    cos(θ) = (A · B) / (‖A‖ × ‖B‖)

    1.0 → perfectly aligned  |  0.0 → no overlap  |  -1.0 → opposite
    TF-IDF is non-negative so our range is [0, 1] — intuitive percentage match.
    Magnitude-invariant: a long job description won't outrank a concise one
    if they share the same skill orientation.
    """
    dot   = sum(x * y for x, y in zip(a, b))
    mag_a = math.sqrt(sum(x ** 2 for x in a))
    mag_b = math.sqrt(sum(y ** 2 for y in b))
    denom = mag_a * mag_b
    return dot / denom if denom else 0.0


# ══════════════════════════════════════════════════════════════════════════════
#  4-STEP RANKING PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

def recommend(user_skills: list, dataset: dict, vectorizer, item_vectors: list, top_n=3) -> list:
    """
    Step 1 — Ingestion : vectorize user profile (min 3 inputs for data density)
    Step 2 — Scoring   : cosine similarity vs every job role vector
    Step 3 — Sorting   : descending by score
    Step 4 — Filtering : Top-N list (prevents choice overload)
    """
    roles = list(dataset.keys())
    user_vec = vectorizer.transform(user_skills)

    # Cold-Start guard
    if all(v == 0.0 for v in user_vec):
        return []

    scored = [
        (role, round(cosine_similarity(user_vec, item_vectors[i]), 4))
        for i, role in enumerate(roles)
    ]

    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:top_n]


# ══════════════════════════════════════════════════════════════════════════════
#  DISPLAY
# ══════════════════════════════════════════════════════════════════════════════

def print_results(results: list, user_skills: list) -> None:
    print("\n" + "=" * 55)
    print("  🎯 TOP JOB ROLE RECOMMENDATIONS")
    print("=" * 55)
    print(f"  Skills: {', '.join(user_skills)}")
    print("-" * 55)

    if not results:
        print("  ⚠️  No matches found. Check your skill spelling.")
        print("  Tip: Use underscores for multi-word skills, e.g. Machine_Learning\n")
        return

    medals = ["🥇", "🥈", "🥉"]
    for i, (role, score) in enumerate(results):
        bar = "█" * int(score * 30) + "░" * (30 - int(score * 30))
        print(f"  {medals[i] if i < 3 else f'#{i+1}'}  {role}")
        print(f"      [{bar}] {score * 100:.1f}% match\n")

    print("=" * 55)


# ══════════════════════════════════════════════════════════════════════════════
#  DEMO QUERIES
# ══════════════════════════════════════════════════════════════════════════════

def run_demo(dataset, vectorizer, item_vectors):
    demos = [
        ["Python", "Cloud", "Automation"],
        ["Python", "TensorFlow", "Machine_Learning", "SQL"],
        ["JavaScript", "React", "Node_JS", "HTML"],
    ]
    print("\n" + "═" * 55)
    print("  🚀 DEMO — 3 Sample Queries")
    print("═" * 55)
    for q in demos:
        print_results(recommend(q, dataset, vectorizer, item_vectors), q)


# ══════════════════════════════════════════════════════════════════════════════
#  INTERACTIVE SESSION
# ══════════════════════════════════════════════════════════════════════════════

def run_interactive(dataset, vectorizer, item_vectors):
    print("\n" + "─" * 55)
    print("  🔄 INTERACTIVE MODE  |  Type 'exit' to quit")
    print("─" * 55)

    while True:
        print("\nEnter 3+ skills (comma or space separated)")
        print("Example: Python, Machine_Learning, SQL")
        raw = input("Your skills: ").strip()

        if raw.lower() in {"exit", "quit", "bye"}:
            print("\nGoodbye! Keep building at DecodeLabs. 👋")
            break

        skills = [s.strip() for s in raw.replace(",", " ").split() if s.strip()]

        if len(skills) < 3:
            print("⚠️  Please enter at least 3 skills.")
            continue

        print_results(recommend(skills, dataset, vectorizer, item_vectors), skills)


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 55)
    print("  Project 3: AI Recommendation Logic")
    print("  Tech Stack Recommender — DecodeLabs 2026")
    print("=" * 55 + "\n")

    csv_path     = os.path.join(os.path.dirname(os.path.abspath(__file__)), "raw_skills.csv")
    dataset      = load_dataset(csv_path)

    print("⚙️  Building TF-IDF model...")
    vectorizer   = TFIDFVectorizer()
    item_vectors = vectorizer.fit_transform(list(dataset.values()))
    print(f"   Vocabulary : {len(vectorizer.vocabulary)} unique skills")
    print(f"   Corpus     : {len(item_vectors)} roles × {len(vectorizer.vocabulary)} dims\n")

    run_demo(dataset, vectorizer, item_vectors)
    run_interactive(dataset, vectorizer, item_vectors)


if __name__ == "__main__":
    main()
