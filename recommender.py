"""
Project 3: AI Recommendation Logic
DecodeLabs - Artificial Intelligence Track (Batch 2026)

Capstone: Tech Stack Recommender
    Maps a user's raw skills / career interests to the most relevant
    job roles (career paths) using Content-Based Filtering.

Architecture followed (IPO Framework from the task brief):
    INPUT   -> Ingestion: take at least 3 skills from the user.
    PROCESS -> Vector Mapping (TF-IDF) + Scoring (Cosine Similarity)
               against every job role in raw_skills.csv.
    OUTPUT  -> Sorting (descending by score) + Filtering (Top-3 list).

Key Requirements covered:
    - Take user input (skills / interests) -> minimum 3 inputs
    - Match preferences using similarity logic (TF-IDF + Cosine Similarity)
    - Display recommended items (Top 3 job roles, ranked)

Why TF-IDF + Cosine Similarity (instead of plain binary overlap)?
    - TF-IDF down-weights generic/common skills and up-weights specific,
      descriptive ones, so matches aren't dominated by common buzzwords.
    - Cosine Similarity measures the ANGLE between vectors, not their
      raw size, so it doesn't unfairly favor job roles with longer
      skill lists (avoids the Euclidean-distance magnitude problem).
"""

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


DATA_FILE = "raw_skills.csv"
MIN_SKILLS_REQUIRED = 3
TOP_N = 3


def load_dataset(path: str) -> pd.DataFrame:
    """
    STEP 1: Ingestion (item side)
    Loads job roles and their associated skills from the CSV dataset.
    """
    df = pd.read_csv(path)
    return df


def get_user_skills() -> list:
    """
    STEP 1: Ingestion (user side)
    Captures the user's state - at least 3 skills/interests are required
    to build a meaningful profile vector (avoids a weak/empty match).
    """
    print("=" * 55)
    print(" TECH STACK RECOMMENDER")
    print(" Enter at least 3 skills or interests (comma-separated)")
    print(" e.g. python, cloud, automation")
    print("=" * 55)

    while True:
        raw = input("Your skills: ")
        skills = [s.strip().lower() for s in raw.split(",") if s.strip()]

        if len(skills) >= MIN_SKILLS_REQUIRED:
            return skills

        print(f"Please enter at least {MIN_SKILLS_REQUIRED} skills. "
              f"You entered {len(skills)}. Try again.\n")


def build_similarity_scores(df: pd.DataFrame, user_skills: list):
    """
    STEP 2: Scoring (PROCESS)
    Converts job-role skill lists AND the user's profile into TF-IDF
    vectors within the SAME shared vocabulary, then calculates the
    Cosine Similarity between the user vector and every job role vector.
    """
    job_documents = df["skills"].tolist()
    user_document = " ".join(user_skills)

    # Fit TF-IDF on job roles + user profile together so they share
    # the exact same vocabulary space (required for valid similarity math)
    corpus = job_documents + [user_document]

    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(corpus)

    job_vectors = tfidf_matrix[:-1]   # all rows except the last (jobs)
    user_vector = tfidf_matrix[-1]    # last row = user profile

    scores = cosine_similarity(user_vector, job_vectors).flatten()
    return scores


def rank_and_filter(df: pd.DataFrame, scores, top_n: int = TOP_N):
    """
    STEP 3 & 4: Sorting + Filtering (OUTPUT)
    Sorts job roles by similarity score (descending) and truncates
    to the Top-N list to avoid overwhelming the user with choices.
    """
    results = df.copy()
    results["match_score"] = scores
    results = results.sort_values(by="match_score", ascending=False)

    return results.head(top_n)


def display_recommendations(top_matches: pd.DataFrame):
    print("\n" + "=" * 55)
    print(f" TOP {len(top_matches)} RECOMMENDED CAREER PATHS")
    print("=" * 55)

    # Cold start / no meaningful match fallback
    if top_matches["match_score"].max() == 0:
        print("No strong matches found for those skills yet.")
        print("Try broader or more common tech skills (e.g. python, sql).")
        return

    for rank, (_, row) in enumerate(top_matches.iterrows(), start=1):
        percentage = row["match_score"] * 100
        print(f"{rank}. {row['job_role']:<25} - Match: {percentage:.1f}%")


def main():
    df = load_dataset(DATA_FILE)
    user_skills = get_user_skills()

    scores = build_similarity_scores(df, user_skills)
    top_matches = rank_and_filter(df, scores, TOP_N)

    display_recommendations(top_matches)


if __name__ == "__main__":
    main()
