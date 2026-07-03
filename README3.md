# Project 3 – AI Recommendation Logic (Tech Stack Recommender)
**DecodeLabs | Artificial Intelligence Track | Batch 2026**

## 📌 Overview
A content-based recommendation engine that maps a user's skills / career
interests to the most relevant job roles, using **TF-IDF vectorization**
and **Cosine Similarity** (the same core technique behind engines like
Netflix and Amazon's recommendation systems).

Follows the **IPO Framework**:
- **Input** → User provides 3+ skills; job roles loaded from `raw_skills.csv`
- **Process** → TF-IDF vector mapping + Cosine Similarity scoring
- **Output** → Sorted, filtered Top-3 recommended career paths

## ✅ Features
- Takes at least 3 user skills/interests as input (validated)
- Content-based filtering — no historical user data needed (no cold-start issue for items)
- TF-IDF weighting so specific/rare skills matter more than generic ones
- Cosine Similarity for magnitude-independent matching
- Ranks and filters results to the Top 3 most relevant job roles
- Graceful fallback message if no meaningful match is found

## 🛠️ How to Run
1. Make sure Python 3 is installed.
2. Install dependencies:
   ```bash
   pip install -r requirements3.txt
   ```
3. Run the script (keep `raw_skills.csv` in the same folder):
   ```bash
   python3 recommender.py
   ```
4. When prompted, enter at least 3 comma-separated skills, e.g.:
   ```
   Your skills: python, cloud, automation
   ```

## 📊 Sample Output
```
1. Data Engineer             - Match: 42.4%
2. Cloud Architect           - Match: 33.4%
3. DevOps Engineer           - Match: 30.6%
```

## 📂 Files
- `recommender.py` – main recommendation engine
- `raw_skills.csv` – dataset of job roles and their associated skills
- `requirements3.txt` – Python dependencies
- `README3.md` – this file

## 👤 Author
Intern – DecodeLabs AI Internship, Batch 2026
