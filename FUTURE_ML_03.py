# =========================================
# 1️⃣ Import Libraries
# =========================================
import pandas as pd
import re
import nltk
import matplotlib.pyplot as plt
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

nltk.download('stopwords')

# =========================================
# 2️⃣ Load Dataset
# =========================================
df = pd.read_csv("resumes.csv")

# =========================================
# 3️⃣ Combine Important Resume Columns
# =========================================
important_columns = [
    'career_objective',
    'skills',
    'major_field_of_studies',
    'professional_company_names',
    'responsibilities',
    '﻿job_position_name'
]

df[important_columns] = df[important_columns].fillna("")
df['resume_text'] = df[important_columns].astype(str).agg(" ".join, axis=1)

# =========================================
# 4️⃣ Text Cleaning
# =========================================
stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^\w\s]', ' ', text)
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return " ".join(words)

df['clean_resume'] = df['resume_text'].apply(clean_text)

# =========================================
# 5️⃣ Define Job Description
# =========================================
job_description = """
Looking for Data Analyst with skills in python, sql,
data analysis, reporting, statistics,
machine learning, and business intelligence.
"""

clean_job_description = clean_text(job_description)

# =========================================
# 6️⃣ TF-IDF Vectorization
# =========================================
vectorizer = TfidfVectorizer(
    max_features=8000,
    ngram_range=(1,2),
    stop_words='english'
)

resume_vectors = vectorizer.fit_transform(df['clean_resume'])
job_vector = vectorizer.transform([clean_job_description])

similarity_scores = cosine_similarity(job_vector, resume_vectors)
df['similarity_score'] = similarity_scores.flatten()

# =========================================
# 7️⃣ Ranking
# =========================================
df_ranked = df.sort_values(by='similarity_score', ascending=False)
df_ranked = df_ranked.reset_index(drop=True)
df_ranked['Rank'] = df_ranked.index + 1

# =========================================
# 8️⃣ Convert to Fit Percentage
# =========================================
max_score = df_ranked['similarity_score'].max()

if max_score == 0:
    df_ranked['fit_percentage'] = 0
else:
    df_ranked['fit_percentage'] = (
        df_ranked['similarity_score'] / max_score
    ) * 100

df_ranked['fit_percentage'] = df_ranked['fit_percentage'].round(2)

# =========================================
# 9️⃣ Select Top 10
# =========================================
top10 = df_ranked.head(10)

# =========================================
# 🔟 Print Ranking in Terminal
# =========================================
print("\n===== TOP 10 CANDIDATES =====\n")

for _, row in top10.iterrows():
    print(f"Rank {int(row['Rank'])}  |  Fit Score: {row['fit_percentage']}%")

# =========================================
# 1️⃣1️⃣ Visualization – Top 10
# =========================================
plt.figure(figsize=(10,5))

colors = []
for rank in top10['Rank']:
    if rank == 1:
        colors.append('#2ecc71')   # Green (Best)
    elif rank <= 3:
        colors.append('#3498db')   # Blue (Top 3)
    else:
        colors.append('#bdc3c7')   # Gray (Others)

plt.bar(top10['Rank'], top10['fit_percentage'], color=colors)

plt.xlabel("Candidate Rank")
plt.ylabel("Fit Percentage (%)")
plt.title("Top 10 Candidates – Resume Fit Scores")
plt.ylim(0, 100)
plt.grid(axis='y', linestyle='--', alpha=0.3)

plt.tight_layout()
plt.show()

# =========================================
# 1️⃣2️⃣ Export CSV
# =========================================
top10.to_csv("top10_ranked_candidates.csv", index=False)
print("\nTop 10 candidates exported to 'top10_ranked_candidates.csv'")