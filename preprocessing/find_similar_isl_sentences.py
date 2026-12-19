
from pathlib import Path
import pandas as pd
from difflib import SequenceMatcher

PROJECT_ROOT = Path(__file__).resolve().parent.parent

GLOSS_FILE = (
    PROJECT_ROOT / "datasets" / "raw"
    / "ISL_CSLRT_Corpus" / "corpus_csv_files"
    / "ISL Corpus sign glosses.csv"
)

TARGET = "which collegeschool are you from"

print("\nSIMILAR SENTENCE INVESTIGATION")
print("=" * 65)

df = pd.read_csv(GLOSS_FILE)

def similarity(a, b):
    return SequenceMatcher(
        None,
        str(a).lower(),
        str(b).lower()
    ).ratio()

results = []

for _, row in df.iterrows():
    sentence = str(row["Sentence"])
    score = similarity(TARGET, sentence)

    results.append({
        "Sentence": sentence,
        "Sign_Gloss": row["SIGN GLOSSES"],
        "Similarity": round(score * 100, 2)
    })

results_df = pd.DataFrame(results)

# Show sentences containing relevant words
keyword_matches = results_df[
    results_df["Sentence"].str.contains(
        r"college|school|which",
        case=False,
        na=False
    )
]

print("\nSENTENCES CONTAINING COLLEGE, SCHOOL OR WHICH")
print("-" * 65)

if keyword_matches.empty:
    print("No matching sentences found.")
else:
    print(keyword_matches.to_string(index=False))

print("\nTOP 15 MOST SIMILAR SENTENCES")
print("-" * 65)

top_matches = results_df.sort_values(
    "Similarity",
    ascending=False
).head(15)

print(top_matches.to_string(index=False))

# Save investigation results
output_file = (
    PROJECT_ROOT / "results" / "dataset_audit"
    / "isl_similar_sentence_matches.csv"
)

output_file.parent.mkdir(parents=True, exist_ok=True)
results_df.sort_values(
    "Similarity",
    ascending=False
).to_csv(output_file, index=False)

print("\nFull results saved to:")
print(output_file)

print("\nNo original annotations were modified.")
