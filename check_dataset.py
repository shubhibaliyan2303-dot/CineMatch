import pandas as pd

movies = pd.read_csv(
    "movies_metadata.csv",
    low_memory=False
)

print("Total movies:", len(movies))

print("\nMovies by language:")
print(movies["original_language"].value_counts().head(20))

languages = {
    "en": "English",
    "hi": "Hindi",
    "ta": "Tamil",
    "te": "Telugu",
    "ml": "Malayalam",
    "kn": "Kannada",
    "ko": "Korean",
    "ja": "Japanese"
}

print("\nLanguage-wise movie count:")

for code, name in languages.items():
    count = (movies["original_language"] == code).sum()
    print(f"{name}: {count}")