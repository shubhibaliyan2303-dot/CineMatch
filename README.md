🎬 CineMatch

One movie. Endless discoveries.

CineMatch is a multilingual content-based movie recommendation system that helps users discover similar movies based on their interests.

Motivation

My interest in this project began when I learned that my brother had worked on a movie recommendation system during his engineering studies. Being interested in both movies and artificial intelligence, I wanted to explore how recommendation systems actually work.

Features

- Dataset containing over 45,000 movie entries before preprocessing.
- Multilingual movie recommendations.
- Language preference filtering.
- Optimized movie search.
- Movie posters using the TMDB API.
- Cosine similarity scores.
- Interactive Streamlit interface.
- Caching and API error handling.

Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- TMDB API

How It Works

1. Load, merge and clean movie datasets.
2. Extract genres, keywords, overview, cast and director.
3. Combine these features into textual tags.
4. Convert tags into numerical vectors using CountVectorizer.
5. Calculate cosine similarity for the selected movie.
6. Apply the preferred language filter.
7. Recommend up to five similar movies.

Challenges and Improvements

- Expanded the original dataset to include more international and Indian movies.
- Reduced memory consumption by calculating similarity only for the selected movie.
- Improved movie selection speed using search-based filtering.
- Implemented API retries and placeholders for unavailable posters.
- Used caching to reduce repeated computations.

Dataset

The Movies Dataset from Kaggle:

https://www.kaggle.com/datasets/rounakbanik/the-movies-dataset

Required files:

- movies_metadata.csv
- credits.csv
- keywords.csv

Installation

Install the required libraries:

"pip install -r requirements.txt"

Download the required dataset files and place them in the project directory.

Create a ".streamlit/secrets.toml" file containing your own TMDB API key:

"TMDB_API_KEY = "YOUR_API_KEY""

Run the application:

"python -m streamlit run recommender.py"

Limitations

- The dataset mainly contains movies released up to 2017.
- Regional Indian movies have limited representation.
- Recommendations are based on content rather than individual viewing history.
- Poster availability depends on internet connectivity and the TMDB API.

Future Scope

- Integration of newer movie datasets.
- Improved regional movie coverage.
- Personalized recommendations.
- Semantic similarity using text embeddings.

Acknowledgements

The Movies Dataset, Kaggle, TMDB and the open-source Python community.

This product uses the TMDB API but is not endorsed or certified by TMDB.

Developer

Shubhi Baliyan

B.Tech — Computer Science and Engineering (Artificial Intelligence and Machine Learning)
## Screenshots

![App Screenshot 1](screenshots/Screenshot%202026-12-08%20005815.png)
![App Screenshot 2](screenshots/Screenshot%202026-12-08%20010108.png)
![App Screenshot 3](screenshots/Screenshot%202026-12-08%20010609.png)
