import streamlit as st
import pandas as pd
import ast
import requests
import time
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# PAGE CONFIGURATION

st.set_page_config(
    page_title="CineMatch",
    page_icon="🎬",
    layout="wide"
)


# CUSTOM WEBSITE STYLING

st.markdown("""
<style>

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1400px;
    }

    h1 {
        color: #E50914 !important;
        font-weight: 800 !important;
        letter-spacing: 3px;
    }

    div[data-testid="stMetric"] {
        background-color: #1C1C26;
        padding: 20px;
        border-radius: 12px;
        border: 1px solid #333333;
    }

    .stButton > button {
        width: 100%;
        background-color: #E50914;
        color: white;
        border: none;
        border-radius: 8px;
        padding: 12px;
        font-weight: 600;
    }

    .stButton > button:hover {
        background-color: #B20710;
        color: white;
    }

    div[data-testid="stImage"] img {
        border-radius: 10px;
        aspect-ratio: 2 / 3;
        object-fit: cover;
        transition: transform 0.2s ease;
    }

    div[data-testid="stImage"] img:hover {
        transform: scale(1.03);
    }

</style>
""", unsafe_allow_html=True)


# SUPPORTED LANGUAGES

languages = {
    "All languages": None,
    "English": "en",
    "Hindi": "hi",
    "Tamil": "ta",
    "Telugu": "te",
    "Malayalam": "ml",
    "Kannada": "kn",
    "Korean": "ko",
    "Japanese": "ja",
    "French": "fr",
    "Spanish": "es",
    "German": "de",
    "Chinese": "zh"
}


# FEATURE EXTRACTION

def convert(obj):

    try:
        return [
            i["name"].replace(" ", "")
            for i in ast.literal_eval(obj)
        ]

    except (ValueError, SyntaxError, TypeError, KeyError):
        return []


def convert_cast(obj):

    return convert(obj)[:3]


def fetch_director(obj):

    try:

        for i in ast.literal_eval(obj):

            if i["job"] == "Director":

                return [
                    i["name"].replace(" ", "")
                ]

    except (ValueError, SyntaxError, TypeError, KeyError):
        pass

    return []


# LOAD AND PREPROCESS DATASET

@st.cache_resource
def load_data():

    movies = pd.read_csv(
        "movies_metadata.zip",
        low_memory=False
    )

    credits = pd.read_csv("https://github.com/shubhibaliyan2303-dot/CineMatch/releases/download/v1.0/credits.zip")

    keywords = pd.read_csv("keywords.csv")

    movies = movies[
        [
            "id",
            "title",
            "overview",
            "genres",
            "original_language",
            "release_date"
        ]
    ].copy()

    # Clean movie IDs

    for df in [movies, credits, keywords]:

        df["id"] = pd.to_numeric(
            df["id"],
            errors="coerce"
        )

        df.dropna(
            subset=["id"],
            inplace=True
        )

        df["id"] = df["id"].astype(int)

        df.drop_duplicates(
            subset=["id"],
            inplace=True
        )

    # Merge datasets

    movies = movies.merge(
        credits,
        on="id",
        how="left"
    )

    movies = movies.merge(
        keywords,
        on="id",
        how="left"
    )

    # Handle missing values

    movies.dropna(
        subset=["title"],
        inplace=True
    )

    movies["overview"] = (
        movies["overview"].fillna("")
    )

    movies["original_language"] = (
        movies["original_language"].fillna("unknown")
    )

    # Extract important features

    movies["genres"] = (
        movies["genres"].apply(convert)
    )

    movies["keywords"] = (
        movies["keywords"].apply(convert)
    )

    movies["cast"] = (
        movies["cast"].apply(convert_cast)
    )

    movies["crew"] = (
        movies["crew"].apply(fetch_director)
    )

    movies["overview"] = (
        movies["overview"].apply(lambda x: x.split())
    )

    # Combine features into tags

    movies["tags"] = (
        movies["overview"] +
        movies["genres"] +
        movies["keywords"] +
        movies["cast"] +
        movies["crew"]
    )

    movies["tags"] = movies["tags"].apply(
        lambda x: " ".join(x).lower()
    )

    # Remove empty tags

    movies = movies[
        movies["tags"].str.strip() != ""
    ].copy()

    # Extract release year

    movies["year"] = pd.to_datetime(
        movies["release_date"],
        errors="coerce"
    ).dt.year

    # Prepare searchable movie titles

    movies["search_title"] = (
        movies["title"].str.lower()
    )

    movies.reset_index(
        drop=True,
        inplace=True
    )

    # Text vectorization

    cv = CountVectorizer(
        max_features=10000,
        stop_words="english"
    )

    vectors = cv.fit_transform(
        movies["tags"]
    )

    return movies, vectors


movies, vectors = load_data()


# MOVIE POSTER FETCHING

@st.cache_data(ttl=3600)
def fetch_poster(movie_id):

    url = (
        f"https://api.themoviedb.org/3/movie/"
        f"{int(movie_id)}"
    )

    for attempt in range(3):

        try:

            response = requests.get(
                url,
                params={
                    "api_key": st.secrets["TMDB_API_KEY"]
                },
                timeout=10
            )

            if response.status_code == 200:

                poster_path = response.json().get(
                    "poster_path"
                )

                if poster_path:

                    return (
                        "https://image.tmdb.org/t/p/w500"
                        + poster_path
                    )

                return None

            print(
                f"Movie {movie_id}: "
                f"HTTP {response.status_code}"
            )

            if response.status_code not in [
                429, 500, 502, 503, 504
            ]:

                return None

        except requests.RequestException as e:

            print(
                f"Connection error for {movie_id}: "
                f"{type(e).__name__}"
            )

        except (KeyError, ValueError):

            return None

        if attempt < 2:

            time.sleep(1)

    return None


# RECOMMENDATION ALGORITHM

def recommend(movie_index, preferred_language):

    # Calculate similarity only for selected movie

    scores = cosine_similarity(
        vectors[movie_index],
        vectors
    ).flatten()

    # Rank movies according to similarity

    ranked_indices = scores.argsort()[::-1]

    recommendations = []

    for index in ranked_indices:

        # Exclude selected movie

        if index == movie_index:

            continue

        # Exclude unrelated movies

        if scores[index] <= 0:

            break

        row = movies.iloc[index]

        # Apply language filter

        if preferred_language is not None:

            if row["original_language"] != preferred_language:

                continue

        recommendations.append(
            (
                row["title"],
                scores[index],
                row["id"],
                row["original_language"],
                row["year"]
            )
        )

        # Return top five recommendations

        if len(recommendations) == 5:

            break

    return recommendations


# MOVIE DISPLAY LABEL

def movie_label(index):

    row = movies.iloc[index]

    year = (
        int(row["year"])
        if pd.notna(row["year"])
        else "Unknown year"
    )

    return (
        f"{row['title']} ({year}) "
        f"[{row['original_language'].upper()}]"
    )


# OPTIMIZED MOVIE SEARCH

@st.cache_data(max_entries=200)
def search_movies(query):

    query = query.strip().lower()

    matching_movies = movies[
        movies["search_title"].str.contains(
            query,
            regex=False,
            na=False
        )
    ].copy()

    # Prioritize exact title matches

    matching_movies["exact_match"] = (
        matching_movies["search_title"] == query
    )

    matching_movies["starts_with"] = (
        matching_movies["search_title"].str.startswith(query)
    )

    matching_movies = matching_movies.sort_values(
        by=["exact_match", "starts_with", "title"],
        ascending=[False, False, True]
    )

    return (
        matching_movies.index.tolist()[:100],
        len(matching_movies)
    )


# WEBSITE HEADER

st.title("🎬 CINEMATCH")

st.subheader("Find your next favourite movie.")

st.caption("One movie. Endless discoveries.")

st.divider()


# DATASET STATISTICS

col1, col2 = st.columns(2)

col1.metric(
    "Movies available",
    f"{len(movies):,}"
)

col2.metric(
    "Languages available",
    movies.loc[
        movies["original_language"] != "unknown",
        "original_language"
    ].nunique()
)

st.divider()


# OPTIMIZED MOVIE AND LANGUAGE SELECTION

left, right = st.columns(2)

with left:

    search_query = st.text_input(
        "Search for a movie",
        placeholder="e.g. Interstellar, 3 Idiots, Dangal"
    )

    selected_movie = None

    if len(search_query.strip()) >= 2:

        matching_indices, total_matches = search_movies(
            search_query.strip().lower()
        )

        if matching_indices:

            selected_movie = st.selectbox(
                "Select your favourite movie",
                options=matching_indices,
                format_func=movie_label,
                index=None,
                placeholder="Choose a matching movie..."
            )

            st.caption(
                f"{total_matches} matching movies found"
            )

            if total_matches > 100:

                st.caption(
                    "Showing first 100 matches. "
                    "Refine your search for more specific results."
                )

        else:

            st.warning(
                "No matching movies found. Try another title."
            )

    else:

        st.caption(
            "Enter at least 2 characters and press Enter."
        )


with right:

    preferred_language = st.selectbox(
        "Preferred recommendation language",
        list(languages.keys())
    )


# DISCOVER BUTTON

if st.button(
    "Discover Similar Movies",
    type="primary"
):

    if selected_movie is None:

        st.warning(
            "Please search for and select a movie first."
        )

    else:

        with st.spinner(
            "Finding similar movies..."
        ):

            recommendations = recommend(
                selected_movie,
                languages[preferred_language]
            )

        st.divider()

        st.subheader("🍿 Recommended for you")

        st.caption(
            f"Based on your selection: "
            f"{movies.iloc[selected_movie]['title']}"
        )

        if not recommendations:

            st.warning(
                "No similar movies found in this language. "
                "Try another language."
            )

        else:

            columns = st.columns(5)

            for col, movie in zip(
                columns,
                recommendations
            ):

                name, score, movie_id, language, year = movie

                with col:

                    poster = fetch_poster(movie_id)

                    # Display movie poster

                    if poster:

                        st.image(
                            poster,
                            use_container_width=True
                        )

                    else:

                        st.markdown(
                            """
                            <div style="
                                aspect-ratio: 2 / 3;
                                background: #1C1C26;
                                border-radius: 10px;
                                display: flex;
                                flex-direction: column;
                                align-items: center;
                                justify-content: center;
                                text-align: center;
                                color: #AAAAAA;
                            ">
                                <span style="font-size:40px;">
                                    🎬
                                </span>
                                Poster unavailable
                            </div>
                            """,
                            unsafe_allow_html=True
                        )

                    # Movie title

                    st.markdown(f"**{name}**")

                    # Movie language

                    language_name = next(
                        (
                            key for key, value
                            in languages.items()
                            if value == language
                        ),
                        language.upper()
                    )

                    # Release year

                    release_year = (
                        int(year)
                        if pd.notna(year)
                        else "Unknown"
                    )

                    st.caption(
                        f"{language_name} | {release_year}"
                    )

                    # Similarity score

                    st.caption(
                        f"Cosine similarity: {score:.3f}"
                    )

                    st.progress(
                        max(
                            0.0,
                            min(1.0, float(score))
                        )
                    )


# ABOUT THE PROJECT

st.divider()

with st.expander("🎬 About CineMatch"):

    st.write(
        """
        CineMatch is a multilingual content-based
        movie recommendation system designed to help
        users discover movies based on their interests.

        It analyses movie genres, plot descriptions,
        keywords, cast and directors to identify
        similarities between movies.
        """
    )


with st.expander("⚙️ How does it work?"):

    st.markdown(
        """
        1. Movie data is collected and preprocessed.

        2. Important movie features are extracted.

        3. Features are combined into textual tags.

        4. CountVectorizer converts tags into
           numerical vectors.

        5. Cosine similarity measures the similarity
           between movies.

        6. Language filtering is applied according
           to the user's preference.

        7. Up to five similar movies are recommended.
        """
    )


with st.expander("💻 Technologies used"):

    st.markdown(
        """
        - Python
        - Pandas
        - Scikit-learn
        - CountVectorizer
        - Cosine Similarity
        - Streamlit
        - TMDB API
        """
    )


with st.expander("🚀 Performance optimization"):

    st.markdown(
        """
        - Dataset preprocessing is cached.

        - Cosine similarity is calculated only
          for the selected movie.

        - Movie search results are cached.

        - A maximum of 100 matching movies are
          displayed in the selection dropdown.

        - Exact movie title matches are prioritized.

        - Movie posters are cached to reduce
          repeated API requests.
        """
    )


with st.expander("📊 Dataset and limitations"):

    st.write(
        """
        CineMatch uses The Movies Dataset from Kaggle.

        The dataset contains movie metadata collected
        up to 2017.

        English movies are more heavily represented
        than regional Indian movies.

        Recommendations are based on movie content,
        not individual viewing history.

        Poster availability depends on the TMDB API
        and internet connectivity.
        """
    )


# FOOTER

st.divider()

st.caption(
    "CineMatch | Content-based Movie Recommendation System"
)

st.caption(
    "Powered by Python, Machine Learning and Streamlit."
)

st.caption(
    "This product uses the TMDB API but is not endorsed or certified by TMDB."
)
