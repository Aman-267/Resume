import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA_PATH = r"C:\Users\amand\Downloads\movie reccomendation\ml-25m"

movies = pd.read_csv(f"{DATA_PATH}\\movies.csv")

movies["genres"] = movies["genres"].str.replace("|", " ", regex=False)

tfidf = TfidfVectorizer(stop_words="english")

genre_matrix = tfidf.fit_transform(movies["genres"])

movie_indices = pd.Series(
    movies.index,
    index=movies["title"]
).drop_duplicates()


def recommend(movie_title, n=10):

    matches = movies[
        movies["title"].str.contains(
            movie_title,
            case=False,
            na=False
        )
    ]

    if len(matches) == 0:
        print("Movie not found.")
        return []

    idx = matches.index[0]

    sim_scores = cosine_similarity(
        genre_matrix[idx],
        genre_matrix
    ).flatten()

    movie_scores = list(enumerate(sim_scores))

    movie_scores = sorted(
        movie_scores,
        key=lambda x: x[1],
        reverse=True
    )

    movie_scores = movie_scores[1:n+1]

    recommendations = movies.iloc[
        [i[0] for i in movie_scores]
    ]["title"]

    return recommendations.tolist()


movie_name = input("Enter movie name: ")

recommendations = recommend(movie_name)

if recommendations:
    print("\nRecommended Movies:\n")

    for movie in recommendations:
        print(movie)
