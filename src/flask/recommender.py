"""Memuat data dan model, lalu mencari rekomendasi film (tanpa kode tampilan)."""
import re
from difflib import get_close_matches
from pathlib import Path

import joblib
import pandas as pd
from scipy.sparse import hstack

# File CSV dan model dipakai bersama dengan versi Streamlit, letaknya di folder src
DATA_DIR = Path(__file__).resolve().parent.parent


def remove_year_from_title(title: str) -> str:
    return re.sub(r"\(\d{4}\)", "", str(title)).strip()


def to_norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower().strip())


def load_data_and_model():
    # 1-3. Gabungkan film dan rating, satu baris mewakili satu film
    movies = pd.read_csv(DATA_DIR / "movies.csv")
    ratings = pd.read_csv(DATA_DIR / "ratings.csv")
    rating = ratings.groupby("movieId")["rating"].agg(rating="mean", jumlah_rating="count")
    df = movies.merge(rating.reset_index(), on="movieId")

    # 4. Praproses yang sama seperti saat training (tahun hanya untuk tampilan)
    df["tahun"] = pd.to_numeric(df["title"].str.extract(r"\((\d{4})\)\s*$")[0])
    df["title"] = df["title"].apply(remove_year_from_title)
    df["genres"] = df["genres"].str.split("|")
    df["title_norm"] = df["title"].apply(to_norm)

    # 5. Muat model tanpa melatih ulang
    nn = joblib.load(DATA_DIR / "nn_model.pkl")
    tfidf_title = joblib.load(DATA_DIR / "tfidf_title.pkl")
    tfidf_genre = joblib.load(DATA_DIR / "tfidf_genre.pkl")

    # 6. Samakan urutan baris dengan urutan saat training
    titles_index = pd.read_csv(DATA_DIR / "titles_index.csv")
    urutan = titles_index.sort_values("training_index")[["training_index", "movieId"]]
    df = urutan.merge(df, on="movieId", how="inner").reset_index(drop=True)

    # 7. Susun ulang matriks fitur X = TF-IDF judul + TF-IDF genre
    X_title = tfidf_title.transform(df["title"])
    X_genre = tfidf_genre.transform(df["genres"].str.join(" "))
    X = hstack([X_title, X_genre]).tocsr()

    # 8. Sanity check: jumlah baris harus sama dengan saat model dilatih
    if X.shape[0] != nn.n_samples_fit_:
        raise ValueError(
            f"Jumlah baris X ({X.shape[0]}) berbeda dengan data training ({nn.n_samples_fit_})."
        )

    # 9. Pemetaan judul ke indeks baris (judul kembar memakai baris pertama)
    norm_to_index = {}
    for i, judul in enumerate(df["title_norm"]):
        norm_to_index.setdefault(judul, i)

    return df, X, nn, norm_to_index


def cari_judul(title, norm_to_index):
    """Mencari judul di dataset. 'The Matrix' juga dicoba sebagai 'Matrix, The'."""
    title_norm = to_norm(title)
    dibalik = re.sub(r"^(the|a|an) (.+)$", r"\2, \1", title_norm)
    for kandidat in (title_norm, dibalik):
        if kandidat in norm_to_index:
            return kandidat
    return None


def recommend_movies(title, df, X, nn, norm_to_index, top_n=5, genre=None, skor_min=0.0):
    """Mengembalikan (rekomendasi, pesan, saran).

    rekomendasi: daftar (indeks baris film, skor kemiripan)
    pesan      : None kalau berhasil
    saran      : judul yang mirip kalau film tidak ditemukan
    """
    title_norm = cari_judul(title, norm_to_index)

    # Judul tidak ketemu: beri saran judul yang mirip
    if title_norm is None:
        mirip = get_close_matches(to_norm(title), list(norm_to_index), n=5, cutoff=0.5)
        saran = [df.at[norm_to_index[m], "title"] for m in mirip]
        return [], "Film tidak ditemukan.", saran

    # Urutkan semua film dari yang terdekat, supaya filter genre tetap punya cukup kandidat
    idx = norm_to_index[title_norm]
    distances, indices = nn.kneighbors(X[idx], n_neighbors=X.shape[0])

    rekomendasi = []
    sudah_ada = {title_norm}  # melewati film itu sendiri dan judul kembar
    for distance, i in zip(distances[0], indices[0]):
        skor = min(max(1 - distance, 0.0), 1.0)  # similarity = 1 - distance
        if skor < skor_min or len(rekomendasi) == top_n:
            break
        judul_norm = df.at[i, "title_norm"]
        if judul_norm in sudah_ada or (genre and genre not in df.at[i, "genres"]):
            continue
        sudah_ada.add(judul_norm)
        rekomendasi.append((i, skor))

    if not rekomendasi:
        return [], "Tidak ada rekomendasi yang ditemukan.", []
    return rekomendasi, None, []
