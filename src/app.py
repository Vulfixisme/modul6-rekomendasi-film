import streamlit as st
import altair as alt
import pandas as pd
import joblib
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
from scipy.sparse import hstack
from difflib import get_close_matches
from pathlib import Path

from poster import CSS, poster_html, skor_html

st.set_page_config(page_title="Content-Based Movie Recommendation", layout="wide")

def remove_year_from_title(title: str) -> str:
    return re.sub(r"\(\d{4}\)", "", str(title)).strip()

def to_norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower().strip())


# Langkah 3: memuat data dan model
BASE_DIR = Path(__file__).parent  # folder src, tempat file CSV dan model berada


@st.cache_resource  # cukup dimuat sekali, tidak diulang setiap ada input baru
def load_data_and_model():
    # 1. Baca data lalu gabungkan berdasarkan movieId
    movies = pd.read_csv(BASE_DIR / "movies.csv")
    ratings = pd.read_csv(BASE_DIR / "ratings.csv")
    df = pd.merge(movies, ratings, on="movieId")

    # 2. Buang kolom yang tidak dipakai, movieId tetap dipertahankan
    df = df.drop(columns=["timestamp", "userId", "rating"])

    # 3. Satu baris mewakili satu film
    df = df.drop_duplicates(subset="movieId")

    # 4. Praproses yang sama seperti saat training
    df["title"] = df["title"].apply(remove_year_from_title)
    df["genres"] = df["genres"].str.split("|")
    df["title_norm"] = df["title"].apply(to_norm)

    # 5. Muat model tanpa melatih ulang
    nn = joblib.load(BASE_DIR / "nn_model.pkl")
    tfidf_title = joblib.load(BASE_DIR / "tfidf_title.pkl")
    tfidf_genre = joblib.load(BASE_DIR / "tfidf_genre.pkl")

    # 6. Samakan urutan baris dengan urutan saat training
    titles_index = pd.read_csv(BASE_DIR / "titles_index.csv")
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


# Data tambahan untuk tampilan: tahun rilis dan rating (tidak dipakai oleh model)
@st.cache_data
def load_info_film():
    movies = pd.read_csv(BASE_DIR / "movies.csv")
    ratings = pd.read_csv(BASE_DIR / "ratings.csv")
    movies["tahun"] = pd.to_numeric(movies["title"].str.extract(r"\((\d{4})\)\s*$")[0])
    rating = ratings.groupby("movieId")["rating"].agg(rating="mean", jumlah_rating="count")
    return movies[["movieId", "tahun"]].merge(rating.reset_index(), on="movieId")


# Langkah 4: fungsi rekomendasi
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
        saran = [df.loc[norm_to_index[m], "title"] for m in mirip]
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
        if judul_norm in sudah_ada:
            continue
        if genre and not set(genre) & set(df.at[i, "genres"]):
            continue
        sudah_ada.add(judul_norm)
        rekomendasi.append((i, skor))

    if not rekomendasi:
        return [], "Tidak ada rekomendasi yang ditemukan.", []
    return rekomendasi, None, []


# Langkah 5: tampilan (UI)
WARNA = "#cf8f24"
WARNA_LABEL = "#f6ece0"
PER_BARIS = 5  # jumlah poster dalam satu baris


def pilih_film(judul):
    """Dipanggil saat tombol diklik: mengisi kotak pencarian dengan judul film."""
    st.session_state["judul"] = judul


def pilih_acak():
    pilih_film(df["title"].sample(1).iloc[0])


def aman(teks):
    """Supaya simbol seperti * dan $ di judul film tidak dibaca sebagai format teks."""
    return re.sub(r"([\\`*_\[\]$~:#<>|])", r"\\\1", teks)


def keterangan(film):
    bagian = [", ".join(film["genres"])]
    if pd.notna(film["tahun"]):
        bagian.insert(0, str(int(film["tahun"])))
    bagian.append(f"rating {film['rating']:.1f}/5 dari {film['jumlah_rating']} penilai")
    return aman(" · ".join(bagian))


def saring(data, genre, tahun, batas_tahun):
    """Menyaring film berdasarkan genre dan rentang tahun."""
    if genre:
        data = data[data["genres"].apply(lambda g: bool(set(genre) & set(g)))]
    if tahun != batas_tahun:  # film tanpa tahun hanya ikut kalau rentangnya penuh
        data = data[data["tahun"].between(*tahun)]
    return data


def grafik_batang(data, kategori, judul_kategori, mendatar):
    """Grafik batang jumlah film, dengan angka di ujung batang dan tooltip."""
    sumbu_kategori = dict(title=None, axis=alt.Axis(labelAngle=0, ticks=False))
    sumbu_nilai = dict(title=None, axis=None)
    tooltip = [alt.Tooltip(kategori, title=judul_kategori), alt.Tooltip("film", title="Jumlah film")]
    if mendatar:
        dasar = alt.Chart(data).encode(
            y=alt.Y(kategori, type="nominal", sort="-x", **sumbu_kategori),
            x=alt.X("film", type="quantitative", **sumbu_nilai),
            tooltip=tooltip,
        )
        label = dasar.mark_text(align="left", dx=4, color=WARNA_LABEL, fontSize=12)
    else:
        dasar = alt.Chart(data).encode(
            x=alt.X(kategori, type="ordinal", **sumbu_kategori),
            y=alt.Y("film", type="quantitative", **sumbu_nilai),
            tooltip=tooltip,
        )
        label = dasar.mark_text(dy=-8, color=WARNA_LABEL, fontSize=12)
    batang = dasar.mark_bar(color=WARNA, size=16 if mendatar else 24, cornerRadiusEnd=4)
    return (batang + label.encode(text="film:Q")).properties(height=480)


def rak_film(daftar, awalan, dicari=None):
    """Menampilkan poster berjajar. daftar berisi (indeks baris film, skor atau None)."""
    for awal in range(0, len(daftar), PER_BARIS):
        for kolom, (i, skor) in zip(st.columns(PER_BARIS), daftar[awal : awal + PER_BARIS]):
            film = film_df.iloc[i]
            with kolom:
                st.html(poster_html(film))
                if skor is not None:
                    genre_sama = [g for g in film["genres"] if g in dicari["genres"]]
                    st.html(skor_html(skor, genre_sama))
                st.button(
                    "Cari yang mirip",
                    key=f"{awalan}_{film['movieId']}",
                    on_click=pilih_film,
                    args=(film["title"],),
                    width="stretch",
                )


df, X, nn, norm_to_index = load_data_and_model()
film_df = df.merge(load_info_film(), on="movieId", how="left")  # urutan baris sama dengan df
daftar_genre = sorted(set(film_df["genres"].explode()) - {"(no genres listed)"})
batas_tahun = (int(film_df["tahun"].min()), int(film_df["tahun"].max()))

st.html(CSS)
st.html('<div class="lampu"></div>')
st.title("Content-Based Movie Recommendation")
jumlah_penilaian = f"{film_df['jumlah_rating'].sum():,}".replace(",", ".")
jumlah_film = f"{len(df):,}".replace(",", ".")
st.write(
    f"Pilih satu film, lalu temukan yang mirip dari **{jumlah_film} film** yang tersedia, "
    f"dalam {len(daftar_genre)} genre dan {jumlah_penilaian} penilaian penonton."
)

tab_rekomendasi, tab_statistik = st.tabs(["Rekomendasi", "Statistik film"])

with tab_rekomendasi:
    k1, k2, k3 = st.columns([5, 2, 2], vertical_alignment="bottom")
    judul_input = k1.text_input("Masukkan judul film", placeholder="Contoh: Toy Story", key="judul")
    jumlah = k2.number_input("Jumlah rekomendasi", min_value=1, max_value=20, value=5, step=1)
    k3.button("Film acak", icon=":material/shuffle:", on_click=pilih_acak, width="stretch")

    k1, k2 = st.columns(2)
    genre_hasil = k1.multiselect("Hanya genre", daftar_genre, placeholder="Semua genre", key="genre_hasil")
    skor_min = k2.slider("Skor kemiripan minimal", 0.0, 1.0, 0.0, 0.05)

    if not judul_input.strip():
        st.subheader("Paling banyak dinilai penonton")
        populer = film_df.nlargest(PER_BARIS, "jumlah_rating").index
        rak_film([(i, None) for i in populer], "populer")
    else:
        hasil, pesan, saran = recommend_movies(
            judul_input, df, X, nn, norm_to_index, int(jumlah), genre_hasil, skor_min
        )

        # Film yang dicari
        judul_ketemu = cari_judul(judul_input, norm_to_index)
        dicari = None
        if judul_ketemu is not None:
            dicari = film_df.iloc[norm_to_index[judul_ketemu]]
            with st.container(border=True):
                k1, k2 = st.columns([1, 5], vertical_alignment="center", gap="medium")
                k1.html(poster_html(dicari))
                k2.caption("Film yang dicari")
                k2.header(aman(dicari["title"]), anchor=False)
                k2.write(keterangan(dicari))

        if pesan:
            st.warning(pesan)
            if saran:
                st.write("Mungkin maksud Anda:")
                with st.container(horizontal=True):
                    for s in saran:
                        st.button(aman(s), key=f"saran_{s}", on_click=pilih_film, args=(s,))
            elif dicari is not None:
                st.caption("Coba kurangi filter genre atau turunkan skor minimal.")
        else:
            st.subheader(f"{len(hasil)} film yang paling mirip")
            rak_film(hasil, "mirip", dicari)

    with st.expander("Lihat semua judul film"):
        k1, k2 = st.columns(2)
        genre_daftar = k1.multiselect("Genre", daftar_genre, placeholder="Semua genre", key="genre_daftar")
        tahun_daftar = k2.slider("Tahun rilis", *batas_tahun, batas_tahun, key="tahun_daftar")
        daftar = saring(film_df, genre_daftar, tahun_daftar, batas_tahun)
        st.caption(f"{len(daftar)} film. Centang satu baris untuk memilih film.")
        tabel = st.dataframe(
            daftar[["title", "tahun", "genres", "rating", "jumlah_rating"]],
            hide_index=True,
            on_select="rerun",
            selection_mode="single-row",
            key="tabel_film",
            column_config={
                "title": "Judul",
                "tahun": st.column_config.NumberColumn("Tahun", format="%d"),
                "genres": st.column_config.ListColumn("Genre"),
                "rating": st.column_config.NumberColumn("Rating", format="%.1f"),
                "jumlah_rating": "Jumlah penilai",
            },
        )
        baris = tabel.selection.rows
        if baris and baris[0] < len(daftar):
            terpilih = daftar.iloc[baris[0]]["title"]
            st.button(
                f"Cari film yang mirip dengan {aman(terpilih)}",
                type="primary",
                on_click=pilih_film,
                args=(terpilih,),
            )

with tab_statistik:
    k1, k2 = st.columns(2)
    genre_stat = k1.multiselect("Genre", daftar_genre, placeholder="Semua genre", key="genre_stat")
    tahun_stat = k2.slider("Tahun rilis", *batas_tahun, batas_tahun, key="tahun_stat")
    data_stat = saring(film_df, genre_stat, tahun_stat, batas_tahun)

    if data_stat.empty:
        st.info("Tidak ada film yang cocok dengan filter ini.")
    else:
        st.caption(f"{len(data_stat)} film cocok dengan filter.")
        k1, k2 = st.columns(2, gap="large")

        per_genre = data_stat["genres"].explode().value_counts()
        per_genre = per_genre.drop("(no genres listed)", errors="ignore")
        per_genre = per_genre.rename_axis("genre").reset_index(name="film")
        k1.subheader("Jumlah film per genre")
        k1.caption("Satu film bisa masuk ke beberapa genre.")
        k1.altair_chart(grafik_batang(per_genre, "genre", "Genre", mendatar=True))

        dekade = (data_stat["tahun"].dropna() // 10 * 10).astype(int).astype(str)
        per_dekade = dekade.value_counts().sort_index()
        per_dekade = per_dekade.rename_axis("dekade").reset_index(name="film")
        k2.subheader("Jumlah film per dekade")
        k2.caption("1990 berarti 1990–1999. Film tanpa keterangan tahun tidak dihitung.")
        k2.altair_chart(grafik_batang(per_dekade, "dekade", "Dekade", mendatar=False))

        st.subheader("Film dengan rating tertinggi")
        min_penilai = st.slider("Minimal jumlah penilai", 1, 200, 50)
        terbaik = data_stat[data_stat["jumlah_rating"] >= min_penilai].nlargest(10, "rating")
        if terbaik.empty:
            st.info("Tidak ada film dengan penilai sebanyak itu. Turunkan batasnya.")
        else:
            st.dataframe(
                terbaik[["title", "tahun", "rating", "jumlah_rating"]],
                hide_index=True,
                column_config={
                    "title": "Judul",
                    "tahun": st.column_config.NumberColumn("Tahun", format="%d"),
                    "rating": st.column_config.ProgressColumn(
                        "Rating (dari 5)", min_value=0, max_value=5, format="%.2f"
                    ),
                    "jumlah_rating": "Jumlah penilai",
                },
            )
