import pandas as pd
from flask import Flask, redirect, render_template, request, url_for

from recommender import cari_judul, load_data_and_model, recommend_movies

app = Flask(__name__)

# Dimuat sekali saat server menyala, lalu dipakai oleh semua pengunjung
df, X, nn, norm_to_index = load_data_and_model()

TANPA_GENRE = "(no genres listed)"
PER_HALAMAN = 50
DAFTAR_GENRE = sorted(set(df["genres"].explode()) - {TANPA_GENRE})
POPULER = df.nlargest(5, "jumlah_rating")["title"].tolist()


@app.template_filter("ribuan")
def ribuan(angka):
    return f"{angka:,}".replace(",", ".")


@app.context_processor
def data_umum():
    """Data yang dipakai di semua halaman."""
    return {
        "daftar_genre": DAFTAR_GENRE,
        "jumlah_film": len(df),
        "jumlah_penilaian": int(df["jumlah_rating"].sum()),
    }


def info_film(i, skor=None):
    film = df.iloc[i]
    return {
        "judul": film["title"],
        "tahun": int(film["tahun"]) if pd.notna(film["tahun"]) else None,
        "genre": ", ".join(film["genres"]),
        "rating": film["rating"],
        "penilai": int(film["jumlah_rating"]),
        "skor": skor,
    }


def ambil_angka(nama, bawaan, minimal, maksimal, tipe=int):
    """Membaca angka dari URL dan menjaganya tetap di rentang yang diizinkan."""
    nilai = request.args.get(nama, bawaan, type=tipe)
    if nilai != nilai:  # NaN
        return bawaan
    return min(max(nilai, minimal), maksimal)


def ambil_genre():
    genre = request.args.get("genre", "")
    return genre if genre in DAFTAR_GENRE else ""


def saring_genre(genre):
    return df[df["genres"].apply(lambda g: genre in g)] if genre else df


@app.route("/")
def beranda():
    judul = request.args.get("judul", "").strip()[:200]
    jumlah = ambil_angka("jumlah", 5, 1, 20)
    skor_min = ambil_angka("skor_min", 0.0, 0.0, 1.0, float)
    genre = ambil_genre()

    dicari, hasil, pesan, saran = None, [], None, []
    if judul:
        rekomendasi, pesan, saran = recommend_movies(
            judul, df, X, nn, norm_to_index, jumlah, genre, skor_min
        )
        hasil = [info_film(i, skor) for i, skor in rekomendasi]
        ketemu = cari_judul(judul, norm_to_index)
        if ketemu is not None:
            dicari = info_film(norm_to_index[ketemu])

    return render_template(
        "index.html", judul=judul, jumlah=jumlah, skor_min=skor_min, genre=genre,
        dicari=dicari, hasil=hasil, pesan=pesan, saran=saran, populer=POPULER,
    )


@app.route("/acak")
def acak():
    return redirect(url_for("beranda", judul=df["title"].sample(1).iloc[0]))


@app.route("/film")
def daftar_film():
    cari = request.args.get("cari", "").strip()[:200]
    genre = ambil_genre()
    data = saring_genre(genre)
    if cari:
        data = data[data["title_norm"].str.contains(cari.lower(), regex=False)]

    total_halaman = max(1, -(-len(data) // PER_HALAMAN))  # pembulatan ke atas
    halaman = ambil_angka("halaman", 1, 1, total_halaman)
    awal = (halaman - 1) * PER_HALAMAN
    film = [info_film(i) for i in data.index[awal : awal + PER_HALAMAN]]
    return render_template(
        "film.html", film=film, total=len(data), cari=cari, genre=genre,
        halaman=halaman, total_halaman=total_halaman,
    )


@app.route("/statistik")
def statistik():
    genre = ambil_genre()
    data = saring_genre(genre)

    per_genre = data["genres"].explode().value_counts().drop(TANPA_GENRE, errors="ignore")
    dekade = (data["tahun"].dropna() // 10 * 10).astype(int)
    per_dekade = dekade.value_counts().sort_index()
    terbaik = data[data["jumlah_rating"] >= 50].nlargest(10, "rating")
    return render_template(
        "statistik.html", genre=genre, total=len(data),
        per_genre=[(nama, int(n)) for nama, n in per_genre.items()],
        per_dekade=[(f"{tahun}-an", int(n)) for tahun, n in per_dekade.items()],
        terbaik=[info_film(i) for i in terbaik.index],
    )


if __name__ == "__main__":
    app.run(debug=True)  # hanya untuk di komputer sendiri, server deploy memakai gunicorn
