"""Poster film dari HTML dan CSS: warna mengikuti genre, motif mengikuti nomor film."""
from html import escape

# Genre paling khas diletakkan di atas. Warna poster memakai genre pertama yang cocok.
# Isi: genre -> (warna latar, warna tulisan dan motif)
WARNA_GENRE = {
    "Horror": ("#5a0f16", "#ffb4a2"),
    "Sci-Fi": ("#1c5c8a", "#e9f4fb"),
    "Animation": ("#f4c03c", "#2a1a08"),
    "Western": ("#c4773a", "#1c0d04"),
    "War": ("#5c6140", "#f5f3e0"),
    "Musical": ("#d65a8c", "#22060f"),
    "Film-Noir": ("#d8d5cf", "#1a1a1a"),
    "Documentary": ("#8fb3a8", "#10241f"),
    "Fantasy": ("#5a4a9c", "#f2edff"),
    "Crime": ("#2d3a4a", "#f0d9a8"),
    "Mystery": ("#34424f", "#d5e6ee"),
    "Romance": ("#b83a56", "#fff0f0"),
    "Children": ("#6fbf9a", "#0c2a1d"),
    "Action": ("#e05a3a", "#1a0502"),
    "Adventure": ("#2a7362", "#f3fff9"),
    "Thriller": ("#3c3c46", "#f3e9d2"),
    "Comedy": ("#ee8f4d", "#2a1204"),
    "Drama": ("#7d8fa6", "#0e1620"),
}
WARNA_BAWAAN = ("#4d343c", "#f6ece0")
MOTIF = ["sinar", "cincin", "tirai", "titik", "matahari"]

CSS = """
<style>
.lampu { height: 10px; margin-bottom: 4px;
  background: radial-gradient(circle, #f2b134 0 3px, transparent 3.5px) left center / 20px 10px repeat-x; }
.poster { container-type: inline-size; width: 100%; }
.poster > div { display: flex; flex-direction: column; aspect-ratio: 2 / 3; overflow: hidden;
  border-radius: 4px; background: var(--latar); color: var(--tinta); }
.poster .gambar { flex: 1 1 0; min-height: 0; }
.poster .teks { padding: 6cqw 7cqw 7cqw; }
.poster .judul { display: -webkit-box; -webkit-box-orient: vertical; -webkit-line-clamp: 3; overflow: hidden;
  font: 800 14cqw/1.02 'Big Shoulders Display', 'Arial Narrow', sans-serif; overflow-wrap: anywhere; }
.poster .panjang { font-size: 10.5cqw; -webkit-line-clamp: 4; }
.poster .kecil { margin-top: 3cqw; font-size: max(12px, 6cqw); line-height: 1.25; }
.sinar { background: repeating-conic-gradient(from 0deg at 50% 100%, var(--tinta) 0 7deg, transparent 7deg 18deg); }
.cincin { background: repeating-radial-gradient(circle at 70% 40%, var(--tinta) 0 3cqw, transparent 3cqw 9cqw); }
.tirai { background: repeating-linear-gradient(90deg, var(--tinta) 0 3cqw, transparent 3cqw 10cqw); }
.titik { background: radial-gradient(circle, var(--tinta) 0 4cqw, transparent 4.4cqw) center / 16.6cqw 16.6cqw; }
.matahari { background: linear-gradient(var(--tinta), var(--tinta)) bottom / 100% 5cqw no-repeat,
  radial-gradient(circle at 50% 100%, var(--tinta) 0 32cqw, transparent 32.5cqw); }
.skor { margin-top: 2px; font-size: 14px; line-height: 1.4; }
.skor b { font-size: 18px; }
.skor .jalur { height: 6px; margin: 4px 0 6px; border-radius: 3px; background: #4d343c; }
.skor .isi { height: 100%; border-radius: 3px; background: #f2b134; }
.skor .alasan { min-height: 40px; color: #b9a6a0; }
@media (max-width: 640px) {
  .poster > div { aspect-ratio: 16 / 9; flex-direction: row; }
  .poster .gambar { flex: 0 0 38%; }
  .poster .teks { align-self: flex-end; }
  .poster .judul { font-size: 8cqw; } .poster .panjang { font-size: 6.5cqw; }
  .poster .kecil { font-size: 14px; }
  .skor .alasan { min-height: 0; }
}
</style>
"""


def poster_html(film):
    """Membuat poster dari satu baris data film."""
    genre = next((g for g in WARNA_GENRE if g in film["genres"]), None)
    latar, tinta = WARNA_GENRE.get(genre, WARNA_BAWAAN)
    nomor = int(film["movieId"])
    motif = MOTIF[(nomor + nomor // 5) % len(MOTIF)]
    judul = escape(film["title"])
    ukuran = "judul panjang" if len(film["title"]) > 24 else "judul"
    tahun = int(film["tahun"]) if film["tahun"] == film["tahun"] else None  # NaN: tanpa tahun
    kecil = " · ".join(str(x) for x in (tahun, genre) if x)
    return (
        f'<div class="poster" title="{judul}"><div style="--latar:{latar};--tinta:{tinta}">'
        f'<div class="gambar {motif}"></div><div class="teks">'
        f'<div class="{ukuran}">{judul}</div><div class="kecil">{kecil}</div>'
        "</div></div></div>"
    )


def skor_html(skor, genre_sama):
    """Skor kemiripan beserta alasannya, ditampilkan di bawah poster."""
    alasan = "Genre sama: " + ", ".join(genre_sama) if genre_sama else "Mirip dari kata di judul"
    return (
        f'<div class="skor">Kemiripan <b>{skor:.3f}</b>'
        f'<div class="jalur"><div class="isi" style="width:{skor * 100:.1f}%"></div></div>'
        f'<div class="alasan">{escape(alasan)}</div></div>'
    )
