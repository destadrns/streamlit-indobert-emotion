"""Praproses teks untuk demo.

Kedua fungsi di bawah disalin apa adanya dari notebook proyek supaya teks yang
masuk ke model demo diolah persis seperti saat model dilatih:
- bersihkan(): notebook 02, bagian 2 (pembersihan karakter)
- tandai():    notebook 03, bagian 2 (penyisipan token penanda)
"""
import re

# notebook 02 — pembersihan karakter
PENGGANTI = '\ufffd'
POLA_DERET_TANYA = re.compile(r'\?{2,}')


def bersihkan(teks):
    teks = POLA_DERET_TANYA.sub(' ', teks.replace(PENGGANTI, ' '))
    return re.sub(r' {2,}', ' ', teks).strip()


# notebook 03 — penyisipan token penanda
POLA_PENANDA = {
    '[KAPITAL]': re.compile(r'\b[A-Z]{4,}\b'),
    '[SERU]': re.compile(r'(?<!!)!(?!!)'),
    '[SERU_TUMPUK]': re.compile(r'!{2,}'),
    '[TANYA]': re.compile(r'(?<!\?)\?(?!\?)'),
    '[ULANG]': re.compile(r'([A-Za-z])\1{2,}'),
}
TOKEN = list(POLA_PENANDA)


def tandai(teks):
    # semua posisi dicari pada teks asli, lalu token disisipkan dari belakang ke depan
    sisipan = [(m.start(), token) for token in TOKEN if token != '[ULANG]'
               for m in POLA_PENANDA[token].finditer(teks)]
    sisipan += [(m.start(), '[ULANG]') for m in re.finditer(r'\S+', teks)
                if POLA_PENANDA['[ULANG]'].search(m.group())]
    hasil = teks
    for posisi, token in sorted(sisipan, key=lambda s: (s[0], TOKEN.index(s[1])), reverse=True):
        hasil = hasil[:posisi] + ' ' + token + ' ' + hasil[posisi:]
    return re.sub(r' {2,}', ' ', hasil).strip()
