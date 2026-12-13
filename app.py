"""Klasifikasi emosi ulasan Tokopedia dengan model IndoBERT paralinguistik."""

import json
import os
import random
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from datetime import datetime
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from praproses import TOKEN, bersihkan, tandai

PROYEK = Path(__file__).resolve().parent
MODEL = PROYEK / 'models' / 'paralinguistik_s43_f4'
DATA = PROYEK / 'data' / 'contoh_ulasan.csv'
MODEL_URL = os.environ.get(
    'MODEL_URL',
    'https://github.com/destadrns/streamlit-indobert-emotion/releases/download/v1.0.0/model.safetensors',
)
ID_CONTOH = [80, 388, 205, 146, 266]
EMOSI = ('Anger', 'Fear', 'Happy', 'Love', 'Sadness')
BATAS_ULASAN = 100
APIFY_ACTOR = 'shahidirfan~Tokopedia-Reviews-Scraper'
URUTAN_APIFY = {
    'Acak dari pool': 'create_time desc',
    'Terbaru': 'create_time desc',
    'Paling membantu': 'informative_score desc',
    'Rating terendah': 'rating asc',
}

WARNA_UTAMA = '#2B4C7E'
WARNA_SEKUNDER = '#5B7BA6'
WARNA_REDUP = '#CBD5E1'
WARNA_ANGER = '#B44332'
WARNA_TEKS = '#1E293B'
WARNA_SUBTEKS = '#475569'


def format_persen(nilai):
    return f'{nilai:.1f}%'.replace('.', ',')


def deteksi_token(teks_bertanda):
    bagian = set(teks_bertanda.split())
    return [token for token in TOKEN if token in bagian]


def label_token(daftar_token):
    return ', '.join(daftar_token) if daftar_token else '-'


def ambil_token_apify():
    try:
        token = st.secrets.get('APIFY_TOKEN', '')
        if token:
            return str(token).strip()
    except Exception:
        pass
    return os.environ.get('APIFY_TOKEN', '').strip()


def ambil_ulasan_tokopedia(url_produk, batas, mode_ambil, token):
    url_bersih = url_produk.strip()
    if not url_bersih or ('tokopedia.com' not in url_bersih.lower() and not url_bersih.isdigit()):
        raise ValueError('Masukkan tautan produk Tokopedia yang valid (mis. https://www.tokopedia.com/toko/produk).')
    if not token.strip():
        raise ValueError(
            'Konfigurasi APIFY_TOKEN belum tersedia pada Secrets aplikasi. '
            'Gunakan mode Tempel ulasan sebagai alternatif.'
        )

    target_pool = min(batas * 2, 150) if mode_ambil == 'Acak dari pool' else batas
    payload = {
        'product_url': url_bersih,
        'results_wanted': target_pool,
        'max_pages': max(15, target_pool // 6),
        'sort_by': URUTAN_APIFY.get(mode_ambil, 'create_time desc'),
    }
    endpoint = (
        f'https://api.apify.com/v2/acts/{APIFY_ACTOR}/run-sync-get-dataset-items'
        f'?token={urllib.parse.quote(token.strip())}&timeout=120'
    )
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode('utf-8'),
        headers={'Content-Type': 'application/json', 'Accept': 'application/json'},
        method='POST',
    )
    try:
        with urllib.request.urlopen(req, timeout=135) as resp:
            items = json.loads(resp.read().decode('utf-8'))
    except urllib.error.HTTPError as err:
        if err.code in (401, 403):
            raise RuntimeError('API token Apify tidak valid atau kedaluwarsa.') from err
        if err.code == 402:
            raise RuntimeError('Kredit bulanan akun Apify habis. Gunakan mode Tempel ulasan sebagai cadangan.') from err
        raise RuntimeError(f'Gagal mengambil ulasan dari Apify (HTTP {err.code}).') from err
    except (urllib.error.URLError, TimeoutError) as err:
        raise RuntimeError('Koneksi ke Apify gagal atau melewati batas waktu. Coba lagi atau gunakan Tempel ulasan.') from err

    if not isinstance(items, list):
        raise RuntimeError('Format respons Apify tidak sesuai.')

    nama_produk = ''
    pool = []
    terlihat = set()
    for item in items:
        if not isinstance(item, dict):
            continue
        if not nama_produk:
            nama_produk = str(item.get('product_name') or '').strip()
        teks = str(item.get('review_text') or item.get('text') or '').strip()
        if not teks or not bersihkan(teks) or teks in terlihat:
            continue
        terlihat.add(teks)
        pool.append((teks, item.get('rating')))

    if not pool:
        raise RuntimeError('Tidak ditemukan ulasan berteks pada tautan produk tersebut.')

    jumlah_pool = len(pool)
    if mode_ambil == 'Acak dari pool' and jumlah_pool > batas:
        terpilih = random.sample(pool, batas)
    else:
        terpilih = pool[:batas]
    return [t for t, _ in terpilih], [r for _, r in terpilih], nama_produk, jumlah_pool


def bangun_tabel(hasil):
    baris = []
    daftar_rating = hasil.get('rating') or [None] * len(hasil['ulasan'])
    for teks, bertanda, label, prob, daftar_token, rating in zip(
        hasil['ulasan'], hasil['bertanda'], hasil['prediksi'], hasil['prob'], hasil['token'], daftar_rating,
    ):
        item = {
            'waktu_klasifikasi': hasil['waktu'],
            'sumber': hasil['sumber'],
            'ulasan': teks,
            'prediksi_emosi': label,
            'keyakinan_persen': round(prob[label] * 100, 1),
            'token_penanda': label_token(daftar_token),
        }
        if hasil.get('rating') is not None:
            item['rating_bintang'] = rating
        for emosi in EMOSI:
            item[f'prob_{emosi}'] = round(prob.get(emosi, 0.0), 4)
        item['teks_bertanda'] = bertanda
        if hasil['label_acuan'] is not None:
            item['label_acuan'] = hasil['label_acuan']
        baris.append(item)
    return pd.DataFrame(baris)


def buat_csv(hasil):
    return bangun_tabel(hasil).to_csv(index=False).encode('utf-8-sig')


def ringkasan_emosi(daftar_prediksi):
    total = len(daftar_prediksi)
    hitung = Counter(daftar_prediksi)
    baris = []
    for emosi in EMOSI:
        jumlah = hitung.get(emosi, 0)
        persen = jumlah / total * 100 if total else 0.0
        baris.append({
            'Emosi': emosi,
            'Jumlah': jumlah,
            'Persentase': format_persen(persen),
            'Label': f'{jumlah} ulasan ({format_persen(persen)})',
            'Warna': WARNA_ANGER if emosi == 'Anger' else WARNA_SEKUNDER,
        })
    return pd.DataFrame(baris)


def grafik_batang(df, kolom_nilai, urutan, batas_x, tinggi):
    dasar = alt.Chart(df).encode(
        y=alt.Y(
            'Emosi:N',
            sort=urutan,
            title=None,
            axis=alt.Axis(
                domain=False, ticks=False, labelPadding=10,
                labelFontSize=13, labelFontWeight=500, labelColor=WARNA_TEKS,
            ),
        ),
        x=alt.X(
            f'{kolom_nilai}:Q',
            title=None,
            scale=alt.Scale(domain=[0, batas_x]),
            axis=None,
        ),
    )
    batang = dasar.mark_bar(size=22, cornerRadiusEnd=4).encode(
        color=alt.Color('Warna:N', scale=None, legend=None),
        tooltip=[alt.Tooltip('Emosi:N'), alt.Tooltip('Label:N', title='Hasil')],
    )
    teks = dasar.mark_text(
        align='left', baseline='middle', dx=8,
        fontSize=12.5, fontWeight=500, color=WARNA_SUBTEKS,
    ).encode(text='Label:N')
    return (batang + teks).properties(height=tinggi).configure(
        background='transparent',
    ).configure_view(strokeWidth=0)


def pastikan_bobot_model():
    bobot = MODEL / 'model.safetensors'
    if bobot.is_file() and bobot.stat().st_size > 1_000_000:
        return bobot
    if not MODEL_URL.startswith('https://'):
        raise ValueError('MODEL_URL harus menggunakan skema https://')
    MODEL.mkdir(parents=True, exist_ok=True)
    sementara = MODEL / 'model.safetensors.tmp'
    req = urllib.request.Request(MODEL_URL, headers={'User-Agent': 'streamlit-indobert-emotion/1.0'})
    try:
        with urllib.request.urlopen(req, timeout=180) as resp, open(sementara, 'wb') as out:
            while True:
                potongan = resp.read(1024 * 1024)
                if not potongan:
                    break
                out.write(potongan)
        os.replace(sementara, bobot)
    except Exception:
        if sementara.exists():
            sementara.unlink()
        raise
    return bobot


@st.cache_resource(show_spinner=False)
def muat_model():
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    pastikan_bobot_model()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, local_files_only=True)
    info = json.loads((MODEL / 'info_demo.json').read_text(encoding='utf-8'))
    return tokenizer, model.to(device).eval(), info['max_len']


def prediksi(ulasan_bertanda):
    import torch

    tokenizer, model, max_len = muat_model()
    urutan_label = [model.config.id2label[i] for i in range(model.config.num_labels)]
    prediksi_label = []
    semua_prob = []
    with torch.inference_mode():
        for awal in range(0, len(ulasan_bertanda), 16):
            encoded = tokenizer(
                ulasan_bertanda[awal:awal + 16],
                padding=True, truncation=True, max_length=max_len, return_tensors='pt',
            ).to(model.device)
            logits = model(
                input_ids=encoded['input_ids'], attention_mask=encoded['attention_mask'],
            ).logits
            prob = torch.softmax(logits.float(), dim=1).cpu().tolist()
            for baris in prob:
                idx = max(range(len(baris)), key=baris.__getitem__)
                prediksi_label.append(urutan_label[idx])
                semua_prob.append(dict(zip(urutan_label, baris)))
    return prediksi_label, semua_prob


def tampilkan_tunggal(hasil):
    label = hasil['prediksi'][0]
    prob = hasil['prob'][0]
    daftar_token = hasil['token'][0]

    kol_judul, kol_unduh = st.columns([4.5, 1], vertical_alignment='bottom')
    with kol_judul:
        st.subheader('Hasil klasifikasi')
        st.caption(f"Sumber: {hasil['sumber']} · {hasil['waktu']}")
    with kol_unduh:
        st.download_button(
            'Unduh CSV',
            data=buat_csv(hasil),
            file_name=f"hasil_klasifikasi_emosi_{hasil['waktu_berkas']}.csv",
            mime='text/csv',
            on_click='ignore',
            width='stretch',
        )

    kolom = st.columns(3 if hasil['label_acuan'] is not None else 2)
    kolom[0].metric(
        'Prediksi emosi',
        label,
        delta='Prioritas tindak lanjut' if label == 'Anger' else 'Kelas probabilitas tertinggi',
        delta_color='off',
        delta_arrow='off',
        border=True,
    )
    kolom[1].metric(
        'Keyakinan',
        format_persen(prob[label] * 100),
        delta='Probabilitas softmax',
        delta_color='off',
        delta_arrow='off',
        border=True,
    )
    if hasil['label_acuan'] is not None:
        cocok_label = 'Sesuai acuan' if label == hasil['label_acuan'] else 'Berbeda dari acuan'
        kolom[2].metric(
            'Label acuan',
            hasil['label_acuan'],
            delta=cocok_label,
            delta_color='off',
            delta_arrow='off',
            border=True,
        )

    kol_kiri, kol_kanan = st.columns([1.25, 1], gap='medium')
    with kol_kiri:
        with st.container(border=True):
            st.markdown('**Distribusi probabilitas lima kelas emosi**')
            teks_token = ' '.join(f'`{token}`' for token in daftar_token) if daftar_token else 'Tidak ditemukan'
            st.caption(f'Token penanda terdeteksi: {teks_token}')

            df_prob = pd.DataFrame([
                {
                    'Emosi': emosi,
                    'Probabilitas': round(prob.get(emosi, 0.0) * 100, 1),
                    'Label': format_persen(prob.get(emosi, 0.0) * 100),
                    'Warna': (
                        (WARNA_ANGER if emosi == 'Anger' else WARNA_UTAMA)
                        if emosi == label else WARNA_REDUP
                    ),
                }
                for emosi in EMOSI
            ]).sort_values('Probabilitas', ascending=False)
            grafik = grafik_batang(df_prob, 'Probabilitas', list(df_prob['Emosi']), 118, 195)
            st.altair_chart(grafik, width='stretch', theme=None)

    with kol_kanan:
        with st.container(border=True):
            st.markdown('**Teks ulasan dan hasil penyisipan token**')
            st.caption('Teks masukan asli')
            st.write(hasil['ulasan'][0])
            st.caption('Teks bertanda untuk masukan IndoBERT')
            st.code(hasil['bertanda'][0], language=None)


def tampilkan_banyak(hasil):
    total = len(hasil['prediksi'])
    hitung = Counter(hasil['prediksi'])
    jumlah_anger = hitung.get('Anger', 0)
    jumlah_berpenanda = sum(1 for daftar in hasil['token'] if daftar)
    rata_keyakinan = sum(
        prob[label] * 100 for label, prob in zip(hasil['prediksi'], hasil['prob'])
    ) / total

    kol_judul, kol_unduh = st.columns([4.5, 1], vertical_alignment='bottom')
    with kol_judul:
        st.subheader(f'Ringkasan {total} ulasan')
        ket_sumber = f"Sumber: {hasil['sumber']} · {hasil['waktu']}"
        if hasil.get('info_ambil'):
            ket_sumber += f" · {hasil['info_ambil']}"
        st.caption(ket_sumber)
    with kol_unduh:
        st.download_button(
            'Unduh CSV',
            data=buat_csv(hasil),
            file_name=f"hasil_klasifikasi_emosi_{hasil['waktu_berkas']}.csv",
            mime='text/csv',
            on_click='ignore',
            width='stretch',
        )

    k1, k2, k3 = st.columns(3)
    k1.metric(
        'Anger (prioritas)',
        f'{jumlah_anger} ulasan',
        delta=f'{format_persen(jumlah_anger / total * 100)} dari total',
        delta_color='off',
        delta_arrow='off',
        border=True,
    )
    k2.metric(
        'Ulasan berpenanda',
        f'{jumlah_berpenanda} ulasan',
        delta=f'{format_persen(jumlah_berpenanda / total * 100)} dari total',
        delta_color='off',
        delta_arrow='off',
        border=True,
    )
    k3.metric(
        'Rata-rata keyakinan',
        format_persen(rata_keyakinan),
        delta='Probabilitas prediksi',
        delta_color='off',
        delta_arrow='off',
        border=True,
    )

    df_ringkas = ringkasan_emosi(hasil['prediksi'])
    kol_grafik, kol_tabel_ringkas = st.columns([1.7, 1], gap='medium')
    with kol_grafik:
        with st.container(border=True):
            st.markdown('**Distribusi lima emosi**')
            st.caption('Kelas Anger ditandai terakota sebagai prioritas tindak lanjut penjual.')
            batas_x = max(int(df_ringkas['Jumlah'].max()), 1) * 1.38
            grafik = grafik_batang(df_ringkas, 'Jumlah', list(EMOSI), batas_x, 205)
            st.altair_chart(grafik, width='stretch', theme=None)
    with kol_tabel_ringkas:
        with st.container(border=True):
            st.markdown('**Rincian per kelas**')
            st.caption('Proporsi prediksi seluruh ulasan')
            st.dataframe(
                df_ringkas[['Emosi', 'Jumlah', 'Persentase']],
                hide_index=True,
                width='stretch',
                height=212,
            )

    st.session_state.setdefault('filter_emosi', 'Semua')
    pilihan = st.segmented_control(
        'Filter emosi',
        options=['Semua', *EMOSI],
        required=True,
        format_func=lambda o: f'{o} ({total if o == "Semua" else hitung.get(o, 0)})',
        key='filter_emosi',
    )

    data_tampil = {
        'Ulasan': hasil['ulasan'],
        'Prediksi': hasil['prediksi'],
        'Keyakinan': [round(p[l] * 100, 1) for l, p in zip(hasil['prediksi'], hasil['prob'])],
        'Token penanda': [label_token(daftar) for daftar in hasil['token']],
    }
    konfig_kolom = {
        'Ulasan': st.column_config.TextColumn('Ulasan', width='large'),
        'Prediksi': st.column_config.TextColumn('Prediksi', width='small'),
        'Keyakinan': st.column_config.ProgressColumn(
            'Keyakinan', format='%.1f%%', min_value=0, max_value=100, width='small',
        ),
        'Token penanda': st.column_config.TextColumn('Token penanda', width='medium'),
    }
    if hasil.get('rating') is not None:
        data_tampil['Bintang'] = [f'{r} ★' if r is not None else '-' for r in hasil['rating']]
        konfig_kolom['Bintang'] = st.column_config.TextColumn('Bintang (info)', width='small')

    df_tampil = pd.DataFrame(data_tampil)
    if pilihan != 'Semua':
        df_tampil = df_tampil[df_tampil['Prediksi'] == pilihan]

    if df_tampil.empty:
        st.info(f'Tidak ada ulasan dengan emosi {pilihan} pada hasil ini.')
    else:
        st.dataframe(
            df_tampil,
            hide_index=True,
            width='stretch',
            height=440,
            column_config=konfig_kolom,
        )


def main():
    st.set_page_config(page_title='Klasifikasi Emosi Ulasan Tokopedia', layout='wide')
    st.markdown(
        '<style>.block-container { max-width: 1180px; padding-top: 1.8rem; padding-bottom: 2.5rem; }</style>',
        unsafe_allow_html=True,
    )
    st.title('Klasifikasi Emosi Ulasan Tokopedia')
    st.caption('Model IndoBERT dengan token penanda paralinguistik tekstual')

    label_acuan = None
    id_ulasan = None
    url_produk = ''
    batas_ambil = 50
    mode_ambil = 'Acak dari pool'
    token_apify = ambil_token_apify()
    ulasan = []

    with st.container(border=True):
        sumber = st.segmented_control(
            'Sumber ulasan',
            options=['Tautan Tokopedia', 'Tempel ulasan', 'Contoh dataset'],
            default='Tautan Tokopedia',
            required=True,
            label_visibility='collapsed',
        )
        if sumber == 'Tautan Tokopedia':
            k_url, k_batas, k_mode = st.columns([3.2, 0.9, 1.3], gap='small')
            url_produk = k_url.text_input(
                'Tautan produk Tokopedia',
                placeholder='https://www.tokopedia.com/nama-toko/nama-produk',
            )
            batas_ambil = k_batas.selectbox('Batas ulasan', options=[50, 100], index=0)
            mode_ambil = k_mode.selectbox('Cara ambil', options=list(URUTAN_APIFY.keys()), index=0)
            info_masukan = (
                f'Ambil real-time hingga {batas_ambil} ulasan ({mode_ambil.lower()}). '
                'Model hanya membaca teks ulasan, bukan rating bintang.'
            )
            label_tombol = 'Ambil & Klasifikasikan'
        elif sumber == 'Contoh dataset':
            if not DATA.is_file():
                st.warning('Berkas contoh belum tersedia. Pilih Tempel ulasan untuk memasukkan teks.')
                st.stop()
            contoh = pd.read_csv(DATA, usecols=['id_asli', 'teks', 'Emotion']).set_index('id_asli')
            contoh = contoh.reindex(ID_CONTOH).dropna(subset=['teks', 'Emotion'])
            if contoh.empty:
                st.warning('Contoh ulasan belum tersedia. Pilih Tempel ulasan untuk memasukkan teks.')
                st.stop()
            id_ulasan = st.selectbox(
                'Pilih contoh ulasan uji',
                contoh.index,
                format_func=lambda i: contoh.at[i, 'teks'],
            )
            ulasan = [contoh.at[id_ulasan, 'teks']]
            label_acuan = contoh.at[id_ulasan, 'Emotion']
            info_masukan = 'Lima sampel data uji fold 4 yang mewakili tiap kelas emosi.'
            label_tombol = 'Klasifikasikan'
        else:
            masukan = st.text_area(
                'Teks ulasan',
                placeholder='Tempel satu atau beberapa ulasan Tokopedia di sini (satu ulasan per baris).',
                height=160,
                label_visibility='collapsed',
            )
            ulasan = [baris.strip() for baris in masukan.splitlines() if baris.strip()]
            if not ulasan:
                info_masukan = f'Satu ulasan per baris, maksimal {BATAS_ULASAN} ulasan.'
            elif len(ulasan) <= BATAS_ULASAN:
                info_masukan = f'{len(ulasan)} / {BATAS_ULASAN} ulasan siap diklasifikasikan.'
            else:
                info_masukan = f'{len(ulasan)} / {BATAS_ULASAN} ulasan — kurangi hingga maksimal {BATAS_ULASAN} baris.'
            label_tombol = 'Klasifikasikan'

        kol_info, kol_tombol = st.columns([4.2, 1.2], vertical_alignment='center')
        kol_info.caption(info_masukan)
        klik = kol_tombol.button(label_tombol, type='primary', width='stretch')

    if klik:
        st.session_state.pop('hasil', None)
        berkas_meta = ('config.json', 'tokenizer.json', 'info_demo.json')
        if any(not (MODEL / nama).is_file() for nama in berkas_meta):
            st.error('Berkas konfigurasi atau tokenizer belum lengkap di models/paralinguistik_s43_f4.')
            st.stop()

        daftar_rating = None
        info_ambil = ''
        if sumber == 'Tautan Tokopedia':
            try:
                with st.spinner(f'Mengambil hingga {batas_ambil} ulasan Tokopedia secara real-time...'):
                    ulasan, daftar_rating, nama_produk, jumlah_pool = ambil_ulasan_tokopedia(
                        url_produk, batas_ambil, mode_ambil, token_apify,
                    )
                bagian_info = [f'{mode_ambil} ({len(ulasan)} dari {jumlah_pool} ulasan berteks)']
                if nama_produk:
                    bagian_info.insert(0, nama_produk[:60])
                info_ambil = ' · '.join(bagian_info)
            except (ValueError, RuntimeError) as err:
                st.error(str(err))
                st.stop()
        else:
            if not ulasan:
                st.warning('Masukkan setidaknya satu ulasan.')
                st.stop()
            if len(ulasan) > BATAS_ULASAN:
                st.warning(f'Masukkan maksimal {BATAS_ULASAN} ulasan dalam sekali klasifikasi.')
                st.stop()

        bersih = [bersihkan(teks) for teks in ulasan]
        if not all(bersih):
            st.warning('Pastikan setiap baris berisi teks ulasan.')
            st.stop()

        if not (MODEL / 'model.safetensors').is_file():
            try:
                with st.spinner('Mengunduh bobot model (±418 MB) dari GitHub Release untuk pemakaian pertama...'):
                    pastikan_bobot_model()
            except Exception as err:
                st.error(
                    'Gagal mengunduh bobot model dari GitHub Release. '
                    f'Unduh manual `model.safetensors` dari {MODEL_URL} lalu letakkan di '
                    f'`models/paralinguistik_s43_f4/model.safetensors`. Detail: {err}'
                )
                st.stop()

        bertanda = [tandai(teks) for teks in bersih]
        with st.spinner('Mengklasifikasikan ulasan...'):
            prediksi_label, semua_prob = prediksi(bertanda)

        sekarang = datetime.now()
        st.session_state['hasil'] = {
            'sumber': sumber,
            'id_ulasan': id_ulasan,
            'waktu': sekarang.strftime('%Y-%m-%d %H:%M:%S'),
            'waktu_berkas': sekarang.strftime('%Y%m%d_%H%M%S'),
            'ulasan': ulasan,
            'bertanda': bertanda,
            'prediksi': prediksi_label,
            'prob': semua_prob,
            'token': [deteksi_token(teks) for teks in bertanda],
            'label_acuan': label_acuan,
            'rating': daftar_rating,
            'info_ambil': info_ambil,
        }
        st.session_state['filter_emosi'] = 'Semua'

    hasil = st.session_state.get('hasil')
    cocok = (
        hasil is not None
        and hasil['sumber'] == sumber
        and (sumber != 'Contoh dataset' or hasil.get('id_ulasan') == id_ulasan)
    )
    if cocok:
        if len(hasil['prediksi']) == 1:
            tampilkan_tunggal(hasil)
        else:
            tampilkan_banyak(hasil)


if __name__ == '__main__':
    main()
