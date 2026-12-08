"""Klasifikasi emosi ulasan Tokopedia dengan model IndoBERT paralinguistik."""

import json
import os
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


def bangun_tabel(hasil):
    baris = []
    for teks, bertanda, label, prob, daftar_token in zip(
        hasil['ulasan'], hasil['bertanda'], hasil['prediksi'], hasil['prob'], hasil['token'],
    ):
        item = {
            'waktu_klasifikasi': hasil['waktu'],
            'sumber': hasil['sumber'],
            'ulasan': teks,
            'prediksi_emosi': label,
            'keyakinan_persen': round(prob[label] * 100, 1),
            'token_penanda': label_token(daftar_token),
        }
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

    kol_judul, kol_unduh = st.columns([3, 1], vertical_alignment='bottom')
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

    with st.container(border=True):
        teks_token = ' '.join(f'`{token}`' for token in daftar_token) if daftar_token else 'Tidak ditemukan'
        st.markdown(f'**Token penanda terdeteksi:** {teks_token}')
        st.caption('Distribusi probabilitas lima kelas emosi')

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
        grafik = grafik_batang(df_prob, 'Probabilitas', list(df_prob['Emosi']), 118, 175)
        st.altair_chart(grafik, width='stretch', theme=None)

    with st.expander('Lihat teks dengan token penanda'):
        st.code(hasil['bertanda'][0], language=None)


def tampilkan_banyak(hasil):
    total = len(hasil['prediksi'])
    hitung = Counter(hasil['prediksi'])
    jumlah_anger = hitung.get('Anger', 0)
    jumlah_berpenanda = sum(1 for daftar in hasil['token'] if daftar)
    rata_keyakinan = sum(
        prob[label] * 100 for label, prob in zip(hasil['prediksi'], hasil['prob'])
    ) / total

    kol_judul, kol_unduh = st.columns([3, 1], vertical_alignment='bottom')
    with kol_judul:
        st.subheader(f'Ringkasan {total} ulasan')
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
    with st.container(border=True):
        st.markdown('**Distribusi lima emosi**')
        st.caption('Kelas Anger ditandai terakota sebagai prioritas tindak lanjut penjual.')
        batas_x = max(int(df_ringkas['Jumlah'].max()), 1) * 1.42
        grafik = grafik_batang(df_ringkas, 'Jumlah', list(EMOSI), batas_x, 190)
        st.altair_chart(grafik, width='stretch', theme=None)

    st.session_state.setdefault('filter_emosi', 'Semua')
    pilihan = st.segmented_control(
        'Filter emosi',
        options=['Semua', *EMOSI],
        required=True,
        format_func=lambda o: f'{o} ({total if o == "Semua" else hitung.get(o, 0)})',
        key='filter_emosi',
    )

    df_tampil = pd.DataFrame({
        'Ulasan': hasil['ulasan'],
        'Prediksi': hasil['prediksi'],
        'Keyakinan': [round(p[l] * 100, 1) for l, p in zip(hasil['prediksi'], hasil['prob'])],
        'Token penanda': [label_token(daftar) for daftar in hasil['token']],
    })
    if pilihan != 'Semua':
        df_tampil = df_tampil[df_tampil['Prediksi'] == pilihan]

    if df_tampil.empty:
        st.info(f'Tidak ada ulasan dengan emosi {pilihan} pada hasil ini.')
    else:
        st.dataframe(
            df_tampil,
            hide_index=True,
            width='stretch',
            column_config={
                'Ulasan': st.column_config.TextColumn('Ulasan', width='large'),
                'Prediksi': st.column_config.TextColumn('Prediksi', width='small'),
                'Keyakinan': st.column_config.ProgressColumn(
                    'Keyakinan', format='%.1f%%', min_value=0, max_value=100, width='small',
                ),
                'Token penanda': st.column_config.TextColumn('Token penanda', width='medium'),
            },
        )


def main():
    st.set_page_config(page_title='Klasifikasi Emosi Ulasan Tokopedia', layout='centered')
    st.markdown(
        '<style>.block-container { max-width: 780px; padding-top: 2.2rem; padding-bottom: 2.5rem; }</style>',
        unsafe_allow_html=True,
    )
    st.title('Klasifikasi Emosi Ulasan Tokopedia')
    st.caption('Model IndoBERT dengan token penanda paralinguistik tekstual')

    label_acuan = None
    id_ulasan = None
    with st.container(border=True):
        sumber = st.segmented_control(
            'Sumber ulasan',
            options=['Contoh dataset', 'Tempel ulasan'],
            default='Contoh dataset',
            required=True,
            label_visibility='collapsed',
        )
        if sumber == 'Contoh dataset':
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
        else:
            masukan = st.text_area(
                'Teks ulasan',
                placeholder='Tempel satu atau beberapa ulasan Tokopedia di sini (satu ulasan per baris).',
                height=150,
                label_visibility='collapsed',
            )
            ulasan = [baris.strip() for baris in masukan.splitlines() if baris.strip()]
            if not ulasan:
                info_masukan = f'Satu ulasan per baris, maksimal {BATAS_ULASAN} ulasan.'
            elif len(ulasan) <= BATAS_ULASAN:
                info_masukan = f'{len(ulasan)} / {BATAS_ULASAN} ulasan siap diklasifikasikan.'
            else:
                info_masukan = f'{len(ulasan)} / {BATAS_ULASAN} ulasan — kurangi hingga maksimal {BATAS_ULASAN} baris.'

        kol_info, kol_tombol = st.columns([3, 1], vertical_alignment='center')
        kol_info.caption(info_masukan)
        klik = kol_tombol.button('Klasifikasikan', type='primary', width='stretch')

    if klik:
        st.session_state.pop('hasil', None)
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
        berkas_meta = ('config.json', 'tokenizer.json', 'info_demo.json')
        if any(not (MODEL / nama).is_file() for nama in berkas_meta):
            st.error('Berkas konfigurasi atau tokenizer belum lengkap di models/paralinguistik_s43_f4.')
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
