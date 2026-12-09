from pathlib import Path
from io import BytesIO
import json
import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError
from inference import CLASSES, predict

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title='ForestWatch CNN', page_icon='🌲', layout='wide')

st.markdown("""
<style>
.block-container {padding-top: 1.6rem; max-width: 1200px;}
.hero {background: linear-gradient(120deg, #0b3d2e 0%, #087E8B 55%, #f4a259 100%);
  border-radius: 22px; padding: 2.2rem 2.4rem; color: #fff; margin-bottom: 1.4rem;
  box-shadow: 0 12px 30px rgba(8,126,139,.25);}
.hero h1 {color: #fff; font-size: 2.4rem; margin: 0 0 .4rem 0; line-height: 1.15;}
.hero p {color: #eafaf7; font-size: 1.05rem; margin: 0;}
.pill {display: inline-block; background: rgba(255,255,255,.18); border: 1px solid rgba(255,255,255,.35);
  padding: .2rem .75rem; border-radius: 999px; font-size: .8rem; margin: 0 .35rem .8rem 0;}
.card {background: #fff; border: 1px solid #e3ecec; border-radius: 16px; padding: 1.1rem 1.2rem;
  box-shadow: 0 4px 14px rgba(23,44,53,.06); height: 100%;}
.card .k {font-size: .8rem; color: #5b7078; text-transform: uppercase; letter-spacing: .04em;}
.card .v {font-size: 1.8rem; font-weight: 700; color: #172C35; margin-top: .2rem;}
.result {border-radius: 18px; padding: 1.3rem 1.4rem; color: #fff; margin-bottom: .8rem;}
.result .lbl {font-size: .85rem; opacity: .9;} .result .cls {font-size: 2rem; font-weight: 800;}
.r-aman {background: linear-gradient(120deg,#1b7f4b,#3fb36f);}
.r-api {background: linear-gradient(120deg,#b42318,#f97316);}
.r-asap {background: linear-gradient(120deg,#475467,#98a2b3);}
.note {font-size: .85rem; color: #5b7078;}
div[data-testid="stSidebar"] {background: #f0f5f5;}
</style>
""", unsafe_allow_html=True)

CLASS_STYLE = {'Aman': ('r-aman', '🌳'), 'Terbakar/Api': ('r-api', '🔥'), 'Asap': ('r-asap', '💨')}


@st.cache_data
def read_base():
    return (json.loads((ROOT / 'hasil/metadata.json').read_text(encoding='utf-8')),
            pd.read_csv(ROOT / 'hasil/training_history.csv'),
            pd.read_csv(ROOT / 'dataset/distribusi.csv'))


@st.cache_resource
def load_model(path, modified):
    from tensorflow import keras
    model = keras.models.load_model(path, compile=False, safe_mode=True)
    if tuple(model.input_shape[1:]) != (150, 150, 3) or model.output_shape[-1] != 3:
        raise ValueError('Arsitektur checkpoint tidak cocok.')
    if not abs(float(model.get_layer('normalisasi').scale) - 1/255) < 1e-8:
        raise ValueError('Normalisasi checkpoint tidak sesuai dengan notebook.')
    return model


@st.cache_resource(show_spinner='Menyiapkan model AI (sekali saja, ±1 menit)...')
def load_zero_shot():
    from zero_shot import load_classifier
    return load_classifier()


def card(col, key, value):
    col.markdown(f'<div class="card"><div class="k">{key}</div><div class="v">{value}</div></div>',
                 unsafe_allow_html=True)


def tensorflow_available():
    try:
        import tensorflow  # noqa: F401
        return True
    except Exception:
        return False


meta, hist, dist = read_base()
model_path = ROOT / 'model/model_cnn_kebakaran_terbaik.keras'
metrics_path = ROOT / 'hasil/evaluasi.json'
use_cnn = model_path.is_file() and tensorflow_available()

with st.sidebar:
    st.markdown('## 🌲 ForestWatch')
    st.caption('Klasifikasi citra kebakaran hutan')
    page = st.radio('Navigasi', ['🔍 Uji foto', '📊 Ringkasan', '🗂️ Dataset', '📈 Training', '🧪 Evaluasi test'])
    st.divider()
    st.markdown('**Model prediksi aktif**')
    if use_cnn:
        st.success('CNN hasil training (checkpoint epoch 16)')
    else:
        st.info('CLIP zero-shot (pretrained). Checkpoint CNN belum diunggah.')
    st.caption('Prototipe penelitian, bukan sistem peringatan darurat.')

st.markdown(f"""
<div class="hero">
  <span class="pill">CNN • 3 kelas</span><span class="pill">{dist.total.sum():,} citra</span>
  <span class="pill">{len(hist)} epoch</span>
  <h1>Pemantauan Kebakaran Hutan</h1>
  <p>Unggah foto hutan dan lihat apakah kondisinya <b>Aman</b>, ada <b>Api</b>, atau ada <b>Asap</b>.</p>
</div>
""", unsafe_allow_html=True)

if page == '🔍 Uji foto':
    left, right = st.columns([1, 1], gap='large')
    with left:
        st.subheader('1. Pilih foto')
        source = st.radio('Sumber foto', ['Unggah file', 'Kamera', 'Link gambar'], horizontal=True)
        data = None
        if source == 'Unggah file':
            up = st.file_uploader('Foto hutan (JPG, PNG, WEBP, maks 10 MB)', type=['jpg', 'jpeg', 'png', 'webp'])
            if up: data = (up.getvalue(), up.name)
        elif source == 'Kamera':
            shot = st.camera_input('Ambil foto')
            if shot: data = (shot.getvalue(), 'kamera.jpg')
        else:
            url = st.text_input('Tempel link gambar (https://...)')
            if url:
                try:
                    import requests
                    resp = requests.get(url, timeout=15, headers={'User-Agent': 'ForestWatch/1.0'})
                    resp.raise_for_status()
                    if len(resp.content) > 10 * 1024 * 1024: raise ValueError('Ukuran gambar melebihi 10 MB.')
                    data = (resp.content, url.split('/')[-1][:60] or 'gambar')
                except Exception as exc:
                    st.error(f'Gambar tidak bisa diambil: {exc}')
        threshold = st.slider('Ambang keyakinan', 0.0, 1.0, float(meta['confidence_threshold']), 0.05,
                              help='Di bawah nilai ini, hasil ditandai RAGU dan perlu dicek manusia.')
    with right:
        st.subheader('2. Hasil')
        if not data:
            st.markdown('<div class="card"><div class="k">Menunggu foto</div>'
                        '<p class="note">Pilih foto di sebelah kiri untuk memulai. Coba foto hutan hijau, '
                        'kebakaran, atau kabut asap.</p></div>', unsafe_allow_html=True)
        else:
            try:
                raw, name = data
                image = Image.open(BytesIO(raw))
                if image.width * image.height > 20_000_000: raise ValueError('Resolusi gambar terlalu besar.')
                image.load()
                image = image.convert('RGB')
                with st.spinner('Menganalisis foto...'):
                    if use_cnn:
                        model = load_model(str(model_path), model_path.stat().st_mtime_ns)
                        label, conf, scores = predict(model, image)
                    else:
                        from zero_shot import classify
                        label, conf, scores = classify(load_zero_shot(), image, list(CLASSES))
                css, icon = CLASS_STYLE[label]
                st.markdown(f'<div class="result {css}"><div class="lbl">Prediksi</div>'
                            f'<div class="cls">{icon} {label}</div><div class="lbl">Keyakinan {conf:.1%}</div></div>',
                            unsafe_allow_html=True)
                if conf < threshold: st.warning('RAGU — keyakinan di bawah ambang, perlu pemeriksaan manusia.')
                elif label == 'Aman': st.info('Tidak terlihat api atau asap. Ini tidak menjamin kondisi nyata aman.')
                else: st.error('Terindikasi bahaya pada foto. Perlu verifikasi petugas.')
                for cname, score in sorted(zip(CLASSES, scores), key=lambda x: -x[1]):
                    st.progress(float(score), text=f'{CLASS_STYLE[cname][1]} {cname}: {score:.1%}')
                st.image(image, caption=name, width='stretch')
            except (UnidentifiedImageError, OSError):
                st.error('File bukan gambar yang valid.')
            except Exception as exc:
                st.error(f'Prediksi tidak dapat dijalankan: {exc}')
    st.caption(('Model: CNN hasil training proyek. ' if use_cnn else
                'Model: CLIP ViT-B/32 zero-shot (pretrained OpenAI), dipakai karena checkpoint CNN belum tersedia; '
                'hasilnya bukan performa CNN di laporan. ') + 'Skor adalah keyakinan model, bukan probabilitas risiko yang terkalibrasi.')

elif page == '📊 Ringkasan':
    a, b, c, d = st.columns(4)
    card(a, 'Jumlah citra', f"{dist.total.sum():,}")
    card(b, 'Epoch aktual', f"{len(hist)}/{meta['max_epochs']}")
    card(c, 'Val accuracy', f"{meta['best_epoch_val_accuracy']:.2%}")
    card(d, 'Val loss terbaik', f"{meta['best_val_loss']:.4f}")
    st.write('')
    l, r = st.columns([3, 2], gap='large')
    with l:
        st.subheader('Perkembangan akurasi')
        st.line_chart(hist.set_index('epoch')[['accuracy', 'val_accuracy']] * 100, y_label='Akurasi (%)',
                      x_label='Epoch', color=['#087E8B', '#f97316'])
        st.caption('Dari log pelatihan notebook; bukan akurasi test.')
    with r:
        st.subheader('Distribusi citra')
        st.bar_chart(dist.set_index('kelas')[['train', 'validation', 'test']], stack=True,
                     color=['#0b3d2e', '#087E8B', '#f4a259'])
    if not metrics_path.is_file(): st.info('Evaluasi test belum disimpan dalam notebook sumber.')

elif page == '🗂️ Dataset':
    st.subheader('Dataset dan pembagian data')
    st.dataframe(dist, hide_index=True, width='stretch')
    st.bar_chart(dist.set_index('kelas')[['train', 'validation', 'test']], stack=True,
                 color=['#0b3d2e', '#087E8B', '#f4a259'])
    st.write('Split stratified 70:15:15; ukuran citra RGB 150 × 150; seed 42.')
    for source in meta['dataset_sources']:
        st.write(f"**{source['class']}** — {source['id']}")
    st.caption('Audit duplikasi dan overlap antarsplit belum dibuktikan.')
    st.download_button('Unduh distribusi CSV', (ROOT/'dataset/distribusi.csv').read_bytes(), 'distribusi.csv', 'text/csv')

elif page == '📈 Training':
    a, b, c = st.columns(3)
    card(a, 'Best epoch', meta['best_epoch'])
    card(b, 'Durasi epoch total', f"{meta['total_epoch_seconds']/3600:.2f} jam")
    card(c, 'Parameter', f"{meta['parameters']:,}")
    st.write('')
    t1, t2, t3 = st.tabs(['Akurasi', 'Loss', 'Learning rate'])
    h = hist.set_index('epoch')
    with t1: st.line_chart(h[['accuracy', 'val_accuracy']] * 100, y_label='Akurasi (%)', x_label='Epoch', color=['#087E8B', '#f97316'])
    with t2: st.line_chart(h[['loss', 'val_loss']], y_label='Loss', x_label='Epoch', color=['#087E8B', '#f97316'])
    with t3: st.line_chart(h[['learning_rate']], y_label='Learning rate', x_label='Epoch', color=['#087E8B'])
    st.write('EarlyStopping: patience 7, monitor val_loss. Checkpoint dipilih dari epoch 16, bukan epoch terakhir.')
    with st.expander('Grafik statis dan tabel riwayat'):
        for name in ['accuracy', 'loss', 'learning_rate']:
            p = ROOT/'hasil/grafik'/f'{name}.png'
            if p.exists(): st.image(str(p), width='stretch')
        st.dataframe(hist, hide_index=True, width='stretch')
        st.download_button('Unduh riwayat CSV', (ROOT/'hasil/training_history.csv').read_bytes(), 'training_history.csv', 'text/csv')

else:
    st.subheader('Evaluasi data testing')
    if not metrics_path.is_file():
        st.warning('Hasil test belum tersedia. Jalankan scripts/ekspor_runtime.py pada runtime asli yang memiliki model dan data test.')
        st.write(f"Jumlah citra test yang tercatat: **{dist.test.sum():,}**.")
        st.stop()
    e = json.loads(metrics_path.read_text(encoding='utf-8'))
    a, b, c = st.columns(3)
    card(a, 'Test accuracy', f"{e['accuracy']:.2%}")
    card(b, 'Macro F1', f"{e['macro_f1']:.2%}")
    card(c, 'ROC-AUC macro OvR', f"{e['roc_auc_macro']:.4f}")
    st.subheader('Confusion matrix')
    cm = pd.DataFrame(e['confusion_matrix'], index=CLASSES, columns=CLASSES)
    st.caption('Baris = aktual; kolom = prediksi')
    st.dataframe(cm.style.background_gradient(cmap='Blues'))
    st.subheader('Metrik per kelas')
    st.dataframe(pd.DataFrame(e['per_class']), hide_index=True)
    for name in ['confusion_matrix', 'roc_pr', 'confidence', 'prediksi_sampel', 'prediksi_salah']:
        p = ROOT/'hasil/grafik'/f'{name}.png'
        if p.exists(): st.image(str(p), width='stretch')
    p = ROOT/'hasil/prediksi_test.csv'
    if p.exists():
        df = pd.read_csv(p)
        st.dataframe(df, hide_index=True)
        st.download_button('Unduh prediksi test', p.read_bytes(), p.name, 'text/csv')
