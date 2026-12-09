from pathlib import Path
from io import BytesIO
import json
import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError
from inference import CLASSES, predict

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title='ForestWatch AI', page_icon='🔥', layout='wide')

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&display=swap');
html, body, [class*="css"] {font-family: 'Inter', sans-serif;}
.stApp {background: radial-gradient(1200px 600px at 10% -10%, #3a1406 0%, #0a0a0c 45%) fixed, #0a0a0c;}
.block-container {padding-top: 1.4rem; max-width: 1200px;}
div[data-testid="stSidebar"] {background: #0f1115; border-right: 1px solid #1f232b;}
h1, h2, h3 {color: #f5f5f5 !important;}
.hero {position: relative; overflow: hidden; border-radius: 24px; padding: 2.4rem 2.4rem 2.1rem;
  margin-bottom: 1.6rem; border: 1px solid #3b1d10;
  background: linear-gradient(135deg, #1a0b05 0%, #2b0f04 40%, #7c2d12 75%, #f97316 130%);
  box-shadow: 0 0 60px rgba(249,115,22,.25), inset 0 0 80px rgba(0,0,0,.5);}
.hero:after {content: ''; position: absolute; inset: 0;
  background: radial-gradient(500px 200px at 85% 110%, rgba(251,191,36,.35), transparent 70%);
  animation: glow 4s ease-in-out infinite alternate; pointer-events: none;}
@keyframes glow {from {opacity: .45;} to {opacity: 1;}}
.hero h1 {font-size: 2.6rem; font-weight: 800; margin: 0 0 .5rem 0; line-height: 1.1;
  background: linear-gradient(90deg, #fff 0%, #fed7aa 60%, #fb923c 100%);
  -webkit-background-clip: text; -webkit-text-fill-color: transparent;}
.hero p {color: #fde3cf; font-size: 1.05rem; margin: 0; max-width: 680px;}
.pill {display: inline-block; background: rgba(0,0,0,.35); border: 1px solid rgba(251,146,60,.45);
  color: #fdba74; padding: .22rem .8rem; border-radius: 999px; font-size: .78rem; margin: 0 .4rem .9rem 0;}
.card {background: rgba(23,25,31,.85); border: 1px solid #262a33; border-radius: 18px;
  padding: 1.1rem 1.25rem; height: 100%; backdrop-filter: blur(6px);}
.card .k {font-size: .75rem; color: #9aa4b2; text-transform: uppercase; letter-spacing: .08em;}
.card .v {font-size: 1.9rem; font-weight: 800; color: #fafafa; margin-top: .25rem;}
.card .v.hot {color: #fb923c;}
.note {font-size: .9rem; color: #9aa4b2; margin: .4rem 0 0 0;}
.result {border-radius: 20px; padding: 1.4rem 1.5rem; color: #fff; margin-bottom: .9rem;
  border: 1px solid rgba(255,255,255,.08);}
.result .lbl {font-size: .8rem; opacity: .85; text-transform: uppercase; letter-spacing: .08em;}
.result .cls {font-size: 2.2rem; font-weight: 800; margin: .2rem 0;}
.r-aman {background: linear-gradient(135deg,#052e16,#15803d); box-shadow: 0 0 40px rgba(34,197,94,.25);}
.r-api {background: linear-gradient(135deg,#450a0a,#dc2626 60%,#f97316); box-shadow: 0 0 50px rgba(249,115,22,.45);}
.r-asap {background: linear-gradient(135deg,#111827,#4b5563); box-shadow: 0 0 40px rgba(148,163,184,.25);}
.meter {height: 14px; border-radius: 999px; background: #1f232b; overflow: hidden; margin: .35rem 0 1rem;}
.meter > div {height: 100%; border-radius: 999px;
  background: linear-gradient(90deg, #22c55e 0%, #eab308 45%, #f97316 70%, #dc2626 100%);}
.bar {display: flex; align-items: center; gap: .6rem; margin: .35rem 0;}
.bar .n {width: 130px; color: #e5e7eb; font-size: .9rem;}
.bar .t {flex: 1; height: 10px; background: #1f232b; border-radius: 999px; overflow: hidden;}
.bar .t > div {height: 100%; border-radius: 999px;}
.bar .p {width: 56px; text-align: right; color: #cbd5e1; font-size: .85rem;}
</style>
""", unsafe_allow_html=True)

CLASS_STYLE = {'Aman': ('r-aman', '🌳', '#22c55e'), 'Terbakar/Api': ('r-api', '🔥', '#f97316'),
               'Asap': ('r-asap', '💨', '#94a3b8')}
CHART = ['#f97316', '#38bdf8']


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


def card(col, key, value, hot=False):
    col.markdown(f'<div class="card"><div class="k">{key}</div><div class="v{" hot" if hot else ""}">{value}</div></div>',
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
    st.markdown('## 🔥 ForestWatch AI')
    st.caption('Deteksi kebakaran hutan dari foto')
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
  <span class="pill">🔥 Api</span><span class="pill">💨 Asap</span><span class="pill">🌳 Aman</span>
  <span class="pill">{dist.total.sum():,} citra latih</span>
  <h1>Deteksi Kebakaran Hutan</h1>
  <p>Unggah foto hutan, ambil dari kamera, atau tempel link gambar. AI akan menilai apakah
  terlihat <b>api</b>, <b>asap</b>, atau kondisi <b>aman</b>.</p>
</div>
""", unsafe_allow_html=True)

if page == '🔍 Uji foto':
    left, right = st.columns([1, 1], gap='large')
    with left:
        st.subheader('1 · Pilih foto')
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
        if data:
            try:
                st.image(Image.open(BytesIO(data[0])), caption=data[1], width='stretch')
            except Exception:
                pass
    with right:
        st.subheader('2 · Hasil analisis')
        if not data:
            st.markdown('<div class="card"><div class="k">Menunggu foto</div>'
                        '<p class="note">Pilih foto di sebelah kiri. Coba foto hutan hijau, kebakaran, '
                        'atau kabut asap untuk membandingkan hasilnya.</p></div>', unsafe_allow_html=True)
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
                danger = float(sum(s for c, s in zip(CLASSES, scores) if c != 'Aman'))
                css, icon, _ = CLASS_STYLE[label]
                st.markdown(f'<div class="result {css}"><div class="lbl">Prediksi</div>'
                            f'<div class="cls">{icon} {label}</div><div class="lbl">Keyakinan {conf:.1%}</div></div>',
                            unsafe_allow_html=True)
                st.markdown(f'<div class="k" style="color:#9aa4b2;font-size:.8rem;letter-spacing:.08em">'
                            f'INDEKS BAHAYA (API + ASAP): <b style="color:#fb923c">{danger:.0%}</b></div>'
                            f'<div class="meter"><div style="width:{danger*100:.1f}%"></div></div>',
                            unsafe_allow_html=True)
                if label != 'Aman': st.error('⚠️ Terindikasi bahaya pada foto. Perlu verifikasi petugas.')
                elif conf < threshold: st.warning('RAGU — keyakinan di bawah ambang, perlu pemeriksaan manusia.')
                else: st.success('Tidak terlihat api atau asap. Ini tidak menjamin kondisi nyata aman.')
                bars = ''.join(
                    f'<div class="bar"><div class="n">{CLASS_STYLE[c][1]} {c}</div><div class="t">'
                    f'<div style="width:{s*100:.1f}%;background:{CLASS_STYLE[c][2]}"></div></div>'
                    f'<div class="p">{s:.1%}</div></div>'
                    for c, s in sorted(zip(CLASSES, scores), key=lambda x: -x[1]))
                st.markdown(bars, unsafe_allow_html=True)
            except (UnidentifiedImageError, OSError):
                st.error('File bukan gambar yang valid.')
            except Exception as exc:
                st.error(f'Prediksi tidak dapat dijalankan: {exc}')
    st.caption(('Model: CNN hasil training proyek. ' if use_cnn else
                'Model: CLIP ViT-B/32 zero-shot (pretrained OpenAI), dipakai karena checkpoint CNN belum tersedia; '
                'hasilnya bukan performa CNN di laporan. Jika skor Api + Asap ≥ 40%, foto tidak dinyatakan Aman. ')
               + 'Skor adalah keyakinan model, bukan probabilitas risiko yang terkalibrasi.')

elif page == '📊 Ringkasan':
    a, b, c, d = st.columns(4)
    card(a, 'Jumlah citra', f"{dist.total.sum():,}")
    card(b, 'Epoch aktual', f"{len(hist)}/{meta['max_epochs']}")
    card(c, 'Val accuracy', f"{meta['best_epoch_val_accuracy']:.2%}", hot=True)
    card(d, 'Val loss terbaik', f"{meta['best_val_loss']:.4f}")
    st.write('')
    l, r = st.columns([3, 2], gap='large')
    with l:
        st.subheader('Perkembangan akurasi')
        st.line_chart(hist.set_index('epoch')[['accuracy', 'val_accuracy']] * 100, y_label='Akurasi (%)',
                      x_label='Epoch', color=CHART)
        st.caption('Dari log pelatihan notebook; bukan akurasi test.')
    with r:
        st.subheader('Distribusi citra')
        st.bar_chart(dist.set_index('kelas')[['train', 'validation', 'test']], stack=True,
                     color=['#7c2d12', '#f97316', '#fdba74'])
    if not metrics_path.is_file(): st.info('Evaluasi test belum disimpan dalam notebook sumber.')

elif page == '🗂️ Dataset':
    st.subheader('Dataset dan pembagian data')
    st.dataframe(dist, hide_index=True, width='stretch')
    st.bar_chart(dist.set_index('kelas')[['train', 'validation', 'test']], stack=True,
                 color=['#7c2d12', '#f97316', '#fdba74'])
    st.write('Split stratified 70:15:15; ukuran citra RGB 150 × 150; seed 42.')
    for source in meta['dataset_sources']:
        st.write(f"**{source['class']}** — {source['id']}")
    st.caption('Audit duplikasi dan overlap antarsplit belum dibuktikan.')
    st.download_button('Unduh distribusi CSV', (ROOT/'dataset/distribusi.csv').read_bytes(), 'distribusi.csv', 'text/csv')

elif page == '📈 Training':
    a, b, c = st.columns(3)
    card(a, 'Best epoch', meta['best_epoch'], hot=True)
    card(b, 'Durasi epoch total', f"{meta['total_epoch_seconds']/3600:.2f} jam")
    card(c, 'Parameter', f"{meta['parameters']:,}")
    st.write('')
    t1, t2, t3 = st.tabs(['Akurasi', 'Loss', 'Learning rate'])
    h = hist.set_index('epoch')
    with t1: st.line_chart(h[['accuracy', 'val_accuracy']] * 100, y_label='Akurasi (%)', x_label='Epoch', color=CHART)
    with t2: st.line_chart(h[['loss', 'val_loss']], y_label='Loss', x_label='Epoch', color=CHART)
    with t3: st.line_chart(h[['learning_rate']], y_label='Learning rate', x_label='Epoch', color=['#f97316'])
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
    card(a, 'Test accuracy', f"{e['accuracy']:.2%}", hot=True)
    card(b, 'Macro F1', f"{e['macro_f1']:.2%}")
    card(c, 'ROC-AUC macro OvR', f"{e['roc_auc_macro']:.4f}")
    st.subheader('Confusion matrix')
    cm = pd.DataFrame(e['confusion_matrix'], index=CLASSES, columns=CLASSES)
    st.caption('Baris = aktual; kolom = prediksi')
    st.dataframe(cm.style.background_gradient(cmap='Oranges'))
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
