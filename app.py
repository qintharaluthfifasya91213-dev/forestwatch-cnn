from pathlib import Path
import json
import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError
from inference import CLASSES, predict

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title='ForestWatch CNN', page_icon='🌲', layout='wide')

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

meta, hist, dist = read_base()
model_path = ROOT / 'model/model_cnn_kebakaran_terbaik.keras'
metrics_path = ROOT / 'hasil/evaluasi.json'
with st.sidebar:
    st.title('ForestWatch CNN')
    st.caption('Klasifikasi citra kebakaran hutan')
    page = st.radio('Navigasi', ['Ringkasan', 'Dataset', 'Training', 'Evaluasi test', 'Prediksi gambar'])
    st.divider()
    st.write('**Status artefak**')
    st.write('Checkpoint: ' + ('tersedia' if model_path.is_file() else 'belum tersedia'))
    st.write('Evaluasi test: ' + ('tersedia' if metrics_path.is_file() else 'belum tersedia'))
    st.caption('Prototipe penelitian, bukan sistem peringatan darurat.')

if page == 'Ringkasan':
    st.title('Pemantauan kebakaran hutan berbasis CNN')
    st.caption('Eksperimen aktual • 23 epoch • tiga kelas citra')
    a,b,c,d = st.columns(4)
    a.metric('Jumlah citra', f"{dist.total.sum():,}")
    b.metric('Epoch aktual', f"{len(hist)}/{meta['max_epochs']}")
    c.metric('Val accuracy checkpoint', f"{meta['best_epoch_val_accuracy']:.2%}")
    d.metric('Val loss terbaik', f"{meta['best_val_loss']:.4f}")
    st.subheader('Perkembangan model')
    st.line_chart(hist.set_index('epoch')[['accuracy','val_accuracy']]*100, y_label='Akurasi (%)', x_label='Epoch')
    st.caption('Angka berasal dari log pelatihan notebook; bukan akurasi test.')
    st.subheader('Distribusi citra')
    st.bar_chart(dist.set_index('kelas')[['train','validation','test']], stack=True)
    if not metrics_path.is_file(): st.info('Evaluasi test belum disimpan dalam notebook sumber.')
elif page == 'Dataset':
    st.title('Dataset dan pembagian data')
    st.dataframe(dist, hide_index=True, use_container_width=True)
    st.bar_chart(dist.set_index('kelas')[['train','validation','test']], stack=True)
    st.write('Split stratified 70:15:15; ukuran citra RGB 150 × 150; seed 42.')
    for source in meta['dataset_sources']:
        st.write(f"**{source['class']}** — {source['id']}")
    st.caption('Jumlah citra berasal dari notebook; gambar penuh tidak tertanam. Audit duplikasi dan overlap antarsplit belum dibuktikan.')
    st.download_button('Unduh distribusi CSV', (ROOT/'dataset/distribusi.csv').read_bytes(), 'distribusi.csv', 'text/csv')
elif page == 'Training':
    st.title('Analisis pelatihan CNN')
    a,b,c=st.columns(3)
    a.metric('Best epoch',meta['best_epoch'])
    b.metric('Durasi epoch total',f"{meta['total_epoch_seconds']/3600:.2f} jam")
    c.metric('Parameter',f"{meta['parameters']:,}")
    for name,title in [('accuracy','Kurva akurasi'),('loss','Kurva loss'),('learning_rate','Learning rate')]:
        st.subheader(title)
        st.image(str(ROOT/'hasil/grafik'/f'{name}.png'),use_container_width=True)
    st.write('EarlyStopping: patience 7, monitor val_loss. Checkpoint dipilih dari epoch 16, bukan epoch terakhir.')
    st.dataframe(hist, hide_index=True, use_container_width=True)
    st.download_button('Unduh riwayat CSV',(ROOT/'hasil/training_history.csv').read_bytes(),'training_history.csv','text/csv')
elif page == 'Evaluasi test':
    st.title('Evaluasi data testing')
    if not metrics_path.is_file():
        st.warning('Hasil test belum tersedia. Jalankan scripts/ekspor_runtime.py pada runtime asli yang memiliki model dan data test.')
        st.write(f"Jumlah citra test yang tercatat: **{dist.test.sum():,}**.")
        st.stop()
    e=json.loads(metrics_path.read_text(encoding='utf-8'))
    a,b,c=st.columns(3)
    a.metric('Test accuracy',f"{e['accuracy']:.2%}")
    b.metric('Macro F1',f"{e['macro_f1']:.2%}")
    c.metric('ROC-AUC macro OVR',f"{e['roc_auc_macro']:.4f}")
    st.subheader('Confusion matrix')
    cm=pd.DataFrame(e['confusion_matrix'],index=CLASSES,columns=CLASSES)
    st.caption('Baris = aktual; kolom = prediksi')
    st.dataframe(cm.style.background_gradient(cmap='Blues'))
    st.subheader('Metrik per kelas')
    st.dataframe(pd.DataFrame(e['per_class']),hide_index=True)
    for name in ['confusion_matrix','roc_pr','confidence','prediksi_sampel','prediksi_salah']:
        p=ROOT/'hasil/grafik'/f'{name}.png'
        if p.exists(): st.image(str(p),use_container_width=True)
    p=ROOT/'hasil/prediksi_test.csv'
    if p.exists():
        df=pd.read_csv(p)
        st.dataframe(df,hide_index=True)
        st.download_button('Unduh prediksi test',p.read_bytes(),p.name,'text/csv')
else:
    st.title('Prediksi gambar baru')
    if not model_path.is_file():
        st.warning('Checkpoint asli belum tersedia. Tambahkan model/model_cnn_kebakaran_terbaik.keras dari runtime training, lalu deploy ulang.')
        st.stop()
    upload=st.file_uploader('Unggah citra hutan (JPG, PNG, WEBP)',type=['jpg','jpeg','png','webp'])
    threshold=st.slider('Ambang keyakinan',0.0,1.0,float(meta['confidence_threshold']),0.05)
    if upload:
        try:
            if upload.size>10*1024*1024: raise ValueError('Ukuran gambar maksimum 10 MB.')
            image=Image.open(upload)
            if image.width*image.height>20_000_000: raise ValueError('Resolusi gambar terlalu besar.')
            image.load()
            model=load_model(str(model_path),model_path.stat().st_mtime_ns)
            label,confidence,scores=predict(model,image)
            a,b=st.columns(2)
            with a: st.image(image,caption=upload.name,use_container_width=True)
            with b:
                st.metric('Prediksi',label)
                st.metric('Confidence',f'{confidence:.2%}')
                if confidence<threshold: st.warning('RAGU — perlu pemeriksaan manusia.')
                elif label=='Aman': st.info('Model memprediksi Aman; ini tidak menjamin kondisi nyata aman.')
                else: st.warning('Indikasi bahaya pada citra; perlu verifikasi manusia.')
                for name,score in zip(CLASSES,scores): st.progress(float(score),text=f'{name}: {score:.2%}')
            st.caption('Confidence adalah skor Softmax, bukan probabilitas risiko yang terkalibrasi. Model hanya mengklasifikasikan citra.')
        except (Exception, UnidentifiedImageError) as exc:
            st.error(f'Prediksi tidak dapat dijalankan: {exc}')
