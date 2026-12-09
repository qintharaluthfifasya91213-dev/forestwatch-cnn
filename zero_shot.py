"""Klasifikasi zero-shot Aman / Api / Asap dengan model CLIP pretrained.

Dipakai selama checkpoint CNN asli (model/model_cnn_kebakaran_terbaik.keras)
belum tersedia. Ini BUKAN model CNN hasil training proyek.
"""
import os

# Paksa transformers memakai PyTorch walaupun TensorFlow/Keras 3 terpasang.
os.environ['USE_TF'] = '0'
os.environ['USE_TORCH'] = '1'

import numpy as np

MODEL_ID = 'openai/clip-vit-base-patch32'

# Deskripsi positif per kelas. Hindari kalimat negasi ("tanpa api"), karena
# CLIP justru menangkap kata "fire"/"smoke" di dalamnya.
PROMPTS = {
    'Aman': [
        'a photo of a lush green forest under a clear blue sky',
        'a photo of a calm sunny forest with bright green trees',
        'a photo of a peaceful green jungle on a clear day',
        'a photo of a green hillside covered with healthy trees',
    ],
    'Terbakar/Api': [
        'a photo of a forest fire with orange flames',
        'a photo of flames burning through pine trees',
        'a photo of a wildfire burning a hillside',
        'a photo of trees on fire with glowing embers',
    ],
    'Asap': [
        'a photo of thick smoke covering a forest',
        'a photo of a smoke plume rising from a wildfire',
        'a photo of a forest hidden in grey smoky haze',
        'a photo of dark smoke clouds over trees',
    ],
}

# Jika gabungan skor Api + Asap mencapai batas ini, hasil tidak boleh "Aman".
DANGER_THRESHOLD = 0.40


def load_classifier():
    from transformers import pipeline
    return pipeline('zero-shot-image-classification', model=MODEL_ID, device=-1, framework='pt')


def classify(classifier, image, classes):
    labels = [p for c in classes for p in PROMPTS[c]]
    results = classifier(image.convert('RGB'), candidate_labels=labels, hypothesis_template='{}')
    by_prompt = {r['label']: float(r['score']) for r in results}
    scores = np.array([sum(by_prompt.get(p, 0.0) for p in PROMPTS[c]) for c in classes], dtype=float)
    total = scores.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError('Model tidak menghasilkan skor yang valid.')
    scores = scores / total
    idx = int(scores.argmax())
    danger = [i for i, c in enumerate(classes) if c != 'Aman']
    if classes[idx] == 'Aman' and danger and scores[danger].sum() >= DANGER_THRESHOLD:
        idx = max(danger, key=lambda i: scores[i])
    return classes[idx], float(scores[idx]), scores


def danger_score(classes, scores):
    return float(sum(s for c, s in zip(classes, scores) if c != 'Aman'))
