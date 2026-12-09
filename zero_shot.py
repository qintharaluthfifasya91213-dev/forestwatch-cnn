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

# Beberapa deskripsi per kelas; skor tiap kelas = jumlah skor deskripsinya.
PROMPTS = {
    'Aman': [
        'a photo of a green healthy forest',
        'a photo of trees and nature with clear sky',
        'a photo of a forest landscape without fire or smoke',
    ],
    'Terbakar/Api': [
        'a photo of a forest fire with flames',
        'a photo of burning trees and fire',
        'a photo of a wildfire with orange flames',
    ],
    'Asap': [
        'a photo of thick smoke over a forest',
        'a photo of smoke rising from the trees',
        'a photo of hazy sky full of smoke',
    ],
}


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
    return classes[idx], float(scores[idx]), scores
