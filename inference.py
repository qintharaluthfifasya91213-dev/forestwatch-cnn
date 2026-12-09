import numpy as np
from PIL import Image, ImageOps

CLASSES = ('Aman', 'Terbakar/Api', 'Asap')


def prepare_image(image):
    image = ImageOps.exif_transpose(image).convert('RGB')
    resized = image.resize((150, 150), Image.Resampling.BILINEAR)
    return np.asarray(resized, dtype=np.float32)[None, ...]


def predict(model, image):
    scores = np.asarray(model(prepare_image(image), training=False))[0]
    if scores.shape != (3,) or not np.isfinite(scores).all() or (scores < 0).any() or not np.isclose(scores.sum(), 1, atol=1e-3):
        raise ValueError('Output model tidak cocok dengan tiga kelas Softmax.')
    idx = int(scores.argmax())
    return CLASSES[idx], float(scores[idx]), scores
