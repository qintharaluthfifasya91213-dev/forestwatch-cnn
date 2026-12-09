import unittest
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from inference import prepare_image,predict

class TestProject(unittest.TestCase):
    def test_history(self):
        h=pd.read_csv(ROOT/'hasil/training_history.csv')
        self.assertEqual(h.epoch.tolist(),list(range(1,24)))
        self.assertEqual(int(h.loc[h.val_loss.idxmin(),'epoch']),16)
        self.assertAlmostEqual(h.val_loss.min(),.0736)
        self.assertEqual(h.duration_seconds.sum(),8331)
    def test_dataset(self):
        d=pd.read_csv(ROOT/'dataset/distribusi.csv')
        self.assertEqual(d[['train','validation','test','total']].sum().tolist(),[9068,1943,1944,12955])
    def test_preprocess(self):
        im=Image.new('RGB',(20,40),(255,100,0))
        x=prepare_image(im)
        self.assertEqual(x.shape,(1,150,150,3))
        self.assertEqual(x.dtype,np.float32)
        self.assertEqual(float(x.max()),255)
    def test_prediction_interface(self):
        def dummy(x,training=False): return np.array([[.1,.8,.1]])
        name,score,_=predict(dummy,Image.new('RGB',(10,10)))
        self.assertEqual(name,'Terbakar/Api')
        self.assertAlmostEqual(score,.8)
if __name__=='__main__': unittest.main()
