import json
import os
from pathlib import Path
import re
import select
import subprocess
import sys
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

APP=[str(Path(sys.executable).parent/"tl-ml")] if os.environ.get("ML_INSTALLED") else [sys.executable,"-m","tl_ml.cli"]


class Integration(unittest.TestCase):
    def call(self,*args,code=0,raw=b""):
        p=subprocess.run([*APP,*args],input=raw,capture_output=True,timeout=120)
        self.assertEqual(p.returncode,code,(p.stdout,p.stderr))
        return json.loads(p.stdout)

    def test_01_deterministic(self):
        one=self.call("--grant","train","train")
        two=self.call("--grant","train","train")
        self.assertEqual(one,two)
        self.assertEqual(one["sizes"],{"train":72,"validation":24,"test":24})
        self.assertEqual(len(set(one["feature_partition_sha256"].values())),3)
        self.assertGreater(one["held_out"],.8)

    def test_02_all_estimators(self):
        for kind,metric in (("linear","mae"),("tree","accuracy"),("cluster","silhouette"),("neural","accuracy")):
            with self.subTest(kind=kind):
                result=self.call("--grant","train","--kind",kind,"train")
                self.assertEqual(result["metric"],metric)
                self.assertEqual(result["algorithm_provider"],"scikit-learn 1.8.0")
                if metric=="mae":
                    self.assertLess(result["held_out"],.001)
                else:
                    self.assertGreater(result["held_out"],.55)

    def test_03_leakage_and_scope(self):
        raw=json.dumps([{"x":[0,1],"y":i%2} for i in range(30)]).encode()
        self.assertEqual(self.call("--grant","train","--stdin","train",raw=raw,code=2)["error"],
                         "duplicate_features_across_splits")
        from tl_ml.cli import Rule,dataset,fixture,train
        from unittest.mock import patch
        from sklearn.preprocessing import StandardScaler
        fits=[]
        method=StandardScaler.fit
        def spy(self,x,*args,**kwargs):
            fits.append(len(x))
            return method(self,x,*args,**kwargs)
        with patch.object(StandardScaler,"fit",spy):
            train("logistic",dataset(fixture("logistic"),"logistic"),925,3,Rule(["train"]))
        self.assertEqual(fits,[72,72,72])

    def test_04_invalid_and_denied(self):
        self.assertEqual(self.call("train",code=2)["error"],"training_or_prediction_not_authorized")
        self.assertEqual(self.call("--grant","train","--stdin","train",raw=b" "*65537,code=2)["error"],
                         "invalid_dataset_or_input")
        self.assertEqual(self.call("--grant","train","predict","[[0.1,0.2]]",code=2)["error"],
                         "training_or_prediction_not_authorized")
        p=subprocess.run([*APP,"--trials","4","train"],capture_output=True,timeout=30)
        self.assertEqual(p.returncode,2)
        self.assertIn(b"choose 1 through 3",p.stderr)

    def test_05_cli_predict(self):
        r=self.call("--grant","train","--grant","predict","predict","[[0.1,0.1],[17,10]]")
        self.assertEqual(r["predictions"],[0.0,1.0])

    def test_06_real_loopback_api(self):
        p=subprocess.Popen([*APP,"--grant","train","--grant","predict","serve"],
                            stdout=subprocess.PIPE,stderr=subprocess.PIPE)
        try:
            readable,_,_=select.select([p.stdout],[],[],120)
            self.assertTrue(readable,"model server did not start")
            info=json.loads(p.stdout.readline())
            self.assertEqual(info["listening"],"127.0.0.1")
            target=f'http://127.0.0.1:{info["port"]}/predict'
            with urlopen(Request(target,data=b'{"x":[[0.1,0.1]]}',method="POST"),timeout=45) as r:
                self.assertEqual(json.load(r),{"predictions":[0.0]})
            with self.assertRaises(HTTPError) as raised:
                urlopen(Request(target,data=b'{"x":[[0.1]]}',method="POST"),timeout=5)
            self.assertEqual(raised.exception.code,400)
            raised.exception.close()
        finally:
            p.terminate(); p.communicate(timeout=20)


if __name__=="__main__":
    unittest.main(verbosity=2)
