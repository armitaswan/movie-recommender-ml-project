import unittest
import pandas as pd
from src.research import paired_intervals

class PairedResearchTests(unittest.TestCase):
    def test_constant_paired_difference_and_empty_cohort(self):
        rows=[]
        for user in (1,2,3):
            for method,value in (("knn",.5),("popular",.25),("hybrid",.375)):
                rows.append(dict(userId=user, method=method, ndcg=value, k=10, segment="warm"))
        frame=pd.DataFrame(rows)
        first=paired_intervals(frame,repeats=20)
        self.assertEqual(first,paired_intervals(frame,repeats=20))
        self.assertEqual(len(first),6)
        pair=next(r for r in first if r["cohort"]=="all" and r["comparison"]=="knn - popular")
        self.assertEqual(pair["users"],3)
        for key in ("mean_delta","ci95_low","ci95_high"):
            self.assertAlmostEqual(pair[key],.25)
        self.assertFalse(any("userId" in r for r in first))
