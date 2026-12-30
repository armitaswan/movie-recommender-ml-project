import unittest
import numpy as np
import pandas as pd
from src.datasets import demo_dataset, names, normalize
from src.engine import Recommender, METHODS
from src.experiment import temporal_split, ranking_metrics, tune_alpha, evaluate

class RecommenderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.movies,cls.ratings=demo_dataset()
        cls.train,cls.val,cls.test=temporal_split(cls.ratings)
        cls.model=Recommender().fit(cls.movies,cls.train)
    def test_global_temporal_split(self):
        self.assertLess(self.train.timestamp.max(),self.val.timestamp.min())
        self.assertLess(self.val.timestamp.max(),self.test.timestamp.min())
        self.assertEqual(len(self.train)+len(self.val)+len(self.test),len(self.ratings))
    def test_no_heldout_rows_in_model(self):
        train=set(zip(self.model.train.userId,self.model.train.movieId))
        held=set(zip(self.test.userId,self.test.movieId))
        self.assertFalse(train&held)
    def test_metadata_parsing(self):
        self.assertEqual(names("[{'name': 'Science Fiction'}]"),["Science Fiction"])
        self.assertEqual(names(np.array(["Drama","Comedy"])),["Drama","Comedy"])
    def test_known_user_excludes_history(self):
        user=1
        seen=set(self.model.history(user))
        for method in METHODS:
            result=self.model.recommend(user,k=8,method=method)
            ids=[r["movieId"] for r in result]
            self.assertFalse(seen&set(ids),method)
            self.assertEqual(len(ids),len(set(ids)),method)
            self.assertLessEqual(len(ids),8)
    def test_favorite_excluded_and_explanation(self):
        result=self.model.recommend(favorites=[1],k=5,method="hybrid",alpha=0)
        self.assertEqual(len(result),5)
        self.assertNotIn(1,[x["movieId"] for x in result])
        self.assertTrue(any("Science Fiction" in x["reason"] for x in result))
        self.assertTrue(all(0<=s<=1 for x in result for s in x["signals"].values()))
    def test_cold_start(self):
        # no favorite and unknown user should fall back to the popularity ordering
        p=self.model.recommend(k=5,method="popular")
        h=self.model.recommend(user_id=999,k=5,method="hybrid")
        self.assertEqual([x["movieId"] for x in p],[x["movieId"] for x in h])
    def test_reproducibility(self):
        other=Recommender().fit(self.movies,self.train)
        self.assertEqual([x["movieId"] for x in self.model.recommend(8)],
                         [x["movieId"] for x in other.recommend(8)])
    def test_metrics_multi_relevant(self):
        m=ranking_metrics([2,1,3],{1,3},3)
        self.assertAlmostEqual(m["precision"],2/3)
        self.assertAlmostEqual(m["recall"],1)
        self.assertAlmostEqual(m["map"],(1/2+2/3)/2)
        self.assertGreater(m["ndcg"],0)
        self.assertLess(m["ndcg"],1)
    def test_alpha_selection_and_evaluation(self):
        a,grid=tune_alpha(self.model,self.val,k=5)
        self.assertIn(a,[0,.25,.5,.75,1])
        self.assertEqual(len(grid),5)
        frame,summary,segments=evaluate(self.model,self.test,(5,),a,bootstrap=10)
        self.assertEqual(set(frame.method),set(METHODS))
        self.assertTrue(frame.ndcg.between(0,1).all())
        self.assertEqual(len(summary[summary.metric=="coverage"]),5)
    def test_invalid_method(self):
        with self.assertRaises(ValueError):
            self.model.recommend(method="invalid")

if __name__=="__main__":
    unittest.main()
