import unittest
import numpy as np
import pandas as pd
from pathlib import Path
from tempfile import TemporaryDirectory
from recommender import IS_SYNTHETIC, load_data, Recommender, temporal_holdout, evaluate

class RecommenderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m,cls.r,cls.t=load_data(); cls.eng=Recommender(cls.m,cls.r,cls.t)
    def test_dataset_counts(self):
        self.assertGreaterEqual(len(self.m),48);self.assertGreaterEqual(len(self.r),288)
        if IS_SYNTHETIC:
            self.assertEqual(len(self.m),48);self.assertEqual(len(self.r),288)
    def test_all_modes_seed_exclusion_and_unseen(self):
        for mode in ['Hybrid','Content-based','Collaborative']:
            with self.subTest(mode=mode):
                result=self.eng.recommend(1,1,mode,n=10)
                ids=set(result.movieId)
                self.assertEqual(len(ids),10);self.assertNotIn(1,ids); self.assertFalse(ids & self.eng.rated[1]);self.assertTrue(result.score.between(0,1).all());self.assertTrue(result.estimated_rating.between(.5,5).all())
                self.assertTrue(np.all(np.diff(result.score)<=1e-12))
    def test_weight_endpoint(self):
        a=self.eng.recommend(1,1,'Hybrid',alpha=1); b=self.eng.recommend(1,1,'Content-based')
        self.assertEqual(list(a.movieId),list(b.movieId))
    def test_genre(self):
        a=self.eng.recommend(1,None,genre='Horror',n=5);self.assertTrue(all('Horror' in x.split('|') for x in a.genres))
    def test_empty(self):
        self.assertTrue(self.eng.recommend(1,None,genre='not a genre').empty)
    def test_cold_start(self):
        a=self.eng.recommend(1,None,'Collaborative'); self.assertEqual(len(a),10); self.assertTrue(a.estimated_rating.between(.5,5).all());self.assertTrue((a.ratings_count>0).all())
    def test_invalid(self):
        with self.assertRaises(ValueError): self.eng.recommend(-1,None)
        with self.assertRaises(ValueError): self.eng.recommend(1,None,alpha=2)
    def test_holdout(self):
        a,b=temporal_holdout(self.r);self.assertEqual(len(a)+len(b),len(self.r));self.assertTrue(set(zip(a.userId,a.movieId)).isdisjoint(zip(b.userId,b.movieId)))
        t=a.groupby('userId').timestamp.max();q=b.groupby('userId').timestamp.min();self.assertTrue((q>=t.reindex(q.index)).all())
    def test_malformed_csv_rows_are_filtered(self):
        with TemporaryDirectory() as temp:
            path=Path(temp)
            pd.DataFrame({'movieId':['1','2','2.5','bad'], 'title':['A','B','C','D'], 'genres':['Drama']*4}).to_csv(path/'movies.csv',index=False)
            pd.DataFrame({'userId':['1','1','bad','1'], 'movieId':['1','2','1','2.5'], 'rating':['4','bad','4','5'], 'timestamp':['10','11','12','13']}).to_csv(path/'ratings.csv',index=False)
            pd.DataFrame({'movieId':['1','999','bad'], 'tag':['quiet','not in catalog','invalid']}).to_csv(path/'tags.csv',index=False)
            movies,ratings,tags=load_data(path)
            self.assertEqual(list(movies.movieId), [1,2])
            self.assertEqual(list(ratings.movieId), [1])
            self.assertEqual(list(tags.movieId), [1])
    def test_empty_metadata_keeps_collaborative_mode(self):
        movies=self.m.copy()
        movies['genres']='(no genres listed)'
        engine=Recommender(movies,self.r,self.t.iloc[:0])
        recs=engine.recommend(1,1,'Collaborative',n=5)
        self.assertEqual(len(recs),5)
        self.assertTrue((recs.similarity==0).all())
    def test_evaluation(self):
        d=evaluate(self.r,self.m.movieId.to_numpy()); self.assertEqual(d['test_count']+d['train_count'],len(self.r));self.assertTrue(all(np.isfinite(x['MAE']) and np.isfinite(x['RMSE']) for x in d['models']))
if __name__=='__main__': unittest.main()
