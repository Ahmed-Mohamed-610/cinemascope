import unittest
from streamlit.testing.v1 import AppTest
from recommender import load_data

class StreamlitTests(unittest.TestCase):
    def test_real_app_interactions(self):
        app=AppTest.from_file('../app.py',default_timeout=60).run();self.assertFalse(app.exception)
        m,r,_=load_data();self.assertEqual([x.value for x in app.metric][:3],[f'{len(m):,} films',f'{len(r):,}',f'{r.userId.nunique():,}'])
        app.radio[0].set_value('Collaborative').run();self.assertFalse(app.exception)
        app.selectbox[2].set_value('Horror').run();self.assertFalse(app.exception)
        app.selectbox[1].set_value('new').run();self.assertFalse(app.exception)
        self.assertTrue(any('No viewer history' in el.value for el in app.info))
        app.button[0].click().run();self.assertFalse(app.exception)
        self.assertEqual(len(app.dataframe[-1].value),3)
if __name__=='__main__': unittest.main()
