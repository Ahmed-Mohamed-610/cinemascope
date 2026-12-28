from pathlib import Path
from recommender import load_data,evaluate,IS_SYNTHETIC
from evidence import render_evidence
m,r,_=load_data();Path('CinemaScope_Validation.png').write_bytes(render_evidence(evaluate(r,m.movieId.to_numpy()),synthetic=IS_SYNTHETIC))
