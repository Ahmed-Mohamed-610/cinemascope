import json
from recommender import load_data, evaluate
m,r,_=load_data(); print(json.dumps(evaluate(r,m.movieId.to_numpy()),indent=2))
