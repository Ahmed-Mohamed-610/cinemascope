import json
from recommender import load_data, evaluate, evaluate_ranking, IS_SYNTHETIC
if __name__ == '__main__':
    m,r,_=load_data()
    result={'source': 'SYNTHETIC DEMO FIXTURE ONLY' if IS_SYNTHETIC else 'Locally configured authorized data', **evaluate(r,m.movieId.to_numpy())}
    result['ranking']=evaluate_ranking(r,m.movieId.to_numpy())
    print(json.dumps(result,indent=2,allow_nan=False))
