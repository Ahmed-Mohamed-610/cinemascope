"""Hybrid movie recommendation engine; all joins use stable movie IDs."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import os
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parent
# External official data is not redistributed; synthetic fixture supports offline demo.
def data_directory():
    explicit=os.environ.get('CINEMASCOPE_DATA_DIR')
    if explicit: return Path(explicit).expanduser().resolve()
    local=ROOT/'data'
    return local if all((local/f).is_file() for f in ('movies.csv','ratings.csv','tags.csv')) else ROOT/'demo_data'
DATA=data_directory()
IS_SYNTHETIC=DATA == ROOT/'demo_data' 
RATING_MIN, RATING_MAX = 0.5, 5.0


def load_data(directory: Path = DATA):
    movies = pd.read_csv(directory / 'movies.csv')
    ratings = pd.read_csv(directory / 'ratings.csv')
    tags = pd.read_csv(directory / 'tags.csv')
    for name, frame, columns in [('movies', movies, ['movieId','title','genres']),
                                  ('ratings', ratings, ['userId','movieId','rating','timestamp']),
                                  ('tags', tags, ['movieId','tag'])]:
        missing = set(columns) - set(frame.columns)
        if missing:
            raise ValueError(f'{name}.csv missing columns: {sorted(missing)}')
    # Treat malformed external identifiers/ratings as missing rather than silently
    # truncating fractional IDs to integers when the model builds its index.
    for frame, columns in [(movies, ['movieId']), (ratings, ['userId', 'movieId']), (tags, ['movieId'])]:
        for col in columns:
            parsed = pd.to_numeric(frame[col], errors='coerce')
            frame[col] = parsed.where(np.isfinite(parsed) & (parsed == np.floor(parsed)) & (parsed > 0) & (parsed < 2**53))
        frame.dropna(subset=columns, inplace=True)
        for col in columns:
            frame[col] = frame[col].astype('int64')
    for col in ['rating', 'timestamp']:
        parsed = pd.to_numeric(ratings[col], errors='coerce')
        ratings[col] = parsed.where(np.isfinite(parsed))
    movies = movies.dropna(subset=['movieId','title']).drop_duplicates('movieId').copy()
    movies['title'] = movies['title'].astype(str).str.strip()
    movies = movies[movies['title'] != '']
    movies['genres'] = movies['genres'].fillna('(no genres listed)').astype(str).str.strip().replace('', '(no genres listed)')
    movies = movies.sort_values('movieId').reset_index(drop=True)
    ratings = ratings.dropna(subset=['userId','movieId','rating','timestamp'])
    ratings = ratings[ratings['movieId'].isin(movies.movieId) & ratings.rating.between(RATING_MIN,RATING_MAX)]
    ratings = ratings.sort_values('timestamp').drop_duplicates(['userId','movieId'], keep='last').reset_index(drop=True)
    if movies.empty or ratings.empty:
        raise ValueError('Movie and rating datasets must both contain valid records.')
    tags = tags[tags['movieId'].isin(movies.movieId)].dropna(subset=['tag']).copy()
    tags['tag'] = tags['tag'].astype(str)
    return movies, ratings, tags


def temporal_holdout(ratings: pd.DataFrame, fraction: float = .2):
    """Reserve each user's latest ~20%; never test their earlier ratings."""
    if not 0 < fraction < 1:
        raise ValueError('fraction must be between 0 and 1')
    ordered = ratings.sort_values(['userId','timestamp','movieId']).copy()
    sizes = ordered.groupby('userId').movieId.transform('size')
    test_counts = np.minimum(np.ceil(sizes*fraction).astype(int), sizes-1)
    test_mask = ordered.groupby('userId').cumcount() >= (sizes-test_counts)
    return ordered.loc[~test_mask].copy(), ordered.loc[test_mask].copy()


@dataclass
class CollaborativeModel:
    """Regularized user/item biases + low-rank sparse rating residuals.

    This is a transparent SVD-style factorization implemented with sklearn,
    not the Surprise SGD model used in the original version.
    """
    movie_ids: np.ndarray
    user_ids: np.ndarray
    mean: float
    movie_bias: np.ndarray
    user_bias: np.ndarray
    user_factors: np.ndarray
    movie_factors: np.ndarray
    counts: np.ndarray
    movie_index: dict
    user_index: dict

    @classmethod
    def fit(cls, ratings, movie_ids, factors=24, reg=15.):
        movie_ids = np.asarray(movie_ids, dtype=int)
        user_ids = np.sort(ratings.userId.unique())
        mi = {int(m): i for i,m in enumerate(movie_ids)}
        ui = {int(u): i for i,u in enumerate(user_ids)}
        u = ratings.userId.map(ui).to_numpy(int)
        m = ratings.movieId.map(mi).to_numpy(int)
        r = ratings.rating.to_numpy(float)
        mean = float(r.mean()); resid = r-mean
        uc = np.bincount(u, minlength=len(user_ids)); mc = np.bincount(m,minlength=len(movie_ids))
        ub = np.zeros(len(user_ids)); mb = np.zeros(len(movie_ids))
        for _ in range(6):
            ub = np.bincount(u,weights=resid-mb[m],minlength=len(user_ids))/(uc+reg)
            mb = np.bincount(m,weights=resid-ub[u],minlength=len(movie_ids))/(mc+reg)
        z = csr_matrix((resid-ub[u]-mb[m],(u,m)),shape=(len(user_ids),len(movie_ids)))
        k = min(factors,len(user_ids)-1,len(movie_ids)-1)
        z.eliminate_zeros()
        if k >= 1 and z.nnz:
            svd = TruncatedSVD(n_components=k,n_iter=7,random_state=42)
            uf = svd.fit_transform(z); mf = svd.components_
        else:
            uf = np.zeros((len(user_ids),1)); mf = np.zeros((1,len(movie_ids)))
        return cls(movie_ids,user_ids,mean,mb,ub,uf,mf,mc,mi,ui)

    def all_predictions(self, user_id, latent=True):
        pred = self.mean + self.movie_bias.copy()
        idx = self.user_index.get(user_id)
        if idx is not None:
            pred += self.user_bias[idx]
            if latent:
                pred += self.user_factors[idx] @ self.movie_factors
        return np.clip(pred,RATING_MIN,RATING_MAX)

    def predict_pairs(self, users, movies, latent=True):
        users = np.asarray(users); movies = np.asarray(movies)
        uids = np.array([self.user_index.get(x,-1) for x in users]); mids=np.array([self.movie_index.get(x,-1) for x in movies])
        pred=np.full(len(users),self.mean)
        mk=mids>=0; uk=uids>=0
        pred[mk]+=self.movie_bias[mids[mk]]; pred[uk]+=self.user_bias[uids[uk]]
        warm=mk & uk
        if latent and warm.any():
            pred[warm]+=np.sum(self.user_factors[uids[warm]] * self.movie_factors[:,mids[warm]].T,axis=1)
        return np.clip(pred,RATING_MIN,RATING_MAX)


class Recommender:
    def __init__(self,movies,ratings,tags):
        self.movies=movies.reset_index(drop=True).copy()
        self.ratings=ratings
        self.movie_ids=self.movies.movieId.to_numpy(int)
        self.id_index={int(m):i for i,m in enumerate(self.movie_ids)}
        self.genre_sets=[set(x.split('|'))-{'(no genres listed)'} for x in self.movies.genres]
        genre_text=self.movies.genres.str.replace('|',' ',regex=False).replace('(no genres listed)','')
        tag_text=tags.groupby('movieId')['tag'].agg(' '.join)
        features=genre_text.str.cat(self.movies.movieId.map(tag_text).fillna(''),sep=' ')
        vectorizer = TfidfVectorizer(stop_words='english', max_features=5000, ngram_range=(1,2))
        try:
            self.content = vectorizer.fit_transform(features)
        except ValueError as exc:
            # A catalog without meaningful tags/genres still supports collaborative
            # ranking. Do not invent similarity scores for missing content.
            if 'empty vocabulary' not in str(exc):
                raise
            self.content = csr_matrix((len(self.movies), 1), dtype=float)
        self.cf=CollaborativeModel.fit(ratings,self.movie_ids)
        self.rated=ratings.groupby('userId')['movieId'].agg(set).to_dict()

    def recommend(self, seed_id:int, user_id:int|None, mode='Hybrid', alpha=.5, n=10, genre=None, unseen=True):
        if seed_id not in self.id_index: raise ValueError('Unknown seed movie ID.')
        if mode not in {'Hybrid','Content-based','Collaborative'}: raise ValueError('Unknown recommendation mode.')
        if not isinstance(n, (int, np.integer)) or isinstance(n, bool) or not 1 <= n <= 100:
            raise ValueError('Recommendation count must be an integer from 1 to 100.')
        if not isinstance(alpha, (int, float, np.number)) or not np.isfinite(alpha) or not 0 <= alpha <= 1:
            raise ValueError('Content weight must be finite and in [0, 1].')
        i=self.id_index[seed_id]
        # One sparse vector × sparse catalog, not a 9,742 × 9,742 dense matrix.
        content=(self.content @ self.content[i].T).toarray().ravel()
        content=np.clip(content,0.,1.)
        rating=self.cf.all_predictions(user_id)
        personal=(rating-RATING_MIN)/(RATING_MAX-RATING_MIN)
        score={'Hybrid':alpha*content+(1-alpha)*personal,'Content-based':content,'Collaborative':personal}[mode]
        eligible=np.ones(len(self.movie_ids),dtype=bool)
        eligible[i]=False
        if unseen and user_id in self.rated:
            eligible &= ~np.isin(self.movie_ids, list(self.rated[user_id]))
        if mode=='Collaborative': eligible &= self.cf.counts>0
        if genre: eligible &= np.array([genre in g for g in self.genre_sets])
        pos=np.flatnonzero(eligible)
        order=np.lexsort((self.movie_ids[pos],-self.cf.counts[pos],-score[pos]))
        pos=pos[order[:n]]
        out=self.movies.iloc[pos][['movieId','title','genres']].copy()
        out['score']=score[pos]; out['similarity']=content[pos]; out['estimated_rating']=rating[pos]
        out['ratings_count']=self.cf.counts[pos]
        out['shared_genres']=[', '.join(sorted(self.genre_sets[i] & self.genre_sets[j])) or 'No shared genre' for j in pos]
        return out.reset_index(drop=True)


def evaluate(ratings,movie_ids):
    train,test=temporal_holdout(ratings)
    if test.empty: raise ValueError('No holdout ratings are available for validation.')
    model=CollaborativeModel.fit(train,movie_ids)
    actual=test.rating.to_numpy(float)
    rows=[]
    for name,pred in [('Global mean',np.full(len(test),model.mean)),('Regularized biases',model.predict_pairs(test.userId,test.movieId,False)),('Bias + sparse SVD',model.predict_pairs(test.userId,test.movieId,True))]:
        e=actual-pred
        rows.append({'Model':name,'RMSE':float(np.sqrt(np.mean(e*e))),'MAE':float(np.mean(np.abs(e)))})
    unknown = int((~test.movieId.isin(train.movieId)).sum())
    return {'models':rows,'train_count':len(train),'test_count':len(test),'cold_items':unknown,'users':int(test.userId.nunique())}


def evaluate_ranking(ratings, movie_ids, k=10, relevance_threshold=4.0):
    """Offline warm-catalog top-K retrieval using held-out observed positives.

    This deliberately evaluates collaborative retrieval, not seeded hybrid ranking:
    no seed is chosen from test data, and unknown items are unjudged, not
    verified negatives. Only test positives rated >= threshold are relevant.
    """
    if not isinstance(k, (int, np.integer)) or isinstance(k, bool) or not 1 <= k <= 100:
        raise ValueError('k must be an integer between 1 and 100')
    if not RATING_MIN <= relevance_threshold <= RATING_MAX:
        raise ValueError('invalid relevance threshold')
    train, test = temporal_holdout(ratings)
    if test.empty:
        raise ValueError('No holdout ratings are available for validation.')
    model = CollaborativeModel.fit(train, movie_ids)
    rated = train.groupby('userId')['movieId'].agg(set).to_dict()
    warm_ids = set(model.movie_ids[model.counts > 0])
    positives = test[test.rating >= relevance_threshold]
    positives_by_user = positives.groupby('userId')['movieId'].agg(set).to_dict()
    score_lists = {'Regularized biases': [], 'Bias + sparse SVD': []}
    relevant_total = 0
    users_with_no_eligible_positive = 0
    cold_positives = 0
    for uid in test.userId.unique():
        known_positive = positives_by_user.get(uid, set())
        cold_positives += len(known_positive - warm_ids)
        relevant = (known_positive & warm_ids) - rated.get(uid, set())
        if not relevant:
            users_with_no_eligible_positive += 1
            continue
        relevant_total += len(relevant)
        eligible = np.flatnonzero((model.counts > 0) & ~np.isin(model.movie_ids, list(rated.get(uid, set()))))
        for name, latent in [('Regularized biases', False), ('Bias + sparse SVD', True)]:
            scores = model.all_predictions(uid, latent=latent)
            order = np.lexsort((model.movie_ids[eligible], -model.counts[eligible], -scores[eligible]))
            ranked = model.movie_ids[eligible[order[:k]]]
            hits = np.array([mid in relevant for mid in ranked], dtype=float)
            dcg = float(np.sum(hits / np.log2(np.arange(2, len(hits)+2))))
            idcg = float(np.sum(1 / np.log2(np.arange(2, min(k, len(relevant))+2))))
            score_lists[name].append((float(hits.sum()) / len(relevant), dcg / idcg, float(bool(hits.any()))))
    models = []
    for name, scores in score_lists.items():
        averages = np.mean(scores, axis=0) if scores else [None]*3
        models.append({'Model': name, 'Recall@K': None if not scores else float(averages[0]),
                       'NDCG@K': None if not scores else float(averages[1]),
                       'Hit rate@K': None if not scores else float(averages[2])})
    return {'k': k, 'relevance_threshold': relevance_threshold, 'warm_catalog': len(warm_ids),
            'evaluated_users': len(score_lists['Regularized biases']),
            'users_without_eligible_positive': users_with_no_eligible_positive,
            'eligible_positives': relevant_total, 'excluded_cold_positives': cold_positives,
            'models': models}


def recommendation_csv(frame):
    """Make spreadsheet export defensive against formula injection in CSV metadata."""
    safe = frame.copy()
    for field in ('title', 'genres', 'shared_genres'):
        if field in safe:
            safe[field] = safe[field].map(lambda value: "'" + value if isinstance(value, str) and
                                             value.lstrip().startswith(('=', '+', '-', '@')) else value)
    return safe.to_csv(index=False).encode('utf-8')
