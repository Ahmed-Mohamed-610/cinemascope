"""CinemaScope, revised from Ahmed's Hybrid Movie Recommendation System."""
import html
import pandas as pd
import streamlit as st
from recommender import DATA, IS_SYNTHETIC, load_data, Recommender, evaluate, evaluate_ranking, recommendation_csv
from evidence import render_evidence

st.set_page_config(page_title='CinemaScope | Movie Intelligence',page_icon='🎬',layout='wide')
st.markdown('''<style>
.block-container{padding-top:2rem;max-width:1160px} [data-testid="stSidebar"]{border-right:1px solid #263349}
.hero{background:radial-gradient(circle at 88% 10%,#51412a 0,transparent 42%),linear-gradient(118deg,#19283e,#111b2c);padding:32px 34px;border:1px solid #3a4d67;border-radius:20px;margin-bottom:1.1em}.hero small{color:#e6bd74;font-size:12px;letter-spacing:.13em;font-weight:700}.hero h1{font-size:2.6rem;margin:4px 0 2px;font-weight:800;letter-spacing:-.055em}.hero p{max-width:710px;color:#b9cbe5;font-size:1rem;line-height:1.7;margin:0}.tag{background:#203044;border:1px solid #435871;border-radius:999px;padding:4px 10px;font-size:.75rem;display:inline-block;margin-right:4px;color:#d5e0f3}.rank{color:#e6bd74;letter-spacing:.15em;font-size:.8rem;font-weight:700}.title{font-size:1.15rem;font-weight:700;margin:.25em 0 .4em}.why{color:#afc2da;font-size:.84rem;line-height:1.4;margin:.25em 0 .6em}.score{color:#f5d69f;font-weight:700;font-size:.8rem}.subtle{font-size:.8rem;color:#a0afc5}.stButton>button{border-radius:12px;font-weight:700}
@media(max-width:600px){.hero{padding:22px}.hero h1{font-size:1.8rem}}
</style>''',unsafe_allow_html=True)

@st.cache_data(show_spinner=False)
def data():
    return load_data(DATA)

@st.cache_resource(show_spinner='Building the local movie models…')
def build():
    return Recommender(*data())

@st.cache_data(show_spinner='Evaluating the held-out ratings…')
def evaluation():
    m,r,_=data(); return evaluate(r,m.movieId.to_numpy())

@st.cache_data(show_spinner='Assessing top-10 retrieval…')
def ranking_evaluation():
    m,r,_=data(); return evaluate_ranking(r,m.movieId.to_numpy())

try:
    movies, ratings, tags = data()
    engine=build()
except (FileNotFoundError, ValueError, OSError) as exc:
    st.error(f'Unable to load the original movie dataset: {exc}'); st.stop()

st.markdown('''<div class="hero"><small>AHMED KHATER • RECOMMENDATION LAB</small><h1>CinemaScope</h1><p>Explore the overlap between films you like and ratings from similar viewers. A transparent, local hybrid recommender with configurable signals and a reproducible evaluation.</p></div>''',unsafe_allow_html=True)
if IS_SYNTHETIC:
    st.info('Synthetic demo data: fictional films and ratings. To use real data, download MovieLens latest-small from GroupLens and set CINEMASCOPE_DATA_DIR or place CSVs in data/.')
else:
    st.caption('Using the locally configured ratings data.')
a,b,c,d=st.columns(4)
a.metric('Catalog',f'{len(movies):,} films'); b.metric('Ratings',f'{len(ratings):,}');c.metric('Viewers',f'{ratings.userId.nunique():,}');d.metric('Signals','Content + SVD')
look,validation=st.tabs(['Discover movies','Model & validation'])
with st.sidebar:
    st.header('Personalize')
    mode=st.radio('Method',['Hybrid','Content-based','Collaborative'],index=0)
    alpha=st.slider('Content weight',0.0,1.0,0.55,.05,disabled=mode!='Hybrid',help='Remaining weight goes to the collaborative signal. Scores are not probabilities.')
    st.caption('Drag toward content to prioritize similarity, or toward collaborative filtering for viewer history.')
    n=st.slider('Number of results',5,20,10)
    all_genres=sorted({v for genre_set in engine.genre_sets for v in genre_set})
    genre=st.selectbox('Genre filter',['All genres']+all_genres)
    unseen=st.toggle('Hide previously rated films',value=True)
    st.divider()
    st.caption(('Synthetic demo CSV data' if IS_SYNTHETIC else 'Locally configured CSV data')+' • No external movie services or generated posters.')
with look:
    left,right=st.columns([2,1])
    ids=movies.movieId.to_list(); title=movies.set_index('movieId').title.to_dict()
    counts=movies.title.value_counts()
    def title_label(mid):
        t=title[mid]
        return t if counts[t]==1 else f'{t} · ID {mid}'
    with left:
        default=ids.index(1) if 1 in ids else 0
        seed=st.selectbox('Start with a movie',ids,index=default,format_func=title_label)
    with right:
        profile=st.selectbox('Dataset viewer profile',['new']+list(engine.cf.user_ids),index=1,format_func=lambda u: 'New viewer (no profile)' if u == 'new' else f'Viewer #{u}')
        uid=None if profile == 'new' else int(profile)
    try:
        result=engine.recommend(seed,uid,mode,alpha,n,None if genre=='All genres' else genre,unseen)
    except ValueError as exc:
        st.warning(str(exc)); st.stop()
    if uid is None and mode!='Content-based': st.info('No viewer history selected: collaborative estimates use the catalog mean and regularized movie biases.')
    st.subheader(f'Top picks for {title[seed]}')
    st.caption(f'{mode} • {len(result)} results • scores are relative ranking signals, not probabilities or certainty.')
    if result.empty:
        st.warning('No eligible films match these filters. Try another genre or turn off the rated-film filter.')
    else:
        for offset in range(0,len(result),3):
            slots=st.columns(3)
            for idx,(_,row) in enumerate(result.iloc[offset:offset+3].iterrows()):
                with slots[idx].container(border=True):
                    genres=''.join(f'<span class="tag">{html.escape(g)}</span>' for g in str(row.genres).split('|')[:3])
                    st.markdown(f'<div class="rank">RANK {offset+idx+1:02}</div><div class="title">{html.escape(row.title)}</div>{genres}<div class="why">Shared genres: {html.escape(row.shared_genres)} • {int(row.ratings_count)} ratings</div>',unsafe_allow_html=True)
                    st.markdown(f'<div class="score">Ranking score: {100*row.score:.1f}/100</div>',unsafe_allow_html=True)
                    st.progress(float(row.score))
                    st.caption(f'Content similarity {row.similarity:.3f}  ·  Estimated rating {row.estimated_rating:.2f} / 5')
        with st.expander('Compare all signals & export results'):
            out=result[['title','genres','score','similarity','estimated_rating','ratings_count']].rename(columns={'title':'Movie','genres':'Genres','score':'Ranking score','similarity':'Content similarity','estimated_rating':'Estimated rating','ratings_count':'Rating count'})
            st.dataframe(out,hide_index=True,width="stretch",column_config={'Ranking score':st.column_config.NumberColumn(format='%.3f'),'Content similarity':st.column_config.NumberColumn(format='%.3f'),'Estimated rating':st.column_config.NumberColumn(format='%.2f')})
            st.download_button('Download recommendation CSV',recommendation_csv(result),file_name='cinemascope_recommendations.csv',mime='text/csv')
with validation:
    st.subheader('Evidence, not an accuracy badge')
    st.write('A separate rating-prediction evaluation reserves each viewer’s latest ~20% of ratings. Training sees only that viewer’s earlier ratings. This is a per-viewer chronological split, not a global future-time simulation. The deployed recommender fits the complete ratings dataset after evaluation. Lower MAE and RMSE are better.')
    if st.button('Run held-out evaluation',type='primary'):
        st.session_state['show_eval']=True
    if st.session_state.get('show_eval'):
        ev=evaluation(); x,y,z=st.columns(3)
        x.metric('Train ratings',f"{ev['train_count']:,}"); y.metric('Held-out ratings',f"{ev['test_count']:,}"); z.metric('Cold-item ratings',f"{ev['cold_items']:,}")
        st.dataframe(pd.DataFrame(ev['models']),hide_index=True,column_config={'RMSE':st.column_config.NumberColumn(format='%.4f'),'MAE':st.column_config.NumberColumn(format='%.4f')},width="stretch")
        st.caption('Compares rating error only; not a test of recommendation precision, recall, or real user satisfaction. No holdout retuning.')
        figure=render_evidence(ev,synthetic=IS_SYNTHETIC)
        st.image(figure,caption='Evaluation exhibit, generated directly from held-out rating results.')
        st.download_button('Download evaluation exhibit',figure,file_name='CinemaScope_Validation.png',mime='image/png')
        st.subheader('Offline collaborative top-10 retrieval')
        ranking=ranking_evaluation()
        q,w,e=st.columns(3)
        q.metric('Evaluated viewers',f"{ranking['evaluated_users']:,}")
        w.metric('Eligible held-out likes',f"{ranking['eligible_positives']:,}")
        e.metric('Excluded cold likes',f"{ranking['excluded_cold_positives']:,}")
        st.caption(f"A held-out movie rated at least {ranking['relevance_threshold']:.1f}/5 and present in the training catalog counts as an observed like. Training-seen films are excluded; {ranking['users_without_eligible_positive']:,} held-out viewers had no eligible likes.")
        if ranking['evaluated_users']:
            st.dataframe(pd.DataFrame(ranking['models']),hide_index=True,width="stretch",column_config={m:st.column_config.NumberColumn(format='%.4f') for m in ('Recall@K','NDCG@K','Hit rate@K')})
        else:
            st.info('No eligible warm-catalog positives to measure retrieval on this split.')
        st.caption('Unrated movies are unjudged; these metrics are offline retrieval proxies, not recommendation precision or actual viewer satisfaction. Both fixed models are compared without tuning; seeded hybrid rankings are not evaluated here.')
    st.markdown('''**Content model** — TF–IDF over genres and original tags, followed by one sparse cosine comparison against the catalog.  
**Collaborative model** — Regularized user/movie biases plus a low-rank SVD of observed rating residuals, implemented with scikit-learn.  
**Hybrid ranking** — Content similarity and rating estimate scaled to [0,1], then combined by a user-chosen weight. Stable movie IDs avoid ambiguous duplicate titles and exclude the seed.  
**Limits** — Viewer IDs belong to the supplied historical dataset; recommendations are local examples, not live preferences. Cold viewers use a bias fallback.''')
