import streamlit as st
import pandas as pd
import numpy as np
from catboost import CatBoostClassifier
st.title('Trav AI – modelltest')
st.warning('Experimentell modell. Inga verifierade prognoser.')
features=['form','post','driver_win_rate','distance','earnings','speed']
sport=st.selectbox('Sport',['trav','galopp'])
f=st.file_uploader('Historiska lopp (CSV)',type='csv')
if f:
    try:
        d=pd.read_csv(f)
        required=set(features+['date','race_id','horse','win','sport'])
        if not required.issubset(d): raise ValueError('Saknade kolumner: '+', '.join(sorted(required-set(d))))
        d=d[d.sport==sport].copy()
        d['date']=pd.to_datetime(d.date,errors='raise').dt.normalize()
        for c in features+['win']: d[c]=pd.to_numeric(d[c],errors='raise')
        if d[['race_id','horse']].isna().any().any() or d.duplicated(['date','race_id','horse']).any() or not d.win.isin([0,1]).all(): raise ValueError('Ogiltiga eller duplicerade starter')
        keys=['date','race_id']; g=d.groupby(keys)
        if not ((g.win.sum()==1)&(g.size()>=2)).all(): raise ValueError('Varje lopp måste ha en vinnare och minst två startande')
        dates=sorted(d.date.unique())
        if g.ngroups<1000 or len(dates)<10: raise ValueError('Minst 1000 lopp och 10 tävlingsdagar krävs per sport')
        cutoff=dates[int(len(dates)*.8)]
        train=d[d.date<cutoff]; test=d[d.date>=cutoff].copy()
        if st.button('Träna och testa'):
            m=CatBoostClassifier(iterations=350,depth=5,learning_rate=.04,verbose=False,random_seed=42,thread_count=2)
            m.fit(train[features],train.win)
            test['score']=m.predict_proba(test[features])[:,1].clip(1e-12,1)
            test['p']=test.score/test.groupby(keys).score.transform('sum')
            test['rank']=test.groupby(keys).p.rank(ascending=False,method='first')
            winners=test[test.win==1]
            st.write('Antal testlopp',len(winners))
            for k in [1,2,3]: st.metric(f'Träff topp {k}',f'{(winners["rank"]<=k).mean():.1%}')
            st.metric('Log loss',round(-np.log(winners.p).mean(),3))
            st.metric('Slumpbaslinje',round(np.log(test.groupby(keys).size()).mean(),3))
            st.dataframe(test[keys+['horse','rank','p','win']].sort_values(keys+['rank']))
            st.caption('Normaliserade modellpoäng, inte kalibrerade sannolikheter. Alla egenskaper måste vara kända före start.')
    except Exception as e: st.error(str(e))
