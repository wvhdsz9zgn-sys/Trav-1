import streamlit as st
import pandas as pd
import numpy as np
from catboost import CatBoostClassifier
import urllib.request
import json
from datetime import datetime, timedelta
import time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
@st.cache_resource
def permanent_model():
    meta=json.loads((ROOT/"model.json").read_text())
    model=CatBoostClassifier(); model.load_model(str(ROOT/"model.cbm"))
    return dict(meta,model=model,last_date=pd.Timestamp(meta["last_date"]))
from zoneinfo import ZoneInfo
st.set_page_config(page_title="Trav AI", layout="wide")
st.title("Trav AI 7.0")
@st.cache_data(ttl=300)
def fetch(path):
    url="https://www.atg.se/services/racinginfo/v1/api/"+path
    with urllib.request.urlopen(urllib.request.Request(url,headers={"Accept":"application/json","User-Agent":"TravAI research prototype"}),timeout=15) as response:
        return json.load(response)
features=['form','post','driver_win_rate','distance','earnings','speed']
def parse_history(race, day, rid, live=False):
    rows=[]
    for a in race.get('starts',[]):
        h=a.get('horse') or {}; result=a.get('result') or {}
        if a.get('scratched') or result.get('scratched'): continue
        records=(h.get('results') or {}).get('records',[]) or (a.get('results') or {}).get('records',[])
        records=sorted([r for r in records if r.get('date') and str(r['date'])[:10]<day],key=lambda r:str(r['date']),reverse=True)[:10]
        places=[r.get('place') for r in records if isinstance(r.get('place'),int)]
        speeds=[]
        for r in records:
            k=r.get('kmTime') or {}
            if isinstance(k,dict) and isinstance(k.get('seconds'),(int,float)):
                speeds.append(60*k.get('minutes',0)+k['seconds']+k.get('tenths',0)/10)
        if not h.get('name') or (not live and not result): return []
        rows.append(dict(number=a.get('number'),date=day,race_id=rid,horse=h['name'],sport='trav',win=int(str(result.get('finishOrder',result.get('place')))=='1'),form=sum(x==1 for x in places)/len(places) if places else np.nan,post=a.get('postPosition',a.get('number')),driver_win_rate=np.nan,distance=a.get('distance',race.get('distance')),earnings=np.nan,speed=np.mean(speeds) if speeds else np.nan))
    return rows if len(rows)>=2 and (live or sum(r['win'] for r in rows)==1) else []

def live_prediction(race, day, rid, calendar):
    bundle=st.session_state.get('trained_trav')
    if not bundle:
        try: bundle=permanent_model()
        except Exception as e: st.warning(f'Modellfil saknas: {e}'); return
    if bundle.get('baseline') is not None and bundle['loss']>=bundle['baseline']:
        st.warning('Prognos spärrad: det oberoende testet slog inte slumpbaslinjen.'); return
    if not bundle:
        st.info('Träna och validera travmodellen först under Modellträning.'); return
    if race.get('status') not in ('upcoming','bettable') or not race.get('startTime'):
        st.warning('Loppet är inte bekräftat som kommande.'); return
    start=pd.to_datetime(race['startTime'],utc=True)
    if start<=pd.Timestamp.now(tz='UTC') or pd.Timestamp(day)<=bundle['last_date']:
        st.warning('Prognosen kräver ett framtida lopp efter tränings- och testperioden.'); return
    rows=parse_history(race,day,rid,live=True)
    if not rows: st.warning('Ofullständig startlista.'); return
    frame=pd.DataFrame(rows); cols=bundle['cols']
    if frame[cols].isna().all(axis=0).any():
        st.warning('En tränad variabel saknas för hela startfältet.'); return
    m=bundle['model']; x=frame[cols]; z=np.asarray(m.predict(x,prediction_type='RawFormulaVal'))/bundle['temp']; p=np.exp(z-z.max()); frame['Vinstchans %']=100*p/p.sum()
    contributions=m.get_feature_importance(data=__import__('catboost').Pool(x),type='ShapValues')[:,:-1]
    names={'form':'tidigare segerandel','post':'startspår','distance':'distans','speed':'tidigare kilometertider','driver_win_rate':'kuskstatistik','earnings':'intjäning'}
    frame['Motivering']=['; '.join(f"{names.get(cols[j],cols[j])}: {'positivt' if row[j]>0 else 'negativt'} modellbidrag" for j in np.argsort(-np.abs(row))[:2] if row[j]!=0) for row in contributions]
    frame=frame.sort_values('Vinstchans %',ascending=False); frame['Rank']=range(1,len(frame)+1)
    show=['Rank','number','horse','Vinstchans %','Motivering']; st.subheader('Topp 3'); st.dataframe(frame[show].head(3),hide_index=True); st.subheader('Alla hästar'); st.dataframe(frame[show],hide_index=True)
    st.caption('Experimentella modellskattningar, inte garantier. Testets log loss: '+str(round(bundle['loss'],3)))
    games=calendar.get('games',{}); choices={}
    for kind, entries in games.items():
        for game in entries if isinstance(entries,list) else []:
            if isinstance(game,dict) and game.get('id') and rid in [str(r.get('id')) if isinstance(r,dict) else str(r) for r in game.get('races',[])]: choices[game['id']]=kind
    if not choices: st.info('Ingen matchande streckpool hittades.'); return
    gid=st.selectbox('Streckpool',list(choices),key='pool_'+rid)
    try:
        game=fetch('games/'+gid); rr=next(r for r in game.get('races',[]) if str(r.get('id'))==rid)
        market={a.get('number'):(a.get('pools') or {}).get(choices[gid],{}).get('betDistribution') for a in rr.get('starts',[])}
        frame['Streck %']=pd.to_numeric(frame.number.map(market),errors='coerce')/100
        if frame['Streck %'].isna().any() or not 98<=frame['Streck %'].sum()<=102: st.info('Streckdata saknas eller är ofullständiga.'); return
        frame['Skillnad pp']=frame['Vinstchans %']-frame['Streck %']; st.subheader('Underdoganalys'); st.dataframe(frame.loc[(frame['Streck %']<=10)&(frame['Skillnad pp']>=5),show+['Streck %','Skillnad pp']],hide_index=True)
    except Exception as e: st.info('Streckdata kunde inte hämtas: '+str(e))
page=st.radio("Meny",["Tävlingskalender","Modellträning","Dokumentation"],horizontal=True)
if page=="Dokumentation":
    st.markdown("""### Datakällor och metod
ATG:s inofficiella racinginfo-API: kalender/day och races/extended (experimentella anrop).
Tillgång och användningsvillkor måste verifieras. Historisk insamling kan startas manuellt efter kontroll av tillstånd och villkor.
Modellen använder endast egenskaper som var kända före start. Trav och galopp tränas separat. Kronologisk uppdelning 60/20/20: träning, temperaturkalibrering och oberoende test.
Live-ranking är avstängd tills träningsdata, egenskapsmatchning och validering finns.
""")
    st.stop()
if page=="Tävlingskalender":
    day=st.date_input("Tävlingsdatum",datetime.now(ZoneInfo("Europe/Stockholm")).date())
    if st.button("Hämta tävlingar"):
        try: st.session_state.calendar=(str(day),fetch("calendar/day/"+str(day)))
        except Exception as e: st.error(f"Kalendern kunde inte hämtas: {e}")
    saved=st.session_state.get("calendar")
    if saved and saved[0]==str(day):
        data=saved[1]
        options={}
        for track in data.get('tracks',[]):
            for r in track.get('races',[]):
                if isinstance(r,dict) and r.get('id'):
                    rid=str(r['id']); options[rid]=f"{track.get('name') or track.get('id')} – lopp {r.get('number') or rid.split('_')[-1]}"
        pools={}
        for kind, entries in data.get('games',{}).items():
            for game in entries if isinstance(entries,list) else []:
                if isinstance(game,dict) and game.get('id') and kind.upper() in ('V64','V65','V75','V85','V86','V4','V5'):
                    ids=[str(r.get('id')) if isinstance(r,dict) else str(r) for r in game.get('races',[])]
                    if ids: pools[str(game['id'])]=(kind,ids)
        selection=st.selectbox('Spelform / omgång',['Alla lopp']+list(pools),format_func=lambda x:x if x=='Alla lopp' else f"{pools[x][0]} – {options.get(pools[x][1][0],x)}")
        ids=list(options) if selection=='Alla lopp' else pools[selection][1]
        if ids:
            labels={rid:options.get(rid,rid) if selection=='Alla lopp' else f"{pools[selection][0]}-{i+1} – {options.get(rid,rid)}" for i,rid in enumerate(ids)}
            chosen=st.selectbox('Lopp',['Samtliga avdelningar']+ids,format_func=lambda x:labels.get(x,x))
            if st.button('Visa startlista och prognos'): st.session_state.selected_race=(str(day),selection,chosen)
            if st.session_state.get('selected_race')==(str(day),selection,chosen):
                for rid in ids if chosen=='Samtliga avdelningar' else [chosen]:
                    st.subheader(labels[rid])
                    try:
                        race=fetch('races/'+rid+'/extended')
                        st.dataframe(pd.DataFrame([{'Nr':a.get('number'),'Häst':(a.get('horse') or {}).get('name'),'Struken':a.get('scratched')} for a in race.get('starts',[])]),hide_index=True)
                        if race.get('sport') in ('trot','trav'): live_prediction(race,str(day),rid,data)
                        else: st.info('Liveprognos stöds endast för trav.')
                    except Exception as e: st.error(f'Startlistan kunde inte hämtas: {e}')
        else: st.warning('Inga lopp kunde tolkas.')
        with st.expander("Kalenderns källdata"): st.json(data)
    try:
        meta=permanent_model()
        st.caption(f"Permanent modell: {meta['test_races']} testlopp. Log loss {meta['loss']:.4f}, slump {meta['baseline']:.4f}.")
        if meta['loss']>=meta['baseline']: st.warning('Modellen är sparad men inte godkänd för liveprognoser.')
    except Exception as e: st.warning(f'Modellfil saknas: {e}')
    st.stop()
st.warning('Experimentell modell. Inga verifierade prognoser.')
sport=st.selectbox('Sport',['trav','galopp'])
if sport=='trav':
    st.subheader('Hämta 1 000 historiska svenska travlopp')
    st.caption('Hämtar automatiskt upp till 1 000 avslutade lopp bakåt i tiden. Håll sidan öppen. Vid avbrott kan du fortsätta i samma session. Sparar delresultat i sessionen; ladda ner CSV som säkerhetskopia. Kuskstatistik och intjäning lämnas tomma tills tidskorrekta data finns.')
    allowed=st.checkbox('Jag har kontrollerat att datainsamlingen är tillåten enligt datakällans villkor')
    state=st.session_state.setdefault('history_v4',{'day':str(datetime.now(ZoneInfo('Europe/Stockholm')).date()-timedelta(days=1)),'queue':[],'rows':[],'count':0,'skipped':0})
    st.progress(min(state['count']/1000,1),text=f"{state['count']} / 1 000 godkända lopp; {state['skipped']} överhoppade")
    auto_train = False
    if st.button('Hämta 1 000 lopp och träna automatiskt',disabled=not allowed or state['count']>=1000):
        progress=st.progress(state['count']/1000)
        status=st.empty()
        for _ in range(4000):
            if state['count']>=1000: break
            try:
                time.sleep(2)
                if not state['queue']:
                    day=state['day']; data=fetch('calendar/day/'+day)
                    state['queue']=[(day,str(r['id'])) for t in data.get('tracks',[]) if t.get('sport')=='trot' and t.get('countryCode')=='SE' for r in t.get('races',[]) if r.get('status')=='results' and r.get('id')]
                    state['day']=str(datetime.fromisoformat(day).date()-timedelta(days=1))
                else:
                    day,rid=state['queue'][0]
                    race=fetch('races/'+rid+'/extended')
                    rows=parse_history(race,day,rid)
                    if rows: state['rows'].extend(rows); state['count']+=1
                    else: state['skipped']+=1
                    state['queue'].pop(0)
                progress.progress(min(state['count']/1000,1))
                status.write(f"{state['count']} / 1 000 lopp; {state['skipped']} överhoppade; datum {state['day']}")
            except Exception as e:
                st.error(f'Insamling pausad: {e}'); break
        st.write(f"Insamlade lopp: {state['count']}")
        auto_train = state['count']>=1000
    if state['rows']:
        st.download_button('Spara historiska lopp (CSV)',pd.DataFrame(state['rows']).to_csv(index=False),'historiska_lopp.csv','text/csv')
f=st.file_uploader('Historiska lopp (CSV)',type='csv')
if f is None and sport=='trav' and (ROOT/'historiska_lopp.csv').exists(): f=ROOT/'historiska_lopp.csv'
if sport=='trav' and (f is None or auto_train) and st.session_state.get('history_v4',{}).get('count',0)>=1000:
    import io
    f=io.StringIO(pd.DataFrame(st.session_state.history_v4['rows']).to_csv(index=False))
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
        a,b=dates[int(len(dates)*.6)],dates[int(len(dates)*.8)]
        train=d[d.date<a]; cal=d[(d.date>=a)&(d.date<b)].copy(); test=d[d.date>=b].copy()
        if min(x.groupby(keys).ngroups for x in [cal,test])<100: raise ValueError('Minst 100 lopp i vardera kalibrerings- och testdelen krävs')
        if st.button('Träna, kalibrera och validera') or (sport=='trav' and auto_train):
            m=CatBoostClassifier(iterations=350,depth=5,learning_rate=.04,verbose=False,random_seed=42,thread_count=2)
            usable=[c for c in features if train[c].nunique(dropna=True)>1]
            if not usable: raise ValueError("Inga användbara träningsvariabler")
            m.fit(train[usable],train.win)
            def probs(frame,t):
                z=pd.Series(m.predict(frame[usable],prediction_type='RawFormulaVal')/t,index=frame.index)
                z=z-z.groupby([frame[k] for k in keys]).transform('max')
                e=np.exp(z)
                return e/e.groupby([frame[k] for k in keys]).transform('sum')
            def loss(frame,p): return float(-np.log(p[frame.win==1].clip(1e-12)).mean())
            temps=np.geomspace(.1,10,81)
            t=min(temps,key=lambda t:loss(cal,probs(cal,t)))
            test['p']=probs(test,t)
            test['rank']=test.groupby(keys).p.rank(ascending=False,method='first')
            winners=test[test.win==1]
            st.write('Oberoende testlopp',len(winners))
            for k in [1,2,3]: st.metric(f'Träff topp {k}',f'{(winners["rank"]<=k).mean():.1%}')
            ll=loss(test,test.p); baseline=float(np.log(test.groupby(keys).size()).mean())
            if sport=="trav":
                st.session_state.pop("trained_trav",None)
                if ll<baseline and set(usable).issubset({"form","post","distance","speed"}):
                    st.session_state["trained_trav"]={"model":m,"cols":usable,"temp":t,"last_date":d.date.max(),"loss":ll}
                    st.success("Modellen är tillgänglig för kommande travlopp i denna session.")
                else: st.warning("Liveprognos spärrad: modellen slog inte slumpbaslinjen eller använder variabler som saknas live.")
            st.metric('Log loss',round(ll,3)); st.metric('Slumpbaslinje',round(baseline,3))
            st.metric('Brier per start',round(float(((test.p-test.win)**2).mean()),4))
            test['intervall']=pd.cut(test.p,np.linspace(0,1,11),include_lowest=True)
            st.write('Kalibrering på oberoende testdata')
            st.dataframe(test.groupby('intervall',observed=True).agg(antal=('win','size'),prognos=('p','mean'),utfall=('win','mean')))
            st.write('Topp 3 per historiskt testlopp')
            st.dataframe(test[test['rank']<=3][keys+['horse','rank','p','win']].sort_values(keys+['rank']))
            st.write('Fullständig ranking')
            st.dataframe(test[keys+['horse','rank','p','win']].sort_values(keys+['rank']))
            if 'market_pct' in test:
                market=pd.to_numeric(test.market_pct,errors='coerce')/100
                valid=market.between(0,1)&market.notna()
                complete=valid.groupby([test[k] for k in keys]).transform('all')
                sums=market.groupby([test[k] for k in keys]).transform('sum')
                ok=complete & sums.between(.98,1.02)
                test['skillnad_pp']=100*(test.p-market)
                st.write('Underdogs i historiska testlopp (streck högst 10 %, skillnad minst 5 procentenheter)')
                st.dataframe(test[ok & (market<=.10)&(test.skillnad_pp>=5)][keys+['horse','p','market_pct','skillnad_pp','win']])
            else: st.info('Underdogjämförelse kräver market_pct före start (0–100).')
            st.warning('Historisk utvärdering är inte bevis på framtida träffsäkerhet. Liveprognoser kräver godkänt test och matchande variabler. Indata måste vara kompletta och kända före start.')
    except Exception as e: st.error(str(e))
