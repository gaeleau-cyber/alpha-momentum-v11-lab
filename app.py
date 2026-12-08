from __future__ import annotations
import os, json, html
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
import streamlit.components.v1 as components
from alpha_momentum_v11 import make_features

HERE = os.path.dirname(os.path.abspath(__file__))
GROUPS_FILE = os.path.join(HERE, 'universe_groups.json')
BENCHMARK = '^STOXX50E'

st.set_page_config(page_title='Alpha Momentum V1.2', page_icon='📈', layout='wide')
st.title('Alpha Momentum V1.2 — Scanner actions')
st.caption('Laboratoire indépendant de recherche — aucun ordre transmis, aucune modification d’Atlantique V2.2.')

KNOWN_NAMES = {
 'GNFT.PA':'Genfit','DEZ.DE':'DEUTZ AG','AB.PA':'AB Science','ABVX.PA':'Abivax','ABNX.PA':'Abionyx Pharma',
 'AI.PA':'Air Liquide','AIR.PA':'Airbus','AC.PA':'Accor','CS.PA':'AXA','BNP.PA':'BNP Paribas','CAP.PA':'Capgemini',
 'CA.PA':'Carrefour','ACA.PA':'Crédit Agricole','BN.PA':'Danone','DSY.PA':'Dassault Systèmes','EDEN.PA':'Edenred',
 'FGR.PA':'Eiffage','EL.PA':'EssilorLuxottica','ERF.PA':'Eurofins Scientific','ENX.PA':'Euronext','RMS.PA':'Hermès',
 'KER.PA':'Kering','OR.PA':"L’Oréal",'LR.PA':'Legrand','MC.PA':'LVMH','ORA.PA':'Orange','RI.PA':'Pernod Ricard',
 'PUB.PA':'Publicis','RNO.PA':'Renault','SAF.PA':'Safran','SAN.PA':'Sanofi','SU.PA':'Schneider Electric',
 'GLE.PA':'Société Générale','STMPA.PA':'STMicroelectronics','HO.PA':'Thales','TTE.PA':'TotalEnergies',
 'URW.PA':'Unibail-Rodamco-Westfield','VIE.PA':'Veolia','DG.PA':'Vinci','GET.PA':'Getlink','GTT.PA':'GTT',
 'OVH.PA':'OVHcloud','AL2SI.PA':'2CRSI','ALDVI.PA':'Advicenne','ALAFY.PA':'Afyren','ALCRB.PA':'Carbios',
 'ALMIB.PA':'Amoéba','ALCLS.PA':'Cellectis','ALATI.PA':'Actia Group','ALENO.PA':'Enogia','ALERS.PA':'Eurobio Scientific',
 'ALCUR.PA':'Arcure','ALCAT.PA':'Catana Group','ALCGM.PA':'Cegedim','ALDLS.PA':'DLSI','ALDEL.PA':'Delfingen',
 'ALDLT.PA':'Delta Plus Group','ALNN6.PA':'Enensys Technologies','ALNRG.PA':'Energisme','ALJXR.PA':'Archos',
 'ALORA.PA':'Altheora','ALAVI.PA':'Advini','ALDUB.PA':'Encres Dubuit','ALCOG.PA':'Cogra','ALENT.PA':'Ekinops'
}

@st.cache_data(show_spinner=False)
def load_groups():
    with open(GROUPS_FILE, encoding='utf-8') as f: return json.load(f)

@st.cache_data(ttl=86400, show_spinner=False)
def fetch_company_names(tickers):
    names = {t: KNOWN_NAMES[t] for t in tickers if t in KNOWN_NAMES}
    missing = [t for t in tickers if t not in names]
    def one(t):
        try:
            info = yf.Ticker(t).get_info()
            return t, (info.get('shortName') or info.get('longName') or None)
        except Exception: return t, None
    with ThreadPoolExecutor(max_workers=10) as pool:
        futures = [pool.submit(one, t) for t in missing]
        for future in as_completed(futures):
            t, name = future.result()
            if name: names[t] = name
    return names

@st.cache_data(ttl=900, show_spinner=False)
def download_prices(tickers, period='5y'):
    symbols = list(dict.fromkeys(list(tickers) + [BENCHMARK]))
    frames, failed = [], []
    # Smaller batches are more reliable for a broad French universe.
    for start in range(0, len(symbols), 35):
        batch = symbols[start:start+35]
        try:
            raw = yf.download(tickers=batch, period=period, interval='1d', auto_adjust=False,
                actions=False, group_by='ticker', threads=True, progress=False, timeout=35)
            if raw is None or raw.empty:
                failed.extend(batch); continue
            for ticker in batch:
                try:
                    if isinstance(raw.columns, pd.MultiIndex):
                        if ticker in raw.columns.get_level_values(0): one = raw[ticker].copy()
                        elif ticker in raw.columns.get_level_values(-1): one = raw.xs(ticker, axis=1, level=-1).copy()
                        else: failed.append(ticker); continue
                    else:
                        if len(batch) != 1: failed.append(ticker); continue
                        one = raw.copy()
                    one.columns = [str(c).lower().replace(' ','_') for c in one.columns]
                    req = ['open','high','low','close','volume']
                    if not set(req).issubset(one.columns): failed.append(ticker); continue
                    one = one[req].reset_index()
                    date_col = 'date' if 'date' in one.columns else ('datetime' if 'datetime' in one.columns else one.columns[0])
                    one = one.rename(columns={date_col:'date'})
                    one['ticker'] = ticker
                    frames.append(one[['ticker','date','open','high','low','close','volume']])
                except Exception: failed.append(ticker)
        except Exception: failed.extend(batch)
    if not frames: raise RuntimeError('Yahoo Finance n’a renvoyé aucun cours exploitable.')
    prices = pd.concat(frames, ignore_index=True)
    prices['date'] = pd.to_datetime(prices['date'], errors='coerce', utc=True).dt.tz_convert(None)
    for c in ['open','high','low','close','volume']: prices[c] = pd.to_numeric(prices[c], errors='coerce')
    prices = prices.dropna(subset=['date','close'])
    if BENCHMARK not in set(prices.ticker): raise RuntimeError(f'Indice de référence {BENCHMARK} absent.')
    return prices, sorted(set(failed))

def make_features_from_prices(prices):
    import tempfile
    fd, path = tempfile.mkstemp(suffix='.csv'); os.close(fd)
    try:
        prices.to_csv(path, index=False)
        return make_features(path)
    finally:
        try: os.remove(path)
        except OSError: pass

def atr_and_support(prices):
    p = prices.sort_values(['ticker','date']).copy()
    prev = p.groupby('ticker').close.shift(1)
    tr = pd.concat([(p.high-p.low).abs(), (p.high-prev).abs(), (p.low-prev).abs()], axis=1).max(axis=1)
    p['atr14'] = tr.groupby(p.ticker).transform(lambda s: s.rolling(14, min_periods=10).mean())
    p['support20'] = p.groupby('ticker').low.transform(lambda s: s.rolling(20, min_periods=12).min())
    return p.groupby('ticker', sort=False).tail(1).set_index('ticker')[['atr14','support20']]

def risk_plan(row, atr, support, capital, line_budget, risk_pct):
    entry = float(row.close)
    if not np.isfinite(entry) or entry <= 0: return None
    a = float(atr) if pd.notna(atr) else np.nan
    s = float(support) if pd.notna(support) else np.nan
    # Stop structurel sous le support récent, borné à 8% maximum de perte initiale.
    if np.isfinite(a) and a > 0 and np.isfinite(s) and s < entry:
        candidate = min(s - 0.5*a, entry - 1.5*a, entry*0.97)
        stop = max(entry*0.92, candidate)
    elif np.isfinite(a) and a > 0:
        stop = max(entry*0.92, entry - 1.5*a)
    else:
        stop = entry*0.92
    if stop >= entry: return None
    risk_per_share = entry-stop
    risk_budget = capital * risk_pct/100.0
    qty_risk = int(risk_budget / risk_per_share)
    qty_budget = int(line_budget / entry)
    qty = max(0, min(qty_risk, qty_budget))
    target = entry + max(entry*0.08, 2*risk_per_share)
    risk_eur = qty*risk_per_share + qty*entry*0.0015 + qty*stop*0.0015
    reward_eur = qty*(target-entry) - qty*entry*0.0015 - qty*target*0.0015
    rr = reward_eur/risk_eur if risk_eur > 0 else np.nan
    return {'Entree indicative':entry,'Stop':stop,'Objectif':target,'Quantite':qty,
            'Risque estime EUR':risk_eur,'Gain potentiel EUR':reward_eur,'R/R':rr,
            'Budget engage EUR':qty*entry,'Risque par action':risk_per_share}

def explain(row):
    reasons=[]
    if bool(row.entry_v1): reasons.append('score ≥75, relatif 20j positif et cours au-dessus MM20')
    elif bool(row.entry_reclaim): reasons.append('reprise MM20 confirmée, score 70–74')
    elif bool(row.watch_preaccel): reasons.append('pré-accélération : relatif 20j positif, score 60–74')
    else: reasons.append('conditions du signal principal non réunies')
    if pd.notna(row.get('relative60')) and row.relative60 < 0: reasons.append('momentum relatif 60j négatif')
    if pd.notna(row.get('extension_pct')) and row.extension_pct > 12: reasons.append('cours très étendu au-dessus MM20')
    if pd.notna(row.get('volume_ratio')) and row.volume_ratio < 0.8: reasons.append('volumes sous leur moyenne')
    if pd.notna(row.get('score_coverage_pct')) and row.score_coverage_pct < 85: reasons.append('couverture du score insuffisante')
    return ' ; '.join(reasons)

def make_ai_prompt(row, name, plan):
    fields=['date','close','alpha_momentum_score','score_coverage_pct','alpha252','alpha756','relative20','relative60','mm20','mm50','mm100','mm200','mm20_slope10','tenkan','kijun','kumo_top','volume_ratio','beta63','vol63','extension_pct','ret20','ret60','ret252']
    details=[]
    for k in fields:
        if k in row and pd.notna(row[k]):
            v=row[k]; details.append(f'- {k}: {v:.4f}' if isinstance(v,(float,np.floating)) else f'- {k}: {v}')
    plan_txt='Non calculable' if plan is None else '\n'.join(f'- {k}: {v:.2f}' if isinstance(v,(float,np.floating)) else f'- {k}: {v}' for k,v in plan.items())
    return f'''Tu es un analyste financier spécialisé dans le momentum actions européennes. Analyse {name} ({row['ticker']}) sans inventer de données.
Objectif : évaluer le potentiel d'une hausse supérieure à 8 % sur environ 3 mois. +8 % n'est pas une sortie automatique si la tendance reste valide.
Données techniques :\n{chr(10).join(details)}\nPlan de risque indicatif calculé :\n{plan_txt}
Analyse : momentum/alpha relatif, MM20/50/100/200, Ichimoku, volumes, bêta/volatilité, extension, supports/résistances, catalyseurs et risques fondamentaux avec sources datées. Vérifie la liquidité et le calendrier des annonces. Donne scénario haussier/central/baissier, invalidation et conclusion À étudier/Surveillance/Écarter. Signale les données manquantes. Ceci n'est pas un ordre automatique.'''

groups=load_groups()
st.sidebar.header('Univers de titres')
st.sidebar.caption('Les listes se recoupent : les doublons sont automatiquement supprimés.')
selected_groups=st.sidebar.multiselect('Marchés / segments à analyser', list(groups), default=['CAC 40','SRD / grandes et moyennes valeurs','Euronext Paris / valeurs moyennes','Euronext Growth / petites valeurs'])
custom=st.sidebar.text_area('Ajouter des codes Yahoo Finance (facultatif)', placeholder='Ex. : GNFT.PA\nDEZ.DE\nAL2SI.PA', height=75)
tickers=sorted(set(t for g in selected_groups for t in groups[g]))
custom_tickers=[x.strip().upper() for x in custom.replace(',','\n').splitlines() if x.strip()]
tickers=sorted(set(tickers+custom_tickers))
period_choice=st.sidebar.selectbox('Historique à télécharger',['5 ans','3 ans','2 ans'],index=0)
period_map={'5 ans':'5y','3 ans':'3y','2 ans':'2y'}
st.sidebar.divider(); st.sidebar.subheader('Dimensionnement du risque')
capital=st.sidebar.number_input('Capital de référence (€)',min_value=1000.,max_value=1000000.,value=15000.,step=500.)
line_budget=st.sidebar.number_input('Budget maximum par ligne (€)',min_value=100.,max_value=100000.,value=1500.,step=100.)
risk_pct=st.sidebar.slider('Risque maximal théorique par position (% du capital)',0.25,3.0,1.0,0.25)
if st.sidebar.button('⬇️ Télécharger / actualiser les cours',type='primary',use_container_width=True):
    st.cache_data.clear(); st.session_state.pop('features',None); st.session_state.pop('prices',None); st.session_state['force_refresh']=True

st.info(f'Univers sélectionné : **{len(tickers)} codes** avant vérification Yahoo Finance. Les listes sont une sélection de titres suivis, pas un export exhaustif de toutes les sociétés cotées.')
if st.session_state.get('force_refresh') or 'prices' not in st.session_state:
    if st.session_state.get('force_refresh'):
        try:
            with st.spinner(f'Téléchargement des cours de {len(tickers)} codes par lots…'):
                prices, failed=download_prices(tuple(tickers),period_map[period_choice])
                st.session_state['prices']=prices; st.session_state['failed']=failed
                st.session_state['downloaded_at']=pd.Timestamp.now().strftime('%d/%m/%Y %H:%M')
                st.session_state['force_refresh']=False; st.session_state.pop('features',None)
            st.success(f"Cours reçus : {prices.ticker.nunique()-1} titres + indice, du {prices.date.min():%d/%m/%Y} au {prices.date.max():%d/%m/%Y}.")
            if failed: st.warning(f'{len(failed)} codes sans données exploitables (codes erronés, indisponibilité ou absence d’historique). Voir la liste dans « Qualité des données ».')
        except Exception as e:
            st.session_state['force_refresh']=False; st.error(f'Échec du téléchargement : {e}')

if 'prices' in st.session_state:
    prices=st.session_state['prices']
    if 'features' not in st.session_state:
        with st.spinner('Calcul des scores et indicateurs…'):
            try: st.session_state['features']=make_features_from_prices(prices)
            except Exception as e: st.error(f'Calcul impossible : {e}'); st.stop()
    features=st.session_state['features']
    if features.empty: st.warning('Aucun titre exploitable.'); st.stop()
    latest_date=features.date.max(); latest=features[features.date.eq(latest_date)].copy()
    names=fetch_company_names(tuple(latest.ticker.tolist()))
    latest['Titre']=latest.ticker.map(lambda t:names.get(t,KNOWN_NAMES.get(t,'Nom indisponible')))
    latest['Décision']=np.select([latest.entry_v1,latest.entry_reclaim,latest.watch_preaccel],['SIGNAL PRINCIPAL','REPRISE MM20 — SURVEILLANCE','PRÉ-ACCÉLÉRATION — SURVEILLANCE'],default='PAS DE SIGNAL')
    latest['Pourquoi ?']=latest.apply(explain,axis=1)
    latest['Achat T1 MM20']=latest.apply(lambda r: float(r.mm20)*0.995 if pd.notna(r.mm20) and float(r.mm20)>0 else np.nan,axis=1)
    latest['Achat T2 Kijun']=latest.apply(lambda r: float(r.kijun)*0.995 if pd.notna(r.kijun) and float(r.kijun)>0 else np.nan,axis=1)
    risk_data=atr_and_support(prices)
    plans={}
    for r in latest.itertuples():
        a=risk_data.loc[r.ticker,'atr14'] if r.ticker in risk_data.index else np.nan
        s=risk_data.loc[r.ticker,'support20'] if r.ticker in risk_data.index else np.nan
        plans[r.ticker]=risk_plan(r,a,s,capital,line_budget,risk_pct)
    for col in ['Entree indicative','Stop','Objectif','Quantite','Risque estime EUR','Gain potentiel EUR','R/R','Budget engage EUR']:
        latest[col]=latest.ticker.map(lambda t: plans[t].get(col,np.nan) if plans[t] else np.nan)
    c1,c2,c3,c4=st.columns(4)
    c1.metric('Dernière séance',pd.to_datetime(latest_date).strftime('%d/%m/%Y'))
    c2.metric('Titres calculés',str(latest.ticker.nunique()))
    c3.metric('Signaux principaux',str(int(latest.entry_v1.sum())))
    c4.metric('Surveillances',str(int((latest.entry_reclaim|latest.watch_preaccel).sum())))
    st.caption(f"Actualisation : {st.session_state.get('downloaded_at','session en cours')} · Source : Yahoo Finance · Référence relative : {BENCHMARK} (proxy)")
    st.subheader('Scanner Alpha Momentum')
    filter_choice=st.selectbox('Afficher',['Tous les titres','Signaux principaux','Surveillance','Sans signal'],index=0)
    view=latest.copy()
    if filter_choice=='Signaux principaux': view=view[view.entry_v1]
    elif filter_choice=='Surveillance': view=view[view.entry_reclaim|view.watch_preaccel]
    elif filter_choice=='Sans signal': view=view[~(view.entry_v1|view.entry_reclaim|view.watch_preaccel)]
    sort_choice=st.selectbox('Trier par',['Score décroissant','Risque estimé croissant','Ratio rendement/risque décroissant','Nom du titre'],index=0)
    if sort_choice=='Risque estimé croissant': view=view.sort_values('Risque estime EUR')
    elif sort_choice=='Ratio rendement/risque décroissant': view=view.sort_values('R/R',ascending=False)
    elif sort_choice=='Nom du titre': view=view.sort_values('Titre')
    else: view=view.sort_values(['alpha_momentum_score','relative20','volume_ratio'],ascending=False)
    display_cols=['Titre','ticker','Décision','alpha_momentum_score','close','Achat T1 MM20','Achat T2 Kijun','Entree indicative','Stop','Objectif','Quantite','Risque estime EUR','Gain potentiel EUR','R/R','Pourquoi ?']
    labels={'ticker':'Code','alpha_momentum_score':'Score /100','close':'Dernier cours','Achat T1 MM20':'Achat MM20 (€)','Achat T2 Kijun':'Achat Kijun (€)','Entree indicative':'Entrée indicative (€)','Risque estime EUR':'Risque (€)','Gain potentiel EUR':'Gain potentiel (€)','Quantite':'Quantité','R/R':'Rendement / risque'}
    st.dataframe(view[display_cols].rename(columns=labels).style.format({'Score /100':'{:.1f}','Dernier cours':'{:.2f}','Achat MM20 (€)':'{:.2f}','Achat Kijun (€)':'{:.2f}','Entrée indicative (€)':'{:.2f}','Stop':'{:.2f}','Objectif':'{:.2f}','Risque (€)':'{:.2f}','Gain potentiel (€)':'{:.2f}','Rendement / risque':'{:.2f}','Quantité':'{:.0f}'},na_rep='—'),use_container_width=True,hide_index=True)
    st.caption('Le tableau affiche le nom réel en première colonne et le code Yahoo Finance en seconde. Les quantités sont calculées en fonction du budget par ligne ET du risque maximal choisi.')
    st.subheader('Fiche détaillée et script IA')
    choices=view.sort_values('alpha_momentum_score',ascending=False)
    if choices.empty: st.info('Aucun titre dans ce filtre.')
    else:
        options=choices.ticker.tolist()
        selected=st.selectbox('Titre à analyser',options,format_func=lambda t:f"{names.get(t,KNOWN_NAMES.get(t,t))} ({t})")
        row=latest.loc[latest.ticker.eq(selected)].iloc[0]; plan=plans[selected]
        st.markdown(f"**{row['Titre']}** — {selected} · cours {row.close:.2f} € · score {row.alpha_momentum_score:.1f}/100 · **{row['Décision']}**")
        st.write('**Pourquoi cette décision ?** '+row['Pourquoi ?'])
        if plan:
            a,b,c,d,e=st.columns(5)
            a.metric('Entrée indicative',f"{plan['Entree indicative']:.2f} €")
            b.metric('Stop initial',f"{plan['Stop']:.2f} €")
            c.metric('Objectif indicatif',f"{plan['Objectif']:.2f} €")
            d.metric('Quantité',f"{plan['Quantite']}")
            e.metric('Rendement / risque',f"{plan['R/R']:.2f}" if np.isfinite(plan['R/R']) else '—')
            st.write(f"Risque estimé : **{plan['Risque estime EUR']:.2f} €** · Gain potentiel théorique : **{plan['Gain potentiel EUR']:.2f} €** · Budget engagé : **{plan['Budget engage EUR']:.2f} €**")
        else: st.warning('Plan de risque non calculable avec les données disponibles.')
        prompt=make_ai_prompt(row,names.get(selected,KNOWN_NAMES.get(selected,selected)),plan)
        prompt_html=html.escape(prompt)
        components.html(f'''<div><button id="copyPrompt" style="background:#2563eb;color:white;border:0;border-radius:8px;padding:10px 16px;font-weight:600;cursor:pointer">📋 Copier le script d’analyse IA</button><span id="copyStatus" style="margin-left:10px;font-size:13px"></span><textarea id="promptText" style="position:absolute;left:-10000px">{prompt_html}</textarea><script>const b=document.getElementById('copyPrompt');b.onclick=async()=>{{const t=document.getElementById('promptText').value;try{{await navigator.clipboard.writeText(t);document.getElementById('copyStatus').textContent='Copié !'}}catch(e){{const x=document.getElementById('promptText');x.style.position='static';x.select();document.execCommand('copy');x.style.position='absolute';x.style.left='-10000px';document.getElementById('copyStatus').textContent='Copié'}}}}</script></div>''',height=52)
        l,r=st.columns(2)
        with l: st.link_button('Ouvrir ChatGPT','https://chatgpt.com/',use_container_width=True)
        with r: st.link_button('Ouvrir Gemini','https://gemini.google.com/app',use_container_width=True)
    with st.expander('Qualité des données et limites'):
        st.write(f"Codes demandés : {len(tickers)} · Titres reçus : {latest.ticker.nunique()} · Codes sans données : {len(st.session_state.get('failed',[]))}")
        if st.session_state.get('failed'): st.code('\n'.join(st.session_state['failed']))
        st.markdown('''- Les listes de marché sont une sélection élargie et non un inventaire exhaustif en temps réel de tous les titres Euronext. Les univers se recoupent ; les codes invalides ou non reconnus par Yahoo sont signalés.
- Euronext Growth comporte des titres très peu liquides, des suspensions, des historiques courts et parfois des instruments non ordinaires. Le scanner ne doit pas assimiler un score élevé à une possibilité d’exécution.
- Les cours Yahoo peuvent être retardés ou incomplets. Vérifier le carnet d’ordres, le spread et les volumes avant toute décision.
- Le stop est une estimation technique initiale à partir du support récent et de l’ATR, plafonnée à 8 % sous l’entrée indicative ; un gap peut entraîner une perte supérieure.
- L'entrée indicative utilisée pour le dimensionnement est le dernier cours ; les repères Achat MM20/Kijun sont des niveaux alternatifs de repli. La quantité est le minimum entre le budget par ligne et le risque monétaire cible. Les frais aller-retour estimés à 0,15 % par côté sont inclus dans le risque et le gain théorique.
- L’objectif est au moins +8 % ou 2R. C’est un objectif de scénario, pas une promesse ni une sortie automatique.
- Le ratio rendement/risque est un calcul théorique à partir de ces niveaux, sans garantie d’atteinte.
- Le backtest V1.1 a connu un drawdown supérieur à 30 % : moteur expérimental, pas d’ordre automatique ni de déploiement réel sans validation supplémentaire.''')
else:
    st.info('Sélectionne les univers à gauche puis clique sur « Télécharger / actualiser les cours ». Aucun CSV à importer.')
