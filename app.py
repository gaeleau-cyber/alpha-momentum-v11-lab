from __future__ import annotations
import os, json, time, urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
import streamlit.components.v1 as components

from alpha_momentum_v11 import make_features

HERE = os.path.dirname(os.path.abspath(__file__))
UNIVERSE_FILE = os.path.join(HERE, 'universe.txt')
BENCHMARK = '^STOXX50E'
PERIOD = '5y'

st.set_page_config(page_title='Alpha Momentum V1.1', page_icon='📈', layout='wide')
st.title('Alpha Momentum V1.1')
st.caption('Laboratoire indépendant de recherche — aucun ordre transmis, aucune modification d’Atlantique V2.2.')

@st.cache_data(show_spinner=False)
def load_universe():
    with open(UNIVERSE_FILE, encoding='utf-8') as f:
        return [x.strip() for x in f if x.strip()]

@st.cache_data(ttl=86400, show_spinner=False)
def fetch_company_names(tickers):
    names = {}
    def one(t):
        try:
            info = yf.Ticker(t).get_info()
            return t, (info.get('shortName') or info.get('longName') or t)
        except Exception:
            return t, t
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(one, t) for t in tickers]
        for future in as_completed(futures):
            t, name = future.result()
            names[t] = name
    return names

@st.cache_data(ttl=900, show_spinner=False)
def download_prices(tickers, period=PERIOD):
    symbols = list(tickers) + [BENCHMARK]
    raw = yf.download(
        tickers=symbols, period=period, interval='1d', auto_adjust=False,
        actions=False, group_by='ticker', threads=True, progress=False,
        timeout=30
    )
    if raw is None or raw.empty:
        raise RuntimeError('Yahoo Finance n’a renvoyé aucun cours. Réessaie dans quelques instants.')
    frames = []
    for ticker in symbols:
        try:
            if isinstance(raw.columns, pd.MultiIndex):
                if ticker in raw.columns.get_level_values(0):
                    one = raw[ticker].copy()
                elif ticker in raw.columns.get_level_values(-1):
                    one = raw.xs(ticker, axis=1, level=-1).copy()
                else:
                    continue
            else:
                if ticker != symbols[0]:
                    continue
                one = raw.copy()
            one.columns = [str(c).lower().replace(' ', '_') for c in one.columns]
            required = ['open','high','low','close','volume']
            if not set(required).issubset(one.columns):
                continue
            one = one[required].reset_index()
            date_col = 'date' if 'date' in one.columns else 'datetime'
            if date_col not in one.columns:
                date_col = one.columns[0]
            one = one.rename(columns={date_col:'date'})
            one['ticker'] = ticker
            frames.append(one[['ticker','date','open','high','low','close','volume']])
        except Exception:
            continue
    if not frames:
        raise RuntimeError('Impossible de lire les cours téléchargés.')
    prices = pd.concat(frames, ignore_index=True)
    prices['date'] = pd.to_datetime(prices['date'], errors='coerce', utc=True).dt.tz_convert(None)
    for c in ['open','high','low','close','volume']:
        prices[c] = pd.to_numeric(prices[c], errors='coerce')
    prices = prices.dropna(subset=['date','close'])
    if BENCHMARK not in set(prices.ticker):
        raise RuntimeError(f'Indice de référence {BENCHMARK} absent du téléchargement.')
    return prices

def enrich_features(prices):
    f = make_features_from_prices(prices)
    return f

def make_features_from_prices(prices):
    # The V1.1 feature engine accepts a CSV path; use a temporary in-memory-safe
    # cache file in the app directory so the same tested calculation is reused.
    import tempfile
    fd, path = tempfile.mkstemp(suffix='.csv')
    os.close(fd)
    try:
        prices.to_csv(path, index=False)
        return make_features(path)
    finally:
        try: os.remove(path)
        except OSError: pass

def readable_name(ticker, names):
    return names.get(ticker, ticker)

def make_buy_zone(row):
    vals = [row.get('mm20'), row.get('kijun')]
    vals = [float(v) for v in vals if pd.notna(v) and float(v) > 0]
    if not vals:
        return np.nan, np.nan, 'Données techniques insuffisantes'
    lo, hi = min(vals), max(vals)
    mm20 = float(row['mm20']) if pd.notna(row.get('mm20')) and float(row.get('mm20')) > 0 else np.nan
    kijun = float(row['kijun']) if pd.notna(row.get('kijun')) and float(row.get('kijun')) > 0 else np.nan
    close = float(row['close'])
    refs = [v for v in (mm20, kijun) if np.isfinite(v)]
    status = 'Zone proche' if refs and min(refs) * 0.995 <= close <= max(refs) * 1.005 else ('Attendre un repli' if refs and close > max(refs) * 1.005 else 'Sous la zone — à réévaluer')
    return mm20 * 0.995 if np.isfinite(mm20) else np.nan, kijun * 0.995 if np.isfinite(kijun) else np.nan, status

def make_ai_prompt(row, name):
    fields = ['date','close','alpha_momentum_score','score_coverage_pct','alpha252','alpha756',
              'relative20','relative60','mm20','mm50','mm100','mm200','mm20_slope10',
              'tenkan','kijun','kumo_top','volume_ratio','beta63','vol63','extension_pct',
              'ret20','ret60','ret252']
    details = []
    for key in fields:
        if key in row and pd.notna(row[key]):
            val = row[key]
            if isinstance(val, (float, np.floating)):
                details.append(f'- {key}: {val:.4f}')
            else:
                details.append(f'- {key}: {val}')
    return f'''Tu es un analyste financier spécialisé dans le momentum actions européennes. Analyse {name} ({row['ticker']}) à partir des données ci-dessous, sans inventer de cours ni de consensus.

Objectif : évaluer la probabilité d'une progression supérieure à 8 % sur environ 3 mois, sans considérer +8 % comme une sortie automatique. L'analyse doit distinguer signal, surveillance et absence de signal.

Données techniques les plus récentes :
{chr(10).join(details)}

Présente :
1. Diagnostic du momentum et de l'alpha relatif.
2. Position par rapport aux MM20/50/100/200 et Ichimoku.
3. Confirmation ou non par les volumes ; risque lié au bêta et à la volatilité.
4. Catalyseurs et risques fondamentaux/macro à vérifier avec des sources datées.
5. Zone d'achat technique prudente, invalidation et scénario haussier/central/baissier.
6. Conclusion : À étudier / Surveillance / À écarter. Ne transforme pas cette analyse en ordre automatique.

Précise les informations manquantes et cite les sources utilisées.'''

universe = load_universe()
st.sidebar.header('Paramètres')
period_choice = st.sidebar.selectbox('Historique à télécharger', ['5 ans', '3 ans', '2 ans'], index=0)
period_map = {'5 ans':'5y','3 ans':'3y','2 ans':'2y'}
if st.sidebar.button('⬇️ Télécharger / actualiser les cours', type='primary', use_container_width=True):
    st.cache_data.clear()
    st.session_state.pop('features', None)
    st.session_state.pop('prices', None)
    st.session_state['force_refresh'] = True

if 'prices' not in st.session_state:
    st.info('Clique sur « Télécharger / actualiser les cours » pour récupérer automatiquement les données Yahoo Finance. Aucun CSV à importer.')
else:
    st.caption('Données chargées en mémoire. Les cours sont retardés et peuvent présenter des indisponibilités selon Yahoo Finance.')

if st.session_state.get('force_refresh') or 'prices' not in st.session_state:
    if st.session_state.get('force_refresh'):
        try:
            with st.spinner('Téléchargement des cours OHLCV et de l’indice de référence…'):
                prices = download_prices(tuple(universe), period_map[period_choice])
                st.session_state['prices'] = prices
                st.session_state['downloaded_at'] = pd.Timestamp.now().strftime('%d/%m/%Y %H:%M')
                st.session_state['force_refresh'] = False
                st.session_state.pop('features', None)
            st.success(f"Cours actualisés : {prices.ticker.nunique()-1} titres + indice, du {prices.date.min():%d/%m/%Y} au {prices.date.max():%d/%m/%Y}.")
        except Exception as e:
            st.session_state['force_refresh'] = False
            st.error(f'Échec du téléchargement : {e}')

if 'prices' in st.session_state:
    prices = st.session_state['prices']
    if 'features' not in st.session_state:
        with st.spinner('Calcul des scores Alpha Momentum et des indicateurs…'):
            try:
                st.session_state['features'] = enrich_features(prices)
            except Exception as e:
                st.error(f'Calcul impossible : {e}')
                st.stop()
    features = st.session_state['features']
    if features.empty:
        st.warning('Aucun titre exploitable dans les cours reçus.')
        st.stop()
    latest_date = features.date.max()
    latest = features[features.date.eq(latest_date)].copy()
    try:
        names = fetch_company_names(tuple(universe))
    except Exception:
        names = {t:t for t in universe}
    latest['Nom'] = latest.ticker.map(lambda t: readable_name(t, names))
    latest['Décision'] = np.select(
        [latest.entry_v1, latest.entry_reclaim, latest.watch_preaccel],
        ['SIGNAL PRINCIPAL','REPRISE MM20 — SURVEILLANCE','PRÉ-ACCÉLÉRATION — SURVEILLANCE'],
        default='PAS DE SIGNAL')
    zones = latest.apply(make_buy_zone, axis=1, result_type='expand')
    latest['Achat T1 MM20'] = zones[0]
    latest['Achat T2 Kijun'] = zones[1]
    latest['Lecture zone'] = zones[2]
    latest = latest.sort_values(['alpha_momentum_score','relative20','volume_ratio'], ascending=False)

    c1,c2,c3,c4 = st.columns(4)
    c1.metric('Dernière séance', pd.to_datetime(latest_date).strftime('%d/%m/%Y'))
    c2.metric('Titres calculés', f"{latest.ticker.nunique()}")
    c3.metric('Signaux principaux', f"{int(latest.entry_v1.sum())}")
    c4.metric('Surveillances', f"{int((latest.entry_reclaim | latest.watch_preaccel).sum())}")
    st.caption(f"Actualisation : {st.session_state.get('downloaded_at','session en cours')} · Source de cours : Yahoo Finance · Référence relative : {BENCHMARK} (proxy)")

    st.subheader('Scanner Alpha Momentum')
    filter_choice = st.selectbox('Afficher', ['Tous les titres','Signaux principaux','Surveillance','Sans signal'], index=0)
    view = latest.copy()
    if filter_choice == 'Signaux principaux': view = view[view.entry_v1]
    elif filter_choice == 'Surveillance': view = view[view.entry_reclaim | view.watch_preaccel]
    elif filter_choice == 'Sans signal': view = view[~(view.entry_v1 | view.entry_reclaim | view.watch_preaccel)]
    display_cols = ['Nom','ticker','Décision','alpha_momentum_score','close','Achat T1 MM20','Achat T2 Kijun','Lecture zone','relative20','relative60','mm20','mm50','mm100','mm200','kijun','volume_ratio','beta63','vol63','extension_pct']
    labels = {'ticker':'Code','alpha_momentum_score':'Score /100','close':'Dernier cours','relative20':'Relatif 20s','relative60':'Relatif 60s','mm20':'MM20','mm50':'MM50','mm100':'MM100','mm200':'MM200','kijun':'Kijun','volume_ratio':'Vol./moy.','beta63':'Bêta 63s','vol63':'Volatilité 63s','extension_pct':'Écart MM20 %'}
    st.dataframe(view[display_cols].rename(columns=labels).style.format({
        'Score /100':'{:.1f}','Dernier cours':'{:.2f}','Achat T1 MM20':'{:.2f}','Achat T2 Kijun':'{:.2f}',
        'Relatif 20s':'{:+.1%}','Relatif 60s':'{:+.1%}','MM20':'{:.2f}','MM50':'{:.2f}',
        'MM100':'{:.2f}','MM200':'{:.2f}','Kijun':'{:.2f}','Vol./moy.':'{:.2f}',
        'Bêta 63s':'{:.2f}','Volatilité 63s':'{:.1%}','Écart MM20 %':'{:+.1f}'
    }, na_rep='—'), use_container_width=True, hide_index=True)

    st.subheader('Fiche d’analyse IA')
    choices = view.sort_values('alpha_momentum_score', ascending=False)
    if choices.empty:
        st.info('Aucun titre dans ce filtre.')
    else:
        selected = st.selectbox('Titre à analyser', choices.ticker.tolist(), format_func=lambda t: f"{names.get(t,t)} ({t})")
        row = latest.loc[latest.ticker.eq(selected)].iloc[0]
        prompt = make_ai_prompt(row, names.get(selected, selected))
        st.markdown(f"**{names.get(selected,selected)}** — cours {row.close:.2f} · score {row.alpha_momentum_score:.1f}/100 · {row['Décision']}")
        if pd.notna(row['Achat T1 MM20']) or pd.notna(row['Achat T2 Kijun']):
            t1 = f"{row['Achat T1 MM20']:.2f} € (MM20)" if pd.notna(row['Achat T1 MM20']) else 'MM20 indisponible'
            t2 = f"{row['Achat T2 Kijun']:.2f} € (Kijun)" if pd.notna(row['Achat T2 Kijun']) else 'Kijun indisponible'
            st.markdown(f"**Repères d'achat indicatifs : tranche 1 {t1} · tranche 2 {t2}** · {row['Lecture zone']}")
        st.caption('Ces deux repères sont calculés séparément à partir de MM20 et Kijun. Elle n’est ni une prévision ni une recommandation personnalisée ; vérifier supports, liquidité, actualités et frais avant toute décision.')
        st.markdown('**Script d’analyse à copier**')
        components.html(f'''<div style="font-family:Arial,sans-serif"><button id="copyPrompt" style="background:#2563eb;color:white;border:0;border-radius:8px;padding:10px 16px;font-weight:600;cursor:pointer">📋 Copier le script d’analyse IA</button><span id="copyStatus" style="margin-left:10px;font-size:13px"></span><textarea id="promptText" style="position:absolute;left:-10000px">{prompt.replace('&','&amp;').replace('<','&lt;').replace('>','&gt;')}</textarea><script>const b=document.getElementById('copyPrompt');b.onclick=async()=>{{const t=document.getElementById('promptText').value;try{{await navigator.clipboard.writeText(t);document.getElementById('copyStatus').textContent='Copié !'}}catch(e){{const x=document.getElementById('promptText');x.style.position='static';x.select();document.execCommand('copy');x.style.position='absolute';x.style.left='-10000px';document.getElementById('copyStatus').textContent='Copié (mode compatibilité)'}}}}</script></div>''', height=52)
        left,right = st.columns(2)
        with left: st.link_button('Ouvrir ChatGPT', 'https://chatgpt.com/', use_container_width=True)
        with right: st.link_button('Ouvrir Gemini', 'https://gemini.google.com/app', use_container_width=True)

    with st.expander('Méthode et limites'):
        st.markdown('''- Les cours sont téléchargés à la demande depuis Yahoo Finance ; ils peuvent être retardés, incomplets ou temporairement indisponibles.
- Le benchmark `^STOXX50E` est un proxy, pas le STOXX Europe 600 exact.
- Les zones d’achat sont des repères techniques MM20/Kijun, pas des ordres ni des conseils garantis.
- Les titres de l’univers proviennent de l’échantillon historique Atlantique V1.2 ; ce n’est pas encore un univers PEA exhaustif et point-in-time.
- Le score Alpha Momentum reste expérimental. Les backtests V1.1 ont montré un drawdown historique supérieur à 30 % : pas de déploiement réel sans validation supplémentaire.''')
