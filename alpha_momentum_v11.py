"""Alpha Momentum V1.1 - laboratoire de recherche, sans transmission d'ordres.

V1 conservé comme référence. V1.1 ajoute une entrée de reprise MM20 en
pré-accélération confirmée et une sortie progressive après clôture à +8%.
Données quotidiennes; signaux hebdomadaires, entrée à l'ouverture suivante.
"""
from __future__ import annotations
import argparse, importlib.util, json, os
import numpy as np
import pandas as pd

HERE=os.path.dirname(os.path.abspath(__file__))
SOURCE=os.path.join(HERE,'alpha_momentum_v1_reference.py')
spec=importlib.util.spec_from_file_location('alpha_v1',SOURCE)
alpha_v1=importlib.util.module_from_spec(spec); spec.loader.exec_module(alpha_v1)


def make_features(csv_path):
    raw=pd.read_csv(csv_path)
    f=alpha_v1.build_alpha_momentum_features(raw)
    f=f.sort_values(['ticker','date']).reset_index(drop=True)
    g=f.groupby('ticker',sort=False)
    f['prev_close']=g.close.shift(1)
    f['prev_mm20']=g.mm20.shift(1)
    f['below_mm20']=f.close.lt(f.mm20)
    f['below_mm20_prev']=f.prev_close.lt(f.prev_mm20)
    f['invalid_now']=f.below_mm20 & f.below_mm20_prev & f.relative20.lt(0)
    f['reclaim_mm20']=(f.close>f.mm20)&(f.prev_close<=f.prev_mm20)&(f.mm20_slope10>0)&(f.close>f.kijun)&(f.relative20>0)
    f['entry_v1']=(f.alpha_momentum_score>=75)&(f.relative20>0)&(f.close>f.mm20)&(f.score_coverage_pct>=85)
    f['entry_reclaim']=(f.alpha_momentum_score>=70)&(f.alpha_momentum_score<75)&f.reclaim_mm20&(f.score_coverage_pct>=85)
    f['watch_preaccel']=(f.alpha_momentum_score>=60)&(f.alpha_momentum_score<75)&(f.relative20>0)
    f['extension_pct']=(f.close/f.mm20-1)*100
    return f


def simulate_portfolio(f, variant, initial_capital=15000., line_size=1500., max_positions=10, fee_side=.0015, stop_pct=.08, target_pct=.08, trail_pct=.10, max_days=63, include_reclaim=False, profit_floor_pct=.003):
    """Cash portfolio, weekly close signals and next-session open execution.

    V1: symmetric +/-8% bracket, conservative stop-first if both levels are
    touched in the same candle, 63-session time exit.
    V1.1: -8% initial stop; after a +8% closing confirmation, protect at least
    estimated round-trip costs and trail 10% below the highest closing high; exit also on two consecutive
    closes below MM20 with relative20<0 (next open), or after 63 sessions.
    """
    dates=np.array(sorted(f.date.dropna().unique()))
    bydate={d:x for d,x in f.groupby('date',sort=False)}
    week=pd.DataFrame({'date':dates}); week['week']=pd.to_datetime(week.date).dt.to_period('W-FRI')
    signal_dates=set(week.groupby('week').date.max())
    cash=float(initial_capital); pos={}; trades=[]; curve=[]; queued=[]
    for i,d in enumerate(dates):
        day=bydate[d].set_index('ticker',drop=False)
        # 1) Pending technical exits are executed at today's open.
        for t in list(pos):
            p=pos[t]
            if p.get('pending_exit') and t in day.index:
                r=day.loc[t]; px=float(r.open) if pd.notna(r.open) and r.open>0 else float(r.close)
                cash+=p['qty']*px*(1-fee_side)
                trades.append({**p,'ticker':t,'exit_date':d,'exit_price':px,'exit_reason':'MM20+relative invalidation','gross_return':px/p['entry_price']-1,'net_return':(px*(1-fee_side))/(p['entry_price']*(1+fee_side))-1,'holding_days':i-p['entry_i'],'touched8':p.get('touched8',False),'close8_confirmed':p.get('close8_confirmed',False),'mfe_pct':p.get('mfe_high',p['entry_price'])/p['entry_price']-1,'mae_pct':p.get('mae_low',p['entry_price'])/p['entry_price']-1})
                del pos[t]
        # 2) Execute signals formed at the previous session's close.
        if queued:
            for t,score,reason in queued:
                if len(pos)>=max_positions or cash<100: break
                if t in pos or t not in day.index: continue
                r=day.loc[t]; px=float(r.open)
                if not np.isfinite(px) or px<=0: continue
                budget=min(line_size,cash/(1+fee_side)); qty=budget/px; cost=qty*px*(1+fee_side)
                if cost>cash: continue
                cash-=cost
                pos[t]={'entry_date':d,'entry_i':i,'entry_price':px,'qty':qty,'entry_score':float(score),'entry_reason':reason,'peak_close':px,'trail_active':False,'invalid_streak':0,'touched8':False,'close8_confirmed':False,'mfe_high':px,'mae_low':px}
            queued=[]
        # 3) Manage all positions, including those just opened today.
        for t in list(pos):
            p=pos[t]
            if t not in day.index: continue
            r=day.loc[t]; op=float(r.open); lo=float(r.low); hi=float(r.high); cl=float(r.close)
            p['mfe_high']=max(p.get('mfe_high',p['entry_price']),hi)
            p['mae_low']=min(p.get('mae_low',p['entry_price']),lo)
            if hi>=p['entry_price']*(1+target_pct): p['touched8']=True
            if cl>=p['entry_price']*(1+target_pct): p['close8_confirmed']=True
            exit_px=None; reason=None
            if variant=='V1':
                stop=p['entry_price']*(1-stop_pct); target=p['entry_price']*(1+target_pct)
                if op<=stop: exit_px=op; reason='gap stop -8%'
                elif op>=target: exit_px=op; reason='gap target +8%'
                elif lo<=stop: exit_px=stop; reason='stop -8%'
                elif hi>=target: exit_px=target; reason='target +8%'
            else:
                stop=p['entry_price']*(1-stop_pct)
                if p['trail_active']: stop=max(stop,p['entry_price']*(1+profit_floor_pct),p['peak_close']*(1-trail_pct))
                if op<=stop: exit_px=op; reason='gap stop/trailing'
                elif lo<=stop: exit_px=stop; reason='initial/trailing stop'
            if exit_px is None and (i-p['entry_i'])>=max_days:
                exit_px=cl; reason=f'time exit {max_days}s'
            if exit_px is not None:
                cash+=p['qty']*exit_px*(1-fee_side)
                trades.append({**p,'ticker':t,'exit_date':d,'exit_price':exit_px,'exit_reason':reason,'gross_return':exit_px/p['entry_price']-1,'net_return':(exit_px*(1-fee_side))/(p['entry_price']*(1+fee_side))-1,'holding_days':i-p['entry_i'],'touched8':p.get('touched8',False),'close8_confirmed':p.get('close8_confirmed',False),'mfe_pct':p.get('mfe_high',p['entry_price'])/p['entry_price']-1,'mae_pct':p.get('mae_low',p['entry_price'])/p['entry_price']-1})
                del pos[t]; continue
            if variant=='V1.1':
                # Activate only after a completed close >= +8%; trailing starts next session.
                if p['close8_confirmed']: p['trail_active']=True
                p['peak_close']=max(p['peak_close'],cl)
                p['invalid_streak']=p.get('invalid_streak',0)+1 if bool(r.invalid_now) else 0
                if p['invalid_streak']>=2: p['pending_exit']=True
        # 4) At this close, queue next-session entries. Pre-acceleration alone
        # remains a watchlist, never an automatic buy.
        if d in signal_dates and i<len(dates)-1:
            eligible=bydate[d].copy()
            if variant=='V1': eligible=eligible[eligible.entry_v1]
            else: eligible=eligible[eligible.entry_v1 | (eligible.entry_reclaim if include_reclaim else False)]
            if not eligible.empty:
                eligible=eligible[~eligible.ticker.isin(pos)]
                eligible=eligible.sort_values(['alpha_momentum_score','relative20','volume_ratio'],ascending=False)
                queued=[(str(r.ticker),float(r.alpha_momentum_score),'V1 score>=75' if bool(r.entry_v1) else 'V1.1 reprise MM20 score 70-74') for r in eligible.itertuples()]
        # 5) Daily mark-to-market.
        equity=cash
        for t,p in pos.items():
            if t in day.index: equity+=p['qty']*float(day.loc[t].close)
            else: equity+=p['qty']*p['entry_price']
        curve.append({'date':d,'equity':equity,'cash':cash,'positions':len(pos)})
    # Liquidate open positions at final close; no open position is left unvalued.
    if pos:
        d=dates[-1]; day=bydate[d]
        for t,p in list(pos.items()):
            r=day[day.ticker.eq(t)].iloc[-1]; px=float(r.close); cash+=p['qty']*px*(1-fee_side)
            trades.append({**p,'ticker':t,'exit_date':d,'exit_price':px,'exit_reason':'fin historique','gross_return':px/p['entry_price']-1,'net_return':(px*(1-fee_side))/(p['entry_price']*(1+fee_side))-1,'holding_days':len(dates)-1-p['entry_i'],'touched8':p.get('touched8',False),'close8_confirmed':p.get('close8_confirmed',False),'mfe_pct':p.get('mfe_high',p['entry_price'])/p['entry_price']-1,'mae_pct':p.get('mae_low',p['entry_price'])/p['entry_price']-1})
        pos={}; curve[-1]['equity']=cash; curve[-1]['cash']=cash; curve[-1]['positions']=0
    return pd.DataFrame(trades),pd.DataFrame(curve)


def summarize(trades,curve,initial_capital):
    eq=curve.equity.astype(float); total=eq.iloc[-1]/initial_capital-1
    years=(pd.to_datetime(curve.date.iloc[-1])-pd.to_datetime(curve.date.iloc[0])).days/365.25
    cagr=(eq.iloc[-1]/initial_capital)**(1/years)-1 if years>0 and eq.iloc[-1]>0 else np.nan
    dd=(eq/eq.cummax()-1).min()
    if len(trades):
        return {'trades':len(trades),'win_rate':float((trades.net_return>0).mean()),'mean_trade_net':float(trades.net_return.mean()),'median_trade_net':float(trades.net_return.median()),'avg_holding_days':float(trades.holding_days.mean()),'total_return':float(total),'cagr':float(cagr),'max_drawdown':float(dd),'final_equity':float(eq.iloc[-1]),'touched8_rate':float(trades.touched8.mean()),'close8_rate':float(trades.close8_confirmed.mean()),'mean_mfe':float(trades.mfe_pct.mean()),'mean_mae':float(trades.mae_pct.mean()),'max_positions':int(curve.positions.max()),'first_trade':str(pd.to_datetime(trades.entry_date).min().date()),'last_trade':str(pd.to_datetime(trades.exit_date).max().date()),'exit_reasons':trades.exit_reason.value_counts().to_dict()}
    return {'trades':0,'total_return':float(total),'cagr':float(cagr),'max_drawdown':float(dd),'final_equity':float(eq.iloc[-1])}


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--csv',default=os.path.join(HERE,'historique_atlantique_v12.csv')); ap.add_argument('--out',default=HERE); ap.add_argument('--trail-pct',type=float,default=.10); ap.add_argument('--save-features',action='store_true'); args=ap.parse_args()
    f=make_features(args.csv)
    if args.save_features: f.to_pickle(os.path.join(args.out,'alpha_momentum_v11_features.pkl'))
    summaries=[]
    for v in ['V1','V1.1']:
        tr,cu=simulate_portfolio(f,v,trail_pct=args.trail_pct,include_reclaim=False)
        tr.to_csv(os.path.join(args.out,f'alpha_momentum_{v.replace(".","_")}_trades.csv'),index=False)
        cu.to_csv(os.path.join(args.out,f'alpha_momentum_{v.replace(".","_")}_equity.csv'),index=False)
        summaries.append({'variant':v,'trail_pct':args.trail_pct if v=='V1.1' else None,**summarize(tr,cu,15000.)})
    pd.DataFrame(summaries).to_csv(os.path.join(args.out,'alpha_momentum_v1_vs_v11_portfolio.csv'),index=False)
    # Candidate universe latest signal and watch list, for app integration review.
    latest=f.sort_values('date').groupby('ticker',as_index=False).tail(1).copy()
    latest['decision']=np.select([latest.entry_v1,latest.entry_reclaim,latest.watch_preaccel],['SIGNAL_V1','SURVEILLANCE_REPRISE_MM20','SURVEILLANCE_PREACCELERATION'],default='AUCUN_SIGNAL')
    latest.sort_values(['alpha_momentum_score'],ascending=False).to_csv(os.path.join(args.out,'alpha_momentum_v11_latest_universe.csv'),index=False)
    with open(os.path.join(args.out,'alpha_momentum_v11_summary.json'),'w') as fp: json.dump({'strategy':'Alpha Momentum V1.1','status':'research_only','benchmark':'^STOXX50E','initial_capital_eur':15000,'line_size_eur':1500,'max_positions':10,'fee_per_side_pct':0.15,'include_reclaim_entry':False,'trail_pct':args.trail_pct,'profit_floor_pct':0.003,'summaries':summaries},fp,indent=2)
    print(pd.DataFrame(summaries).to_string(index=False))
    week=pd.DataFrame({'date':sorted(f.date.unique())}); week['week']=pd.to_datetime(week.date).dt.to_period('W-FRI'); sig=set(week.groupby('week').date.max()); w=f[f.date.isin(sig)]
    print('features',f.shape,'dates',f.date.min(),f.date.max(),'tickers',f.ticker.nunique(),'weekly V1 signals',int(w.entry_v1.sum()),'weekly reclaim signals',int(w.entry_reclaim.sum()),'watchlist signals',int(w.watch_preaccel.sum()))
if __name__=='__main__': main()
