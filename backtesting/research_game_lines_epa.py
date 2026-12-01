"""
Research script (2026-12-01): EPA/QB/rest game model vs the market, walk-forward.
Needs free nflverse play-by-play parquet files (pip install pyarrow scikit-learn scipy):
  https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_{year}.parquet
for 2013-2026, saved in $PBP_DIR (default /tmp/pbp). Results are copied into
backtesting/backtest_game_lines.py (EPA_MODEL). Verdict: no edge over the closing line.
Usage: PBP_DIR=/tmp/pbp python backtesting/research_game_lines_epa.py
"""
import os
REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
PBP_DIR = os.environ.get("PBP_DIR", "/tmp/pbp")
WORK = os.environ.get("WORK_DIR", "/tmp")

# ---- step 1: per team-game EPA from play-by-play ----
import pandas as pd, glob
cols=['game_id','season','week','season_type','posteam','defteam','epa','success','pass','rush','qb_dropback','passer_player_id','play_type','wp','half_seconds_remaining','qtr','score_differential']
out=[]
for f in sorted(glob.glob(os.path.join(PBP_DIR,'play_by_play_*.parquet'))):
    p=pd.read_parquet(f,columns=cols)
    p=p[p.play_type.isin(['pass','run'])&p.epa.notna()&p.posteam.notna()]
    p['neutral']=(p.wp.between(0.2,0.8))
    g=p.groupby(['game_id','season','week','season_type','posteam','defteam'])
    a=g.agg(plays=('epa','size'),epa=('epa','mean'),sr=('success','mean'))
    a['pass_epa']=p[p['pass']==1].groupby(['game_id','season','week','season_type','posteam','defteam']).epa.mean()
    a['rush_epa']=p[p['rush']==1].groupby(['game_id','season','week','season_type','posteam','defteam']).epa.mean()
    a['n_epa']=p[p.neutral].groupby(['game_id','season','week','season_type','posteam','defteam']).epa.mean()
    qb=p[p.qb_dropback==1].groupby(['game_id','posteam']).passer_player_id.agg(lambda s:s.value_counts().index[0] if s.notna().any() else None)
    a=a.reset_index().merge(qb.rename('qb').reset_index(),on=['game_id','posteam'],how='left')
    out.append(a); print(f,len(a))
pd.concat(out).to_csv(os.path.join(WORK,'team_games.csv'),index=False)

# ---- step 2: pregame features (prior games only) ----
import pandas as pd, numpy as np, sys
sys.path.insert(0,REPO)
from models.elo_baseline import EloRatings
S=pd.read_csv(os.path.join(REPO,'data','raw','schedules.csv'))
S=S[S.game_type.isin(['REG','WC','DIV','CON','SB'])].sort_values(['season','week','gameday','gametime']).reset_index(drop=True)
T=pd.read_csv(os.path.join(WORK,'team_games.csv'))
fix={'OAK':'LV','SD':'LAC','STL':'LA','LAR':'LA'}
for c in ['posteam','defteam']: T[c]=T[c].replace(fix)
for c in ['home_team','away_team']: S[c]=S[c].replace(fix)
T=T.set_index(['game_id','posteam'])
HL=8  # games half-life
state={}  # team -> dict of ewm values
qbst={}   # qb -> ewm pass epa
def ew(old,new,w):
    return new if old is None or np.isnan(old) else old*(1-w)+new*w
W=1-0.5**(1/HL)
rows=[]; elo=EloRatings(); last_season=None
def regress(d,f=0.5):
    return {k:(v*f if isinstance(v,float) else v) for k,v in d.items()}
for _,g in S.iterrows():
    if g.season!=last_season:
        if last_season is not None:
            elo.regress_to_mean()
            for t in state: state[t]={k:(v*0.6 if k not in ('n','qb') else (0 if k=='n' else v)) for k,v in state[t].items()}
            for q in qbst: qbst[q]=qbst[q]*0.7
        last_season=g.season
    h,a=g.home_team,g.away_team
    r=dict(game_id=g.game_id,season=g.season,week=g.week,gt=g.game_type,home=h,away=a,result=g.result,spread=g.spread_line,
           hml=g.home_moneyline,aml=g.away_moneyline,total=g.total_line,div=g.div_game,
           rest_diff=(g.home_rest-g.away_rest) if pd.notna(g.home_rest) else 0,
           elo_diff=elo.get(h)-elo.get(a),neutral=int(g.location=='Neutral'))
    for side,t,o in (('h',h,a),('a',a,h)):
        s=state.get(t,{})
        for k in ['off','def','opass','orush','dpass','drush','n']:
            r[f'{side}_{k}']=s.get(k,0.0)
        # QB of this game (known pregame as listed starter; use actual game QB as proxy)
        qb=g.home_qb_id if side=='h' else g.away_qb_id
        qb=qb if isinstance(qb,str) else None
        r[f'{side}_qb_epa']=qbst.get(qb,np.nan)
        r[f'{side}_qb_new']=int(qb is not None and s.get('qb')!=qb)
    rows.append(r)
    # update after game
    if pd.isna(g.result): continue
    elo.update(h,a,g.home_score,g.away_score)
    for t,o in ((h,a),(a,h)):
        if (g.game_id,t) not in T.index: continue
        x=T.loc[(g.game_id,t)]; y=T.loc[(g.game_id,o)] if (g.game_id,o) in T.index else None
        s=state.setdefault(t,{})
        s['off']=ew(s.get('off'),x.epa,W); s['opass']=ew(s.get('opass'),x.pass_epa,W); s['orush']=ew(s.get('orush'),x.rush_epa,W)
        if y is not None:
            s['def']=ew(s.get('def'),y.epa,W); s['dpass']=ew(s.get('dpass'),y.pass_epa,W); s['drush']=ew(s.get('drush'),y.rush_epa,W)
        s['n']=s.get('n',0)+1; s['qb']=(g.home_qb_id if t==h else g.away_qb_id)
        q=s['qb']
        if isinstance(q,str) and pd.notna(x.pass_epa): qbst[q]=ew(qbst.get(q),x.pass_epa,W*0.8)
D=pd.DataFrame(rows)
D.to_csv(os.path.join(WORK,'games_feat.csv'),index=False); print(D.shape); 

# ---- step 3: walk-forward test vs the market ----
import pandas as pd, numpy as np
from sklearn.linear_model import Ridge, LogisticRegression
from scipy.stats import norm
D=pd.read_csv(os.path.join(WORK,'games_feat.csv'))
D=D[D.result.notna()&D.spread.notna()&D.hml.notna()].copy()
def imp(ml): return np.where(ml<0,-ml/(-ml+100),100/(ml+100))
ph,pa=imp(D.hml),imp(D.aml); D['mkt_p']=ph/(ph+pa)
D['home_win']=(D.result>0).astype(float); D.loc[D.result==0,'home_win']=0.5
for k in ['qb_epa']:
    for s in 'ha': D[f'{s}_{k}']=D[f'{s}_{k}'].fillna(D[f'{s}_opass']-0.05)
D['hfa']=1-D.neutral
D['off_d']=D.h_off-D.a_off; D['def_d']=D.h_def-D.a_def
D['qb_d']=D.h_qb_epa-D.a_qb_epa; D['qbnew_d']=D.h_qb_new-D.a_qb_new
D['pass_mu']=(D.h_opass-D.a_dpass)-(D.a_opass-D.h_dpass)
D['rush_mu']=(D.h_orush-D.a_drush)-(D.a_orush-D.h_drush)
D['early']=((D.h_n<3)|(D.a_n<3)).astype(int)
F=['elo_diff','off_d','def_d','qb_d','qbnew_d','rest_diff','hfa','div','pass_mu','rush_mu']
SIG=13.5
res=[]
for yr in range(2018,2027):
    for wk in (range(1,23) if yr==2026 else [None]):
        tr=D[(D.season<yr)|((D.season==yr)&(D.week<wk))] if wk else D[D.season<yr]
        te=D[(D.season==yr)&(D.week==wk)] if wk else D[D.season==yr]
        if len(te)==0: continue
        m=Ridge(alpha=1.0).fit(tr[F],tr.result)
        mm=Ridge(alpha=1.0).fit(tr[F+['spread']],tr.result)
        t=te.copy(); t['pred']=m.predict(te[F]); t['pred_mk']=mm.predict(te[F+['spread']])
        # elo only
        me=Ridge().fit(tr[['elo_diff','hfa']],tr.result); t['pred_elo']=me.predict(te[['elo_diff','hfa']])
        res.append(t)
R=pd.concat(res)
def ll(p,y): p=np.clip(p,1e-4,1-1e-4); return -np.mean(y*np.log(p)+(1-y)*np.log(1-p))
R=R[R.home_win!=0.5]
print('games',len(R))
for name,col in [('market spread','spread'),('model (no market)','pred'),('elo only','pred_elo'),('model+market','pred_mk')]:
    p=norm.cdf(R[col]/SIG) if col!='spread' else R.mkt_p
    acc=((R[col]>0)==(R.result>0)).mean() if col!='spread' else ((R.mkt_p>0.5)==(R.result>0)).mean()
    mae=(R[col]-R.result).abs().mean()
    print(f'{name:20s} winner acc {acc:.3f}  logloss {ll(p,R.home_win):.4f}  margin MAE {mae:.2f}')
# ATS
A=R[R.result!=R.spread].copy()
A['cover']=(A.result>A.spread).astype(int)
for col in ['pred','pred_mk','pred_elo']:
    A['edge']=A[col]-A.spread
    for th in [0,1,2,3,4,5]:
        s=A[A.edge.abs()>=th]; hit=((s.edge>0)==(s.cover==1)).mean()
        print(f'ATS {col:9s} |edge|>={th}: n={len(s):5d} hit {hit:.3f}')
    print('  by season (all bets):',A.assign(h=((A.edge>0)==(A.cover==1))).groupby('season').h.mean().round(3).to_dict())
R.to_csv(os.path.join(WORK,'wf_preds.csv'),index=False)
