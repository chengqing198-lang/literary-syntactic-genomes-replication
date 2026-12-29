"""Refit the normalized Piotrowski–Altmann curves with the study's grid and analytic Jacobians."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.optimize import least_squares

D = Path(__file__).resolve().parents[1] / "data"

def terms(t,k,s,h):
 a=2*np.log(9)
 return dict(t50_lex=t,k_lex=k,t50_syn=s,k_syn=h,Delta_t50=s-t,Delta_k=h-k,rate_ratio=h/k,tau_lex=a/k,tau_syn=a/h,Delta_tau=a/h-a/k)
def startgrid(year):
 ts=np.unique(np.r_[np.arange(1500,1960,10),np.arange(1875,1941,2),year,year+.5])
 ks=np.array([.002,.009,.025,.05,.1,.2,.5,1.,1.98])
 p=expit(ks[:,None,None]*(year-ts[:,None]))
 return ts,ks,p.reshape(-1,len(year))
def starts(year,Y,W):
 ts,ks,p=startgrid(year)
 costs=np.stack([W@(p*p).T-2*(W*r)@p.T for r in Y]).reshape(len(Y),len(W),len(ks),len(ts))
 def pick(c):
  i=c.reshape(len(W),-1).argmin(1);return ts[i%len(ts)],ks[i//len(ts)]
 if len(Y)==1:return np.stack(pick(costs[0]),1)
 j=costs.min(3).sum(0).argmin(1);ix=np.arange(len(j))
 l,r=ts[costs[:,ix,j].argmin(-1)]
 return np.column_stack([*pick(costs.sum(0)),l,r,ks[j],*pick(costs[0]),*pick(costs[1])])
def single(t,y,w,start,free=False):
 a=np.sqrt(w)
 def fun(x,jac=False):
  p=expit(x[1]*(t-x[0]));c,C=x[2:] if free else (0,1)
  if jac:
   d=C*p*(1-p)*a
   J=np.column_stack([-x[1]*d,(t-x[0])*d])
   return np.column_stack([J,a,a*p]) if free else J
  return (c+C*p-y)*a
 bounds=([1300,.0001],[2150,2])
 if free:bounds=([1300,.0001,-np.inf,-np.inf],[2150,2,np.inf,np.inf])
 return least_squares(fun,start,jac=lambda x:fun(x,True),bounds=bounds,x_scale='jac',max_nfev=1200,gtol=1e-11)
def fit(t,y,w,S):
 a=np.sqrt(w)
 def joint(x,jac=False):
  l,r,k=x;p=expit(k*(t-np.array([l,r])[:,None]))
  if jac:
   d=p*(1-p)*a;J=np.zeros((2,len(t),3))
   J[0,:,0]=-k*d[0];J[1,:,1]=-k*d[1];J[:,:,2]=d*(t-np.array([l,r])[:,None]);return J.reshape(-1,3)
  return ((p-y)*a).ravel()
 v=single(t,y.mean(0),w,S[:2]);u,k=v.x
 def shared(x):
  return least_squares(joint,x,jac=lambda x:joint(x,True),bounds=([1300,1300,.0001],[2150,2150,2]),x_scale='jac',max_nfev=2000,ftol=1e-7)
 m=shared(S[2:5]);q0=((a*(expit(k*(t-u))-y))**2).sum()
 if 2*m.cost>q0:m=shared([u,u,k])
 l,r,h=m.x
 fs=[]
 for j,x in enumerate([l,r]):
  g=single(t,y[j],w,S[5+2*j:7+2*j])
  if g.cost*2>((a*(expit(h*(t-x))-y[j]))**2).sum():g=single(t,y[j],w,[x,h])
  fs.append(g)
 if not all(o.success for o in [v,m,*fs]):
  if not m.success:m=least_squares(joint,m.x,jac=lambda x:joint(x,True),bounds=([1300,1300,.0001],[2150,2150,2]),x_scale=[20,20,.1],ftol=1e-6,max_nfev=3000);l,r,h=m.x
  for j,o in enumerate(fs):
   if not o.success:fs[j]=single(t,y[j],w,o.x)
  assert all(o.success for o in [v,m,*fs])
 q=[q0,2*m.cost,2*sum(o.cost for o in fs)]
 assert max(np.diff(q))<1e-6
 return [terms(u,k,u,k),terms(l,h,r,h),terms(*fs[0].x,*fs[1].x)],q


def refit():
    if not __debug__:
        raise RuntimeError("Use Python with assertions enabled")
    def read(name):
        return pd.read_csv(D / ("ql_" + name + ".csv"), float_precision="round_trip")
    q = read("chinese_progression")
    assert len(q) == q.id.nunique() == 79 and q.author.nunique() == 48
    w = 1 / q.groupby("author").id.transform("size").to_numpy()
    t = q.year.to_numpy(float)
    models = read("piotrowski_altmann_fits")
    intervals = read("piotrowski_altmann_intervals")
    for pair, cols in [("scalar", ["lex_scalar", "syn_ModToStem"]), ("profile", ["lex_F36", "syn_TrackI"])]:
        y = q[cols].to_numpy().T
        assert y.min() < 0 and y.max() > 1
        params, rss = fit(t, y, w, starts(t, y, w[None])[0])
        rows = models[(models.start == 1522) & (models.weight == "author") & (models.pair == pair)]
        assert len(rows) == 3 and np.all(np.diff(rss) <= 1e-6)
        for j, values in enumerate(params):
            row = rows[rows.model == f"M{j}"].iloc[0]
            np.testing.assert_allclose([*values.values(), rss[j]], [row[k] for k in values] + [row.rss],
                                       atol=1e-8, rtol=1e-10)
            bounds = intervals[(intervals.start == 1522) & (intervals.pair == pair) &
                               (intervals.model == row.model)].set_index("term")
            np.testing.assert_allclose(bounds.loc[list(values), "estimate"], list(values.values()), atol=1e-8)
            assert (bounds.lo <= bounds.hi).all()
        r = params[2]
        obs = [round(r[k], 2) for k in ("t50_lex", "t50_syn", "Delta_t50", "rate_ratio")]
        assert obs == ([1880.95, 1907.99, 27.04, 4.87] if pair == "scalar" else [1906.76, 1907.47, .71, 1.57])
        if pair == "profile":
            assert round(r["k_lex"], 5) == .17115 and round(r["k_lex"], 4) == .1711
            assert round(r["k_syn"], 4) == .2694 and round(r["Delta_k"], 4) == .0983
        print(f"{pair} M2 midpoints {obs[0]:.2f}, {obs[1]:.2f}, gap {obs[2]:+.2f} yr, ratio {obs[3]:.2f}x, "
              f"k {r['k_lex']:.5f} ({r['k_lex']:.4f}), {r['k_syn']:.4f}, Delta_k {r['Delta_k']:+.4f}")


if __name__ == "__main__":
    refit()
