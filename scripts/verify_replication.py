"""Offline regression tests for the published estimates. Run with python -B."""
import hashlib, json, random, statistics, tempfile
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
import pymupdf
from scipy.stats import binomtest
from threadpoolctl import threadpool_limits
import reproduce_analyses_and_figures as analysis
from syntactic_genome_tokenizer import CJK_SENT_END_RE, tokenize_cjk_sentence_to_ids, tok_id

root=Path(__file__).resolve().parents[1]
data=root/'data'
if not __debug__: raise RuntimeError('Assertions must be enabled')

def table(n):
    return pd.read_csv(data/(n+'.csv'))

def report(n):
    return json.loads((data/(n+'.json')).read_text('utf8'))

def sums():
    lines=(root/'SHA256SUMS.txt').read_text('utf8').splitlines()
    names=set()
    for line in lines:
        h,name=line.split('  ',1)
        p=(root/name).resolve()
        assert root in p.parents and name not in names
        assert hashlib.sha256(p.read_bytes()).hexdigest()==h,name
        names.add(name)
    return len(names)

def tokenizer():
    cases=report('counterexample')
    assert len(cases)==3
    for case in cases:
        ids=[[i for i,_ in tokenize_cjk_sentence_to_ids(s,tok_id) if i>=9]
             for s in CJK_SENT_END_RE.split(case['text']) if s]
        transitions=Counter(f'{i}->{j}' for row in ids for i,j in zip(row,row[1:]))
        assert case==dict(text=case['text'],ids=ids,transitions=sum(transitions.values()),nonzero=dict(transitions))

def inventory():
    a=table('Edition_inventory')
    assert len(a)==354 and a['Header verified'].eq(True).all()
    assert a.groupby('Language').Cluster.agg(['size','nunique']).values.tolist()==[[275,106],[79,48]]
    assert sorted(a.SHA256)==sorted(w['sha256'] for w in analysis.W)
    w,X=analysis.load()
    for k,n in zip(['F','I','II'],[50,1521,2209]):
        assert X[k].shape==(len(w),n)
        np.testing.assert_array_equal(X[k].sum(1),w[k+'_n'])
    g=w[(w.lang=='en')&(w.stream==analysis.N)]
    a,b=[set(g[g.era==k].author) for k in ('E3','E4')]
    assert (len(a),len(b),len(a&b))==(43,32,13)
    m=report('empirical_master_public')
    assert [m['design'][k] for k in ('works','outer_clusters','blocks')]==[354,154,21383]
    assert m['table_row_counts']=={f.stem:len(pd.read_csv(f)) for f in data.glob('*.csv')}

def historical(dest):
    analysis.reproduce(dest)
    for p in dest.glob('*.csv'):
        pd.testing.assert_frame_equal(pd.read_csv(p),table(p.stem),rtol=1e-7,atol=1e-11,obj=p.name)
    def result(n):return pd.read_csv(dest/(n+'.csv'))
    t=result('trend').query("metric=='sent_len_mean'")
    def coef(tag,adj,cut,key):
        return t[(t.stream==tag)&(t.adjust==adj)&(t.cut==cut)&(t.term==key)].iloc[0]
    a=coef(analysis.N,0,0,'century')
    assert [round(v,2) for v in [a.beta,a.lo,a.hi]]==[-12.22,-14.79,-9.64] and f'{a.p:.2e}'=='1.28e-15'
    assert round(coef(analysis.A,0,0,'century').beta,2)==-11.58
    d=coef(analysis.A,1,0,'dialogue')
    assert round(d.beta,2)==-10.58 and f'{d.p:.2e}'=='1.99e-05'
    j=coef(analysis.N,0,1914,'jump')
    assert (round(j.beta,2),round(j.p,3),round(j.delta_AICc,2))==(-.13,.908,3.85)
    assert round(coef(analysis.N,0,1800,'jump').delta_AICc,2)==-17.10
    e=result('epoch_dispersion').query("track=='I' and metric=='D_net'")
    assert (1000*e.estimate.tail(2)).round(3).tolist()==[1.202,1.561]
    c=result('epoch_contrasts').query("metric=='D_net' and contrast=='E4-E3'")
    assert (1000*c.estimate).round(3).tolist()==[.359,.384] and c.p_boot.round(3).tolist()==[.010,.002]
    v=json.loads((dest/'victorian_ci.json').read_text())
    for k,x in report('victorian_ci').items():np.testing.assert_allclose(v[k],x)
    assert (round(1000*v['estimate'],3),round(v['p_boot'],3))==(.057,.741)
    p=result('price').set_index(['metric','term'])
    assert [round(100*p.loc[key,'estimate'],2) for key in [('psi_cadence','turnover_share'),('psi_cadence','within_share'),('sent_len_mean','turnover_share')]]==[93.81,6.19,90.76]
    # External scientific prose estimates are reference values.
    assert (100*table('mirror').query("domain=='Science'").within).round(2).tolist()==[88.27,91.12]
    z=result('completion').query('exclude_news==False').set_index('layer')
    assert (100*z.loc[['scalar','I','II'],'estimate']).round(2).tolist()==[65.76,26.61,25.04]
    assert z.loc[['I','II'],'p_half'].round(3).tolist()==[.002,.001]
    g=result('grammar')
    for key,values in [('classical share',[44.74,31.84,25.12]),('Modifier to stem',[2.04,3.32,6.84]),('44 to 44',[25.96,23.17,14.29])]:
        assert (100*g[g.group==key].estimate.head(3)).round(2).tolist()==values
    return result('author_paired_logloss')

def prediction(a):
    r=report('held_out_prediction_summary')
    assert a.unit.nunique()==len(a)==r['n_independent_outer_units']==154
    assert r['leakage_label_flip_verified'] and r['leakage_drifted_units']==0
    rng=random.Random(20261229)
    for key,target in [('best_fixed',.274332),('equal_weight',.323877)]:
        gain=a[key]-a.candidate
        if key=='best_fixed':
            assert [(gain>0).sum(),(gain==0).sum(),(gain<0).sum()]==[115,0,39]
        x=gain.tolist()
        boot=sorted(statistics.fmean(x[rng.randrange(154)] for i in range(154)) for j in range(10000))
        h=r['advantage_vs_'+key]
        assert round(gain.mean(),6)==target==h['mean']
        assert [round(boot[j],6) for j in (250,9749)]==[h['ci_low'],h['ci_high']]

def permutations(n,rng):
    m=(n+4)//5
    raw=(rng.random((5000,m)).argsort(1)[:,:,None]*5+np.arange(5)).reshape(5000,-1)
    return (raw[raw<n].reshape(5000,n)+rng.integers(n,size=(5000,1)))%n

def breaks(x,orders,test):
    n=len(x)
    depth=x.sum(1)
    q=x/depth[:,None]
    G=q@q.T
    np.fill_diagonal(G,1-(1-G.diagonal())*depth/(depth-1))
    t=np.arange(n)-(n-1)/2
    H=np.eye(n)-1/n-np.outer(t,t)/(t@t)
    k=np.arange(int(np.ceil(.18*n-1e-9)),int(np.floor(.82*n+1e-9))+1)
    b=(np.arange(n)<k[:,None])@H
    b=b/np.linalg.norm(b,axis=1)[:,None]*np.sqrt(4/n)
    idx=np.argmin(abs(k/n-2/3))
    value=.5*b[idx]@G@b[idx]
    if not test:return value,None,None
    residual=H@G@H
    draws=[]
    for a in np.array_split(orders,50):
        y=residual[a[:,:,None],a[:,None,:]]
        draws.append(.5*((b@y)*b).sum(-1))
    null=np.concatenate(draws)
    return (value,*[(1+(u>=value-1e-14).sum())/5001 for u in (null[:,idx],null.max(1))])

def chapters():
    rng=np.random.default_rng(20261229)
    focal='pg24264'
    other='ws_005_5dd31915'
    g=table('work_metrics')
    controls=set(g[g.era.isin(['ZH1','ZH2'])].id)-{focal}
    peaks=table('chapter_peaks').query("stat=='T_break'").set_index(['id','track'])
    tests=table('hongloumeng_tests').query("stat=='T_break'").set_index('track')
    scores={}
    with np.load(data/'chapter_counts.npz') as X:
        for i in sorted(n[2:] for n in X.files if n.startswith('I_')):
            orders=permutations(len(X['I_'+i]),rng)
            for k in ['F','I']:
                test=i==focal or (i==other and k=='I')
                v,p,s=breaks(X[k+'_'+i],orders,test)
                scores[i,k]=v
                row=peaks.loc[(i,k)]
                np.testing.assert_allclose(v,row.value,atol=1e-13)
                if test:
                    np.testing.assert_allclose([p,s],[row.p_fixed,row.p_scan])
                    if i==other:assert (row.source,round(p,4),round(s,4))==(72,.0024,.0734)
                    else:
                        assert row.source==80
                        np.testing.assert_allclose([p,s],tests.loc[k,['p_fixed','p_scan']].astype(float))
                        assert (round(p,3),round(s,3))==({'F':(.077,.625),'I':(.138,.837)}[k])
    for k,target in [('F',34.6),('I',61.5)]:
        c=[v for (i,j),v in scores.items() if i in controls and j==k]
        rank=100*np.mean(np.array(c)<=scores[focal,k])
        assert len(c)==26 and round(rank,1)==target
        np.testing.assert_allclose(rank,tests.loc[k,'percentile_matched'])
    a=table('perturbations')
    b=a.groupby('id').I.mean()
    p=binomtest(int((b>0).sum()),len(b),.5,alternative='greater').pvalue
    r=report('punctuation_test')
    assert len(a)==1491 and a.pre_erased.eq(0).all() and p==r['sign_p']<.001
    assert f'{b.mean():.2e}'=='8.57e-05'
    np.testing.assert_allclose(b.mean(),r['mean']['I'])

def vectors():
    paths=list((root/'figures').glob('*.pdf'))
    assert len(paths)==2
    for path in paths:
        with pymupdf.open(path) as d:
            assert len(d)==1 and round(d[0].rect.width*25.4/72,2)==159.20
            assert not d[0].get_images() and not d[0].get_image_info()
            fonts=d[0].get_fonts()
            assert fonts and all('TimesNewRoman' in f[3] for f in fonts)

def main():
    import verify_ql_v1_1
    verify_ql_v1_1.main()
    count=sums()
    tokenizer()
    inventory()
    vectors()
    with threadpool_limits(1),tempfile.TemporaryDirectory(dir=root) as tmp:
        chapters()
        prediction(historical(Path(tmp)))
    print(f'REPLICATION_PASS | sha256_files={count} | works=354 | clusters=154 | gain=+0.274332 nats | drift=0/154 | controls=26 | vector_figures=2')

if __name__=='__main__':main()
