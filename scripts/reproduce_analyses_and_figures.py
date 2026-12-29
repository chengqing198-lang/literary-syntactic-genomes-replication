from pathlib import Path
import sys, re, json, hashlib, os
from collections import Counter
import numpy as np
from syntactic_genome_tokenizer import (CJK_CHAR_RE as han, CJK_SENT_END_RE as zend,
    effective_word_count, tokenize_cjk_sentence_to_ids as encode, tok_id as tok,
    TOKEN_RE as TOKEN, CHANNELS_12 as channels)
root=Path(__file__).resolve().parents[1]
D=root/'data'
R=root/'reproduced'
manifest=D/'bilingual_literary_manifest.json'
M=json.loads(manifest.read_text('utf8'))
W=M['en_works']+M['zh_works']
edits=[dict(source_id='edition_'+p[f'edition_{i}_id'],lang='zh',path=p[f'edition_{i}_path'],sha256=p[f'edition_{i}_sha256']) for p in M['zh_edition_invariance_pairs'] for i in 'ab']
seed=20261229
A,N,P='all_prose','narration_only','particle_neutral_narration'
def save(path,obj):
    Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False,default=lambda a:a.tolist())+'\n','utf8')
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
import pandas as pd
from scipy.special import softmax
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
def load():
    with np.load(D/'work_profiles.npz') as f:
        return pd.read_csv(D/'work_metrics.csv'),dict(f)
def csv(name,rows):
    a=pd.DataFrame(rows)
    a.to_csv(R/(name+'.csv'),index=False,lineterminator='\n')
    return a
def prob(a):return a/np.maximum(1,a.sum(-1,keepdims=True))
import statsmodels.api as sm
from scipy.stats import t as student
from itertools import combinations
B=2000
def summary(a):
    lo,hi=np.nanpercentile(a[1:],[2.5,97.5],axis=0)
    p=np.minimum(1,2*(1+np.minimum((a[1:]>=0).sum(0),(a[1:]<=0).sum(0)))/(B+1))
    return dict(estimate=a[0],lo=lo,hi=hi,p_boot=p)
def model(w):
    rows=[];ribbons=[]
    for stream in [A,N]:
        z=w[(w.stream==stream)&(w.lang=='en')]
        x=(z.year-1850)/100
        for metric in ['sent_len_mean','psi_cadence']:
            for adjust in [0,1]:
                for cut in [0,1914]+(list(range(1800,1921,5)) if stream==N else []):
                    d=pd.DataFrame(dict(intercept=1,century=x))
                    if adjust:d['dialogue']=z.dialogue_share
                    if cut:
                        d['jump']=(z.year>=cut).astype(float)
                        d['hinge']=(z.year-cut).clip(lower=0)/100
                    fit=sm.OLS(z[metric],d).fit(cov_type='cluster',cov_kwds={'groups':z.author},use_t=True)
                    k=len(d.columns)+1
                    ic=fit.aic+2+2*k*(k+1)/(len(z)-k-1)
                    if not cut:base=ic
                    for key in d:
                        ci=fit.conf_int().loc[key]
                        rows.append(dict(stream=stream,metric=metric,adjust=adjust,cut=cut,term=key,beta=fit.params[key],lo=ci.iloc[0],hi=ci.iloc[1],p=fit.pvalues[key],AICc=ic,delta_AICc=ic-base))
                    if not cut and not adjust and metric=='sent_len_mean':
                        yr=np.arange(1719,1929);D=np.c_[np.ones(len(yr)),(yr-1850)/100]
                        y=D@fit.params.values
                        err=student.ppf(.975,z.author.nunique()-1)*np.sqrt(((D@fit.cov_params().values)*D).sum(1))
                        ribbons.extend(dict(stream=stream,year=j,y=a,lo=a-e,hi=a+e) for j,a,e in zip(yr,y,err))
    csv('trend',rows);csv('ribbons',ribbons)
def pairs(z,k):
    f=np.load(D/f'pairs_{z.lang.iloc[0]}_{z.stream.iloc[0]}_{k}.npz')
    ix=pd.Index(f['ids']).get_indexer(z.id)
    assert min(ix)>=0
    return {name:f[name][np.ix_(ix,ix)] for name in ['D_XY','D_net','JSD_M']}
def cells(z,mat):
    a=np.unique(z.author)
    m=(a[:,None]==z.author.to_numpy()).astype(float)
    m=prob(m)
    out={}
    for k,d in mat.items():
        q=m@d@m.T
        cross=d.copy();np.fill_diagonal(cross,0)
        w=1-(m*m).sum(1)
        np.fill_diagonal(q,np.where(w>0,(m@cross*m).sum(1)/np.maximum(w,1e-10),q.diagonal()))
        out[k]=q
    return a,out
def disp(m,W):
    u=prob(W);den=1-(u*u).sum(1)
    cross={name:((u@q*u).sum(1)-(u*u)@q.diagonal())/den for name,q in m.items()}
    cross['F_ST_author']=1-u@m['D_XY'].diagonal()/cross['D_XY']
    return cross
def english(z,X):
    rows=[];diff=[];poles=[]
    z=z.copy()
    rng=np.random.default_rng(seed)
    au=np.unique(z.author)
    weights=np.vstack([np.ones(len(au)),rng.multinomial(len(au),np.ones(len(au))/len(au),size=B)])
    for track in ['I','II']:
        values={}
        for era,g in z.groupby('era'):
            a,m=cells(g,pairs(g,track))
            w=weights[:,np.searchsorted(au,a)]
            for metric,v in disp(m,w).items():
                rows.append(dict(track=track,era=era,n=len(a),metric=metric,**summary(v)))
                values.setdefault(metric,{})[era]=v
        for metric,v in values.items():
            for i,j in combinations(v,2):
                diff.append(dict(track=track,metric=metric,contrast=j+'-'+i,**summary(v[j]-v[i])))
    csv('epoch_dispersion',rows);csv('epoch_contrasts',diff)
    for a in ['Ernest Hemingway','Sherwood Anderson','John Dos Passos','F. Scott Fitzgerald','Sinclair Lewis','James Joyce','Virginia Woolf','William Faulkner','Gertrude Stein','Henry James']:
        g=z[(z.author==a)&(z.era==('E3' if a=='Henry James' else 'E4'))]
        fields=['sent_len_mean','psi_cadence','subordinate_clause_rate','comma_clause_density']
        poles.append(dict(author=a,works=len(g),era='E3' if a=='Henry James' else 'E4',**g[fields].mean().to_dict()))
    csv('poles',poles)
    # Joint transition PCs with deterministic loading sign
    q=np.column_stack([prob(X[k][z.index]) for k in ['I','II']])
    q-=q.mean(0)
    u,s,v=np.linalg.svd(q,full_matrices=False)
    z[['PC1','PC2']]=u[:,:2]*s[:2]*np.sign(v[np.arange(2),np.abs(v[:2]).argmax(1)])
    csv('pc_scores',z[['id','era','author','PC1','PC2']])
    np.savez(R/'pc_axes.npz',loadings=v[:2],fraction=s[:2]**2/(s@s))
    fields=['sent_len_mean','psi_cadence','PC1','PC2']
    a,b=[z[z.era==e].groupby('author')[fields].mean() for e in ['E3','E4']]
    shared=a.index.intersection(b.index)
    assert sorted(shared)==sorted(M['en_1914_bridge_authors'])
    outs=a.index.difference(shared);ins=b.index.difference(shared)
    def wt(n):return np.vstack([np.ones(n),rng.multinomial(n,np.ones(n)/n,size=B)])
    c=wt(len(shared))
    pre=c@a.loc[shared].values;post=c@b.loc[shared].values
    within=(post-pre)*(.5/len(a)+.5/len(b))
    entry=wt(len(ins))@b.loc[ins].values/len(b)
    leave=-wt(len(outs))@a.loc[outs].values/len(a)
    reweight=(post+pre)*(.5/len(b)-.5/len(a))
    total=(post/len(b)-pre/len(a))+entry+leave
    turnover=entry+leave+reweight
    assert np.allclose(total,within+turnover)
    csv('bridge_contributions',((b.loc[shared]-a.loc[shared])*(.5/len(a)+.5/len(b))).reset_index())
    csv('price',[dict(metric=key,term=name,**summary(v[:,j])) for j,key in enumerate(fields) for name,v in dict(delta=total,within=within,entry=entry,exit=leave,reweight=reweight,turnover=turnover,within_share=within/total,turnover_share=turnover/total).items()])
    csv('mirror',[dict(domain='English fiction',period='E3 to E4',authors=13,metric=key,within=within[0,j]/total[0,j],turnover=turnover[0,j]/total[0,j],source='Anglophone fiction corpus (275 novels, 106 authors)') for j,key in enumerate(fields)]+[dict(domain='Science',period='2016-2022 vs 2024-2026',authors=4024,metric=k,within=f,turnover=1-f,source='Cross-domain scientific prose benchmark (55,841 author-paper links)') for k,f in [('cadence',.8827),('lexical',.9112)]])
    # Victorian pseudo-break: shift in author dispersion, paired across repeat authors
    a=z[z.year.between(1837,1895)].copy()
    u,v=[cells(g,pairs(g,'I')) for _,g in a.groupby(a.year>=1860)]
    d=[disp(m,weights[:,np.searchsorted(au,names)])['D_net'] for names,m in [u,v]]
    test=summary(d[1]-d[0]);save(R/'victorian.json',dict(estimate=test['estimate'],p_value=test['p_boot']))
    save(R/'victorian_ci.json',test)
def chinese(z,X):
    results=[];grams=[];dist=[];shifts=[];centroids={}
    for excluded in [False,True]:
        rng=np.random.default_rng(seed)
        q=z[~z.id.str.startswith('ws_m4_02_0_')] if excluded else z
        for layer,k,tag in [('scalar','F',N),('F','F',N),('I','I',P),('II','II',P),('I_raw','I',N),('II_raw','II',N)]:
            g=q[q.stream==tag]
            x=g[['classical_particle_share']].values if layer=='scalar' else prob(X[k][g.index,:36 if k=='F' else None])
            weights=[]
            for era,d in g.groupby('era'):
                authors=np.unique(d.author);n=len(authors)
                m=prob(((authors[:,None]==g.author.to_numpy())&(g.era.to_numpy()==era)).astype(float))
                weights.append(prob(np.vstack([np.ones(n),rng.multinomial(n,np.ones(n)/n,size=B)]))@m)
            a,b,c=[w@x for w in weights]
            axis=c-a
            proj=((b-a)*axis).sum(1)/(axis*axis).sum(1)
            results.append(dict(layer=layer,exclude_news=excluded,**summary(proj),late=1-proj[0],late_lo=1-np.quantile(proj[1:],.975),late_hi=1-np.quantile(proj[1:],.025),p_half=summary(proj-.5)['p_boot']))
            if excluded:continue
            centroids[layer]=np.array([u[0] for u in [a,b,c]])
            if layer=='scalar':
                for j,m in enumerate([a,b,c]):grams.append(dict(group='classical share',era=j+1,**summary(m[:,0])))
            if layer in ['F','I','II']:
                for metric,D in pairs(g,k).items():
                    if metric=='D_XY':continue
                    # Short works have undefined self distances. Within-epoch contrast uses distinct authors only.
                    different=g.author.to_numpy()[:,None]!=g.author.to_numpy()
                    def avg(u,v):
                        return ((u@np.nan_to_num(D*different))*v).sum(1)/((u@different)*v).sum(1)
                    within=[avg(w,w) for w in weights]
                    for i,j in combinations(range(3),2):
                        raw=avg(weights[i],weights[j]);excess=raw-.5*(within[i]+within[j])
                        for term,t in dict(raw=raw,excess=excess,within_from=within[i],within_to=within[j]).items():
                            dist.append(dict(layer=layer,metric=metric,pair=f'{i+1}{j+1}',term=term,**summary(t)))
            if layer!='I':continue
            left,right=np.indices((39,39)).reshape(2,-1)+9
            groups={'Modifier to stem':np.isin(left,[40,41])&np.isin(right,[43,44,45]),'Modifier to head':np.isin(left,[40,41])&np.isin(right,[45,46]),'Head stack':np.isin(left,[45,46])&np.isin(right,[45,46]),'Framing':np.isin(left,[16,19,20]),'Passive proxy':(left==23)&np.isin(right,[36,37]),'44 to 44':(left==44)&(right==44),'43 to 44':(left==43)&(right==44)}
            for name,mask_ in groups.items():
                for j,m in enumerate([a,b,c,b-a,c-b,c-a]):
                    grams.append(dict(group=name,era=j+1,**summary(m[:,mask_].sum(1))))
            for pair,v in [('12',b-a),('23',c-b),('13',c-a)]:
                for j in np.argsort(-np.abs(v[0]))[:50]:
                    shifts.append(dict(pair=pair,src=left[j],dst=right[j],ZH1=a[0,j],ZH2=b[0,j],ZH3=c[0,j],**summary(v[:,j])))
    np.savez(R/'zh_centroids.npz',**centroids)
    csv('completion',results);csv('grammar',grams);csv('transition_shifts',shifts);csv('zh_distances',dist)
def predict(x,K,y,tr,te,L):
    a=x[tr];std=a.std(0);std[std<1e-12]=1
    b=(x[te]-a.mean(0))/std;a=(a-a.mean(0))/std
    labels=np.eye(L)[y[tr]];prior=labels.mean(0)
    U=a@a.T;V=b@a.T
    for m in K:
        g=m[np.ix_(tr,tr)];h=m[np.ix_(te,tr)]
        c=g.mean(0)-g.mean()
        g=g-g.mean(1,keepdims=True)-c
        h=h-h.mean(1,keepdims=True)-c
        scale=6/g.diagonal().mean()
        U+=g*scale;V+=h*scale
    probs=[]
    for lam in [100.,10.,1.,.1]:
        fit=V@np.linalg.solve(U+np.eye(len(U))*lam,labels-prior)+prior
        probs.append(softmax(3*fit,axis=1))
    mu=labels.T@a/labels.sum(0)[:,None]
    scores=-.5*(b[:,:,None]-mu.T)**2+np.log((labels.sum(0)+1)/(len(a)+L))
    probs.extend(softmax(scores,axis=2).transpose(1,0,2))
    probs.append(softmax(scores.mean(1),axis=1))
    return np.array(probs)
def cv():
    w,X=load();rng=np.random.default_rng(seed)
    for scenario in ['normal','scrambled']:
        decisions={};rows=[]
        for lang,stream in [('en',N),('zh',P)]:
            g=w[(w.lang==lang)&(w.stream==stream)&~w.id.str.startswith('edition')]
            names,y=np.unique(g.era,return_inverse=True)
            x=g[channels].values;K=[]
            for k in ['I','II']:
                p=prob(X[k][g.index]);K.append(p@p.T)
            group=g.author.values
            for author in sorted(set(group)):
                key=lang+'_'+author
                tr=np.flatnonzero(group!=author);te=np.flatnonzero(group==author)
                assert set(group[tr]).isdisjoint(group[te])
                labels=y.copy()
                if scenario=='scrambled':labels[te]=(labels[te]+rng.integers(1,len(names),len(te)))%len(names)
                losses=[]
                for t,h in GroupKFold(4).split(x[tr],groups=group[tr]):
                    s,v=tr[t],tr[h]
                    assert set(group[s]).isdisjoint(group[v])
                    probs=predict(x,K,labels,s,v,len(names))
                    ll=-np.log(probs[:,np.arange(len(v)),labels[v]].clip(1e-15))
                    losses.extend(ll[:,group[v]==a].mean(1) for a in np.unique(group[v]))
                l=np.mean(losses,axis=0)
                i=l[:4].argmin();j=l[4:16].argmin()
                pred=predict(x,K,labels,tr,te,len(names))[[i,j+4,16]]
                decisions[key]=dict(ridge=[100,10,1,.1][i],scalar=channels[j],test=g.id.values[te].tolist(),train_authors=sorted(set(group[tr])),losses=l,classes=names.tolist(),probabilities=pred)
                for pos,r in enumerate(te):
                    a=-np.log(pred[:,pos,labels[r]].clip(1e-15))
                    rows.append(dict(unit=key,id=g.id.values[r],label=names[labels[r]],candidate=a[0],best_fixed=a[1],equal_weight=a[2]))
        if scenario=='normal':
            baseline=decisions
        else:
            drift=sum(json.dumps(v,default=lambda x:x.tolist())!=json.dumps(baseline[k],default=lambda x:x.tolist()) for k,v in decisions.items())
            assert drift==0 and len(decisions)==154
        q=csv('predictions_'+scenario,rows)
        if scenario=='normal':csv('author_paired_logloss',q.groupby('unit')[['candidate','best_fixed','equal_weight']].mean().reset_index())

def reproduce(dest):
    global R
    R=dest
    R.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(1):
        w,X=load()
        w=w[~w.id.str.startswith('edition')]
        model(w)
        english(w[(w.lang=='en')&(w.stream==N)],X)
        chinese(w[w.lang=='zh'],X)
        cv()

def render():
    regenerated={'trend','ribbons','epoch_dispersion','poles','mirror','completion','grammar'}
    import os
    os.environ['MPLCONFIGDIR']=str(R/'.mpl')
    os.environ['SOURCE_DATE_EPOCH']='1798502400'
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    import pandas as pd
    WIDTH_MM=159.2
    FONT="Times New Roman"
    TAG_PT=11.0
    TITLE_PT=9.4
    LABEL_PT=8.6
    TICK_PT=7.8
    SPINE_LW=.75
    GRID_LW=.40
    DATA_LW=1.40
    navy,red,teal,ochre,slate='#1B4F72','#B03A2E','#117864','#9C640C','#5D6D7E'
    ink='#1E2831'
    pale='#E9EDF0'
    # Companion strokes for perceptual separation in grayscale. Use dark palette for text.
    rule='#343434'
    jade='#229985'
    gold='#DCA536'
    F=R/'figures'
    F.mkdir(exist_ok=True)
    names=['Fig1_Anglophone_Evolution_and_Science_Mirror','Fig2_Chinese_TwoStage_Modernization_and_Hongloumeng_Layers']
    mpl.rcParams.update({'font.family':FONT,'font.size':LABEL_PT,'pdf.fonttype':42,'mathtext.fontset':'stix','axes.labelsize':LABEL_PT,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':SPINE_LW,'axes.edgecolor':ink,'text.color':ink,'axes.labelcolor':ink,'lines.linewidth':DATA_LW,'xtick.labelsize':TICK_PT,'ytick.labelsize':TICK_PT,'xtick.color':ink,'ytick.color':ink,'xtick.major.size':2.6,'ytick.major.size':2.6,'xtick.major.width':.65,'ytick.major.width':.65,'grid.linewidth':GRID_LW-.05,'grid.color':'#D4DBDF','axes.axisbelow':True,'legend.frameon':False,'legend.fontsize':TICK_PT,'savefig.facecolor':'white','path.simplify':False})
    W=WIDTH_MM/25.4*72
    H=470
    def canvas():
        return plt.figure(figsize=(W/72,H/72))
    def axis(f,x,y,w,h):
        return f.add_axes([x/W,1-(y+h)/H,w/W,h/H])
    def label(f,x,y,text,color=ink,size=TICK_PT,bold=False,**kw):
        f.text(x/W,1-y/H,text,ha='left',va='center',fontsize=size,color=color,weight='bold' if bold else 'normal',**kw)
    def headers(f,titles):
        for j,t in enumerate(titles):
            x=7+225*(j%2);y=13+227*(j//2)
            label(f,x,y,'abcd'[j],ink,TAG_PT,True)
            label(f,x+15,y,t,ink,TITLE_PT,True)
    def line(a,x):
        a.axvline(x,color=rule,ls=(0,(7,4)),lw=.36,zorder=1)
    def readc(n):return pd.read_csv((R if n in regenerated else D)/(n+'.csv'))
    def error(a,x,y,lo,hi,c,marker='o',h=False):
        span=np.array([y-lo,hi-y])
        a.errorbar(y if h else x,x if h else y,**({'xerr':span} if h else {'yerr':span}),fmt=marker,color=c,ms=4.3,elinewidth=1.05,capsize=2,mec=c,mew=.8,mfc='white' if marker=='s' else c,zorder=4)
    def finish(f,i):
        base=F/names[i]
        f.savefig(base.with_suffix('.pdf'),metadata={'CreationDate':None,'ModDate':None})
        f.savefig(base.with_suffix('.png'),dpi=600)
        plt.close(f)
        from PIL import Image
        im=Image.open(base.with_suffix('.png'))
        im.thumbnail((1150,1200));im.save(R/f'preview{i+1}.png')
    def english():
        f=canvas()
        headers(f,['Sentence length over two centuries','Differences between authors','Who accounts for cadence change?','Prediction for unseen authors'])
        r=readc('ribbons');t=readc('trend');w=readc('work_metrics')
        a=axis(f,39,49,176,128)
        a.grid(axis='y')
        for tag,c,ls,m in [(A,red,'--','s'),(N,navy,'-','o')]:
            g=r[r.stream==tag]
            a.fill_between(g.year,g.lo,g.hi,fc=c,alpha=.15,ec='none')
            a.plot(g.year,g.y,ls,color=c)
            q=w[(w.lang=='en')&(w.stream==tag)]
            d=q.groupby(q.year//20)[['year','sent_len_mean']].mean()
            a.plot(d.year,d.sent_len_mean,m,color=c,ms=3.3,mec='white',mew=.35)
        line(a,1914)
        a.set(xlim=(1713,1933),ylim=(8,49),xticks=[1720,1770,1820,1870,1914],yticks=[10,20,30,40],ylabel='Words per sentence')
        label(f,20,32,'All prose (dashed)',red)
        label(f,99,32,'Narration only',navy);label(f,167,32,'275 works')
        g=t[(t.stream==N)&(t.metric=='sent_len_mean')&(t.adjust==0)]
        s=g[(g.cut==0)&(g.term=='century')].iloc[0];j=g[(g.cut==1914)&(g.term=='jump')].iloc[0]
        label(f,14,205,f'Narration fell by {abs(s.beta):.1f} words per century.')
        label(f,14,217,f'1914 jump   p = {j.p:.3f}     ΔAICc = +{j.delta_AICc:.2f}')
        b=axis(f,269,49,172,128)
        b.grid(axis='y')
        d=readc('epoch_dispersion')
        for k,c,m,dx in [('I',navy,'o',-.105),('II',red,'s',.105)]:
            g=d[(d.metric=='D_net')&(d.track==k)]
            pos=np.arange(4)+dx
            b.plot(pos,1000*g.estimate,color=c,lw=.85,ls='--' if k=='II' else '-')
            error(b,pos,1000*g.estimate,1000*g.lo,1000*g.hi,c,m)
        b.set(ylabel='Net divergence (× 1,000)',ylim=(.6,2.02),yticks=[.6,1,1.4,1.8],xlim=(-.44,3.44))
        b.set_xticks(range(4),['18th C.','1800–69','1870–1913','Post-1914'])
        label(f,255,32,'Track I  (circles)',navy);label(f,344,32,'Track II  (squares)',red)
        p=readc('poles').set_index('author').sent_len_mean
        label(f,237,205,f'Words per sentence   Hemingway {p["Ernest Hemingway"]:.1f}, Dos Passos {p["John Dos Passos"]:.1f},')
        label(f,237,217,f'Joyce {p["James Joyce"]:.1f} and Woolf {p["Virginia Woolf"]:.1f}.')
        c=axis(f,65,278,150,112)
        label(f,15,259,'Within authors',navy);label(f,110,259,'Cohort turnover',red)
        m=readc('mirror')
        y=np.array([3.3,2.35,1.05,.1])
        shares=m.within.values[[0,1,4,5]]*100
        c.barh(y,shares,.6,color=navy)
        c.barh(y,100-shares,.6,left=shares,color='#E8B7AB')
        for yy,v in zip(y,shares):
            c.text(v+4 if v<20 else v-4,yy,f'{v:.1f}% within',ha='left' if v<20 else 'right',va='center',color=ink if v<20 else 'white',size=TICK_PT)
        c.set_yticks(y,['Fiction length','Fiction cadence','Science cadence','Science lexical'])
        c.set(xlim=(0,100),ylim=(-.5,3.9),xticks=[0,25,50,75,100],xlabel='Share of total change (%)')
        c.tick_params(axis='y',length=0)
        label(f,13,434,'Fiction spans 1914 with 13 continuing authors.')
        label(f,13,446,'Science compares 2016–22 with 2024–26 (4,024 authors).')
        label(f,13,458,'Science panel: 55,841 author-paper links across 10 fields.',slate)
        report=json.loads((D/'held_out_prediction_summary.json').read_text('utf8'))
        d=axis(f,300,277,140,44)
        label(f,236,259,f'Log-loss gain in nats, 95% CI for {report["n_independent_outer_units"]} author groups')
        for pos,key in enumerate(['equal_weight','best_fixed']):
            h=report['advantage_vs_'+key]
            error(d,np.array([pos]),np.array([h['mean']]),h['ci_low'],h['ci_high'],navy,'o',True)
        d.set_yticks([0,1],['Equal weights','Best scalar'])
        d.set(ylim=(-.5,1.5),xlim=(0,.5),xticks=[0,.1,.2,.3,.4,.5])
        d.grid(False)
        label(f,236,351,'Placebo p-values     Dashed cutoff at 0.10')
        e=axis(f,300,362,140,65)
        line(e,.1)
        pl=readc('placebo_checks')
        for y,h in zip([3,2,1,0],pl.p_value):
            e.plot(h,y,'s' if h<.1 else 'o',color=red if h<.1 else jade,ms=4)
            e.text(max(.143,h+.04),y,f'{h:.3f}' if h>=.001 else '<0.001',va='center',fontsize=TICK_PT)
        e.set_yticks(range(4),['Punctuation','Qiludeng 72','Xiyouji 67','1860 split'])
        e.set(xlim=(-.028,1),ylim=(-.5,3.5),xticks=[0,.25,.5,.75,1])
        label(f,236,458,'Zero label-flip drift; pre-encoded Han stream gives 0.0.',slate)
        finish(f,0)
    def chinese():
        f=canvas()
        headers(f,['When did narrative profiles shift?','Changes in Track I transitions','Hongloumeng break scan','Affinity to the last 40 chapters'])
        a=axis(f,39,50,174,126)
        a.grid(axis='y')
        c=readc('completion');c=c[~c.exclude_news].set_index('layer')
        for k,color,m,dx,ls in [('scalar',red,'D',0,'-'),('I',navy,'o',-.055,'-'),('II',jade,'s',.055,'--')]:
            r=c.loc[k];v=100*r.estimate
            a.plot([0,1+dx,2],[0,v,100],ls,color=color,lw=DATA_LW)
            error(a,np.array([1+dx]),np.array([v]),100*r.lo,100*r.hi,color,m)
        a.plot([0,2],[0,100],'o',color=ink,ms=3.5)
        a.set(ylim=(-6,141),xlim=(-.17,2.17),yticks=[0,25,50,75,100,125],ylabel='Endpoint projection (%)')
        a.set_xticks([0,1,2],['Ming–Qing','Late Qing','May Fourth'])
        label(f,25,32,'Classical share',red);label(f,101,32,'Track I',navy);label(f,152,32,'Track II',teal)
        label(f,12,205,f'Late Qing accounted for {100*c.loc["scalar","estimate"]:.0f}% of the particle decline')
        label(f,12,217,f'and {100*c.loc["I","estimate"]:.0f}% of the Track I shift across {len(M["zh_works"])} works.')
        b=axis(f,316,50,123,126)
        b.set_xscale('log')
        b.grid(axis='x')
        g=readc('grammar')
        names=['Modifier to stem','Modifier to head','Head stack','Framing','Passive proxy','44 to 44','43 to 44']
        vals=g.pivot(index='group',columns='era',values='estimate').loc[names,[1,2,3]].values*100
        for j,(color,m) in enumerate([(gold,'s'),(jade,'^'),(navy,'o')]):
            b.scatter(vals[:,j],np.arange(7)+(j-1)*.2,s=14,marker=m,c=color,edgecolors='none')
        b.set_yticks(range(7),['Modifier to stem','Modifier to head','Head stack','Clause framing','Passive proxy','Stem 44 to 44','Stem 43 to 44'])
        b.set(xlim=(.025,40),ylim=(6.6,-.6))
        b.set_xticks([.03,.1,.3,1,3,10,30],['0.03','0.1','0.3','1','3','10','30'])
        b.minorticks_off()
        label(f,239,32,'Ming–Qing',ochre);label(f,314,32,'Late Qing',teal);label(f,382,32,'May Fourth',navy)
        label(f,258,205,'Share of transitions (%, logarithmic scale)')
        label(f,243,217,'Squares, triangles and circles follow epoch order.',slate)
        c=axis(f,39,278,174,120);d=axis(f,269,278,172,120)
        data=readc('control_envelope');loo=readc('chapter_loo')
        c.axhspan(0,1,fc=pale,ec='none');c.axhline(1,color=rule,lw=.8)
        line(c,80);line(d,80.5)
        d.axhline(0,color=rule,lw=.8)
        for k,color,m in [('F',red,'o'),('I',navy,'s')]:
            g=data[(data.track==k)&(data.stat=='T_break')]
            c.plot(g.k,g.value/g.q95,color=color,lw=1.15,ls='-' if k=='F' else (0,(4,1.6)))
            q=loo[loo.track==k]
            d.scatter(q.chapter,q.z,c=color,marker=m,s=4,alpha=.62,edgecolors='none')
            d.plot(q.chapter,q.z.rolling(9,center=True,min_periods=5).mean(),color=color,lw=1.25,ls='-' if k=='F' else '--')
        for x in [35,265]:
            label(f,x,259,'Track 0 particles',red);label(f,x+87,259,'Track I slots',navy)
        c.set(xlim=(22,98),ylim=(0,1.085),xticks=[22,40,60,80,98],yticks=[0,.25,.5,.75,1],ylabel='Partial break / control 95th percentile',xlabel='Cut after chapter')
        d.set(xlim=(-1,122),ylim=(-3.05,3.05),xticks=[1,20,40,60,80,100,120],yticks=[-3,-2,-1,0,1,2,3],ylabel='Standardized affinity',xlabel='Chapter')
        label(f,12,442,'Gray shows the range up to the 95th percentile')
        label(f,12,454,'of 26 controls. The dashed line marks cut 80.')
        label(f,238,442,'Dots show leave-one-out scores. Lines average')
        label(f,238,454,'nine chapters. Higher scores favor chapters 81–120.')
        finish(f,1)
    english()
    chinese()

if __name__=='__main__':
    reproduce(R)
    render()
