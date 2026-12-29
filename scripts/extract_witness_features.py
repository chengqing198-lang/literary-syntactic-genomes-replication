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
def num(v):
    v=v.translate(str.maketrans('零〇○一二两三四五六七八九','0001223456789')).replace('廿','二十').replace('卅','三十')
    for k,j in [('百',100),('十',10)]:
        if k in v:
            a,b=v.split(k,1)
            return int(a or 1)*j+num(b)
    return int(v or 0)
digits='[一二三四五六七八九十百零〇○两廿卅0-9]+'
def chapters(t,i,report=False):
    if i=='pg54756':
        anchor='上回书所说的胡统领'
        assert t.count(anchor)==1
        t=t.replace(anchor,'\n第十三回\n'+anchor)
    pattern=rf'(?m)(?:^[^\S\n]*|(?<=[。！？．]))第({digits})[回卷章](?!终|中既将|了。)'
    if i.startswith('ws'):
        pattern=rf'(?m)^【[^】\n]+/第?({digits})[回卷章]?】'
    heads=list(re.finditer(pattern,t))
    bodies={}
    for j,m in enumerate(heads):
        k=num(m[1])
        if not k:continue
        b=t[m.end():heads[j+1].start() if j+1<len(heads) else len(t)]
        a,_,z=b.partition('\n')
        if len(a)<50 and '话说' not in a:b=z
        b=re.sub(r'\s+|-{4,}','',b)
        if i=='pg24032' and k==25 and '分解。话说鲍文卿到城北去' in b:b=b.split('分解。话说鲍文卿到城北去')[0]+'分解。'
        if len(han.findall(b))>=1200 and len(b)>len(bodies.get(k,'')):bodies[k]=b
    if report:print(i,len(heads),len(bodies),max(bodies,default=0),sorted(set(range(1,max(bodies,default=0)+1))-bodies.keys())[:12],round(sum(map(len,bodies.values()))/len(t),2),flush=True)
    return dict(sorted(bodies.items()))
def read(w):
    t=(root/w['path']).read_text('utf-8-sig')
    if w['lang']=='zh':
        import opencc
        cc=opencc.OpenCC('t2s')
    return cc.convert(t).replace('．','。').replace('﹒','。').replace('&nbsp;',' ') if w['lang']=='zh' else t
from concurrent.futures import ProcessPoolExecutor
import time
ZH='之乎者也矣焉哉曰云道弗勿未此斯彼伊于以乃的地得了着过吗呢吧罢儿这那说把被'
EN='the of and to a in that was he it his as with is for had on at by i her she not be you which but from or have this an they were him all their my so one if me we when who would no there been out'.split()
assert len(EN)==50 and len(ZH)==36
replace=str.maketrans('曰云道乎哉耶矣焉弗勿未此斯彼伊于以及与','说说说吗吗吗了了不不不这这他他在用和和')
def neutral(s):return re.sub(r'(?<=[\u3400-\u9fff])之(?=[\u3400-\u9fff])','的',s.translate(replace))
quotes=re.compile(r'“[^“”]{0,12000}”|「[^「」]{0,12000}」|『[^『』]{0,12000}』|"[^"]{0,12000}"|‘(?:[^‘’]|(?<=[a-zA-Z])’(?=[a-zA-Z])){0,6000}’|(?<!\w)\x27[^\x27]{1,1500}\x27(?!\w)')
speaker=re.compile(r"""(?m)(?:\A|(?<=\n\n))[ \t_]*[“‘"'「『—–-][^\n]*(?:\n[^\n]+)*""")
word=re.compile(r"[a-zA-Z]+(?:['’][a-zA-Z]+)?|\d+")
end=re.compile(r"""[.?!]+["'”’)]*(?=\s|$)""")
protect=re.compile(r"(?i:\b(?:mr|mrs|ms|dr|st|prof|rev|capt|gen|col|hon|jr|sr|messrs|etc|vs))\.|\b[A-Z]\.(?=\s*[A-Z])")
def mask(t,zh):
    blank=lambda m:re.sub(r'[^\n]',' ',m[0])
    u=quotes.sub(blank,t)
    if not zh:
        a=bytearray(u.encode('utf-32-le'))
        for m in speaker.finditer(t):a[m.start()*4:m.end()*4]=blank(m).encode('utf-32-le')
        u=a.decode('utf-32-le')
    return u
def blocks(t,zh):
    u=mask(t,zh)
    pos=[m.end() for m in (han if zh else word).finditer(t)]
    n=max(1,round(len(pos)/(3000 if zh else 2000)))
    stops=[0]
    for j in range(1,n):
        p=pos[round(len(pos)*j/n)-1]
        hit=(zend if zh else end).search(t,p,p+300)
        stops.append(hit.end() if hit else p)
    for j,(a,b) in enumerate(zip(stops,stops[1:]+[len(t)]),1):yield j,t[a:b],u[a:b]
def counts(x,lo):
    y=np.frombuffer(bytes(x),np.uint8).astype('i')-lo
    if lo==9:y=y[(y>=0)|(y==-9)]
    d=48-lo
    a=y[:-1]*d+y[1:]
    return np.bincount(a[(y[:-1]>=0)&(y[1:]>=0)],minlength=d*d).astype('i')
def features(t,zh):
    if zh:
        t=re.sub(' +','。',t.translate(str.maketrans('「」『』','“”“”')))
        e=zend
    else:
        t=protect.sub(lambda m:m[0][:-1]+'~',t.replace('’',"'"))
        e=end
    seq=[];stats=[]
    for s,last in zip(e.split(t),e.findall(t)+['']):
        s=s.replace('~','.')+last
        if zh:
            if not han.search(s):continue
            pairs=encode(s,tok)
            ids=[i for i,_ in pairs]
            wl=sum(w for i,w in pairs)
            nw=effective_word_count(s)
        else:
            tokens=TOKEN.findall(s)
            wl=nw=sum(x[0].isalpha() for x in tokens)
            if not wl:continue
            ids=[tok(x,j,j>0 and tokens[j-1]==',') for j,x in enumerate(tokens)]
        seq.extend(ids);seq.append(0)
        c=Counter(ids)
        passive=sum(a==23 and b in (36,37) for a,b in zip(ids,ids[1:]))
        stats.append([nw,nw<=16,20<=nw<=32,nw>=40,c[1]/4,(c[2]+c[3]+c[4])/2,(c[32]+c[33])/max(1,wl),passive/max(1,wl),(c[27]+c[28]+c[29])/3,(c[19]+c[20])/3,c[11]>0,c[21]+c[22]>0])
    return [len(stats),*np.sum(stats,axis=0)] if stats else [0]*13,counts(seq,9),counts(seq,1)
def canonical(t):
    t=neutral(''.join(han.findall(t)))
    seq=[]
    for j in range(0,len(t),96):
        seq.extend(i for i,w in encode(t[j:j+96],tok));seq.append(0)
    return counts(seq,9)
def perturb(b,rng):
    loc=[m.start() for m in re.finditer('[，,；;。.！!？?：:]',b)]
    s=list(b)
    for j in rng.choice(loc,round(len(loc)*.3),replace=False):
        s[j]=rng.choice(list('，。；：！？'.replace(s[j],''))+['','，。'])
    d=''.join(s)
    x,y=canonical(b),canonical(d)
    assert np.array_equal(x,y)
    return len(loc),round(len(loc)*.3),features(neutral(d),True)[1:],x,y
units=R/'units'
def work(w):
    i=w['source_id'];zh=w['lang']=='zh'
    t=read(w)
    ch=chapters(t,i) if zh and not i.startswith('edition') else {}
    if i=='pg24264':assert list(ch)==list(range(1,121))
    rng=np.random.default_rng(seed+int(hashlib.sha256(i.encode()).hexdigest()[:8],16))
    rows=[];X=[];Y=[];F=[];pert=[]
    def add(k,a,b,kind):
        size=lambda q:len((han if zh else word).findall(q))
        n=size(a);removed=n-size(b)
        c=Counter(b) if zh else Counter(word.findall(b.lower()))
        f=[c[x] for x in (ZH if zh else EN)]
        for tag,s in [(A,a),(N,b)]+([(P,neutral(b))] if zh else []):
            v,x,y=features(s,zh)
            rows.append([kind,k,tag,n,removed,*v]);X.append(x);Y.append(y);F.append(f+[0]*(50-len(f)))
        if kind=='chapter' and w['era'].startswith('ZH1'):
            l,m,(xx,yy),a1,b1=perturb(b,rng)
            def dist(x,y):
                d=x/max(1,x.sum())-y/max(1,y.sum())
                return .5*(d@d)
            pert.append([k,l,m,dist(x,xx),dist(y,yy),dist(a1,b1)])
    for k,a,b in blocks(re.sub(r'\s+','',t) if zh else t,zh):add(k,a,b,'block')
    if len(ch)>=38:
        for k,a in ch.items():add(k,a,mask(a,True),'chapter')
    np.savez_compressed(units/(i+'.npz'),rows=json.dumps(rows),I=X,II=Y,F=np.asarray(F,'i'),pert=pert,chapter_numbers=list(ch))
    return i,len(rows),len(ch)

if __name__=='__main__':
    jobs=[w for w in W+edits if not sys.argv[1:] or w['source_id'] in sys.argv[1:]]
    assert jobs
    units.mkdir(exist_ok=True,parents=True)
    for w in jobs:
        assert digest(root/w['path'])==w['sha256']
        print(work(w))
