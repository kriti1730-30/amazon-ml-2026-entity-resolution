"""Can we learn native-script -> Latin token dictionary from aligned train pairs? Coverage on test?"""
import os
def _root():                                   # repository root = first parent folder that contains src/
    d = os.path.dirname(os.path.abspath(__file__))
    while d != os.path.dirname(d) and not os.path.isdir(os.path.join(d, "src")):
        d = os.path.dirname(d)
    return d
ROOT = _root()

import pandas as pd, numpy as np, re, pyarrow.parquet as pq, pyarrow.compute as pc
from collections import Counter, defaultdict
D=os.environ.get("ER_EDA_DIR", os.path.join(ROOT, "data_parquet"))
IND='[\u0900-\u0D7F]'
def load(f,cols=None,native=False):
    """Load Indian records, optionally only those whose name is written in a native script."""
    t=pq.read_table(f'{D}/{f}.parquet',columns=cols); t=t.filter(pc.equal(t['country'],'India'))
    if native: t=t.filter(pc.or_(pc.match_substring_regex(t['business_name'],IND),pc.match_substring_regex(t['business_address'],IND)))
    return t.to_pandas()
s1=load('train_source1'); s1n=dict(zip(s1.entity_id,s1.business_name)); s1a=dict(zip(s1.entity_id,s1.business_address))
gt=pq.read_table(f'{D}/train_ground_truth.parquet').to_pandas()
lab={}
for a,l in zip(gt.source1_entity_id,gt.matched_entity_ids):
    for i in l.split(','):
        if i and a in s1n: lab[i]=a
del gt
o=pd.concat([load('train_source2',native=True),load('train_source3',native=True)],ignore_index=True)
o['true']=o.entity_id.map(lab)
print('native-script India S2/S3 records (train):',len(o),' matched:',o.true.notna().mean().round(3))
PUN=re.compile(r'[!-/:-@\[-`{-~]')  # ASCII punctuation only (keeps Indic combining marks inside words)
# Split a string into tokens on punctuation and spaces.
def tok(s): return PUN.sub(' ',s).split()
isnat=lambda w: re.search(IND,w) is not None
dic=defaultdict(Counter); aligned=0; tot=0
m=o[o.true.notna() & o.business_name.str.contains(IND)]
for nm,t in zip(m.business_name,m.true):
    a=tok(nm); b=tok(s1n[t]); tot+=1
    if len(a)==len(b):
        aligned+=1
        for x,y in zip(a,b):
            if isnat(x): dic[x][y.lower()]+=1
print(f'native-name pairs: {tot}, same token count (alignable): {aligned/tot:.3f}')
print('dictionary size (native tokens):',len(dic))
cons=np.array([c.most_common(1)[0][1]/sum(c.values()) for c in dic.values()]); freq=np.array([sum(c.values()) for c in dic.values()])
print('top-translation consistency: mean %.3f, weighted %.3f'%(cons.mean(), (cons*freq).sum()/freq.sum()))
print('sample entries:',[(k,dict(v.most_common(2))) for k,v in sorted(dic.items(),key=lambda kv:-sum(kv[1].values()))[:25]])
# state names in address: last component native
st=defaultdict(Counter)
for ad,t in zip(o.business_address,o.true):
    if isinstance(t,str):
        parts=[p.strip() for p in ad.split(',') if p.strip()]
        if parts and isnat(parts[-1]): st[parts[-1]][s1a[t].split(',')[-1].strip()]+=1
print('\nnative state strings -> S1 last address component:',{k:v.most_common(1)[0] for k,v in st.items()})
# script per state
def script(s):
    """Name of the Indic script (Devanagari, Tamil, ...) a word is written in, from its Unicode range."""
    for nm,(lo,hi) in {'Devanagari':(0x900,0x97F),'Bengali':(0x980,0x9FF),'Gurmukhi':(0xA00,0xA7F),'Gujarati':(0xA80,0xAFF),'Oriya':(0xB00,0xB7F),'Tamil':(0xB80,0xBFF),'Telugu':(0xC00,0xC7F),'Kannada':(0xC80,0xCFF),'Malayalam':(0xD00,0xD7F)}.items():
        if any(lo<=ord(ch)<=hi for ch in s): return nm
    return None
m2=m.copy(); m2['script']=m2.business_name.map(script); m2['state']=m2.true.map(lambda t:s1a[t].split(',')[-1].strip())
print('\nName script by S1 state (top):'); print(pd.crosstab(m2.state,m2.script).loc[lambda d:d.sum(1)>500].to_string())
# Test coverage
tt=pd.concat([load('test_source2',['business_name','business_address','country'],True),load('test_source3',['business_name','business_address','country'],True)])
tn=Counter(w for nm in tt.business_name for w in tok(nm) if isnat(w))
cov=sum(c for w,c in tn.items() if w in dic)/sum(tn.values())
print(f'\nTEST native name tokens: {sum(tn.values())} occurrences, {len(tn)} unique; covered by train dict: {cov:.4f} (by occurrence), {sum(1 for w in tn if w in dic)/len(tn):.4f} (by type)')
print('uncovered examples:',[w for w,_ in tn.most_common() if w not in dic][:30])
import pickle; pickle.dump({k:dict(v) for k,v in dic.items()},open('translit_dict.pkl','wb'))
