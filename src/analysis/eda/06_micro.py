"""Micro-universe: all records of one US state -> TF-IDF char-ngrams -> study true-match ranks, distractors, singletons."""
import os
def _root():                                   # repository root = first parent folder that contains src/
    d = os.path.dirname(os.path.abspath(__file__))
    while d != os.path.dirname(d) and not os.path.isdir(os.path.join(d, "src")):
        d = os.path.dirname(d)
    return d
ROOT = _root()

import pandas as pd, numpy as np, re, sys
from sklearn.feature_extraction.text import TfidfVectorizer
D=os.environ.get("ER_EDA_DIR", os.path.join(ROOT, "data_parquet"))
ST, FULL = sys.argv[1], sys.argv[2]
gt=pd.read_parquet(f'{D}/train_ground_truth.parquet')
import pyarrow.parquet as pq, pyarrow.compute as pc
def load(s):
    """Load US records of one source whose address mentions the target state (code or full name)."""
    t=pq.read_table(f'{D}/train_{s}.parquet')
    pat=rf'(?:,\s*{ST}\b|\b{ST},|{FULL})'
    t=t.filter(pc.and_(pc.equal(t['country'],'US'), pc.match_substring_regex(t['business_address'],pat)))
    return t.to_pandas()
s1,s2,s3=load('source1'),load('source2'),load('source3')
print('block sizes',len(s1),len(s2),len(s3))
lab={}
for a,l in zip(gt.source1_entity_id,gt.matched_entity_ids):
    for i in l.split(','):
        if i: lab[i]=a
s1ids=set(s1.entity_id)
o=pd.concat([s2,s3]); o['true']=o.entity_id.map(lab)
print('S2/S3 in block whose true S1 is in block: %.3f | unmatched(distractor): %.3f | true S1 outside block: %.3f'%(
  o.true.isin(s1ids).mean(), o.true.isna().mean(), (~o.true.isna() & ~o.true.isin(s1ids)).mean()))
# Name + address as one lower-case string (input of the character TF-IDF check).
def txt(d): return (d.business_name+' '+d.business_address).str.lower()
vec=TfidfVectorizer(analyzer='char_wb',ngram_range=(3,3),min_df=2,sublinear_tf=True)
vec.fit(pd.concat([txt(s1),txt(o)]))
A=vec.transform(txt(s1)); B=vec.transform(txt(o))
S=(B@A.T).tocsr()  # o x s1
S=S.toarray()
best=S.argmax(1); bestv=S.max(1)
s1arr=s1.entity_id.values
o['pred']=s1arr[best]; o['score']=bestv
m=o[o.true.isin(s1ids)]
print('Top-1 accuracy (name+addr tfidf) for matched S2/S3 -> S1: %.4f'%(m.pred==m.true).mean())
# rank of true
idx={e:i for i,e in enumerate(s1arr)}
ti=m.true.map(idx).values; rows=np.where(o.true.isin(s1ids))[0]
truesc=S[rows,ti]; rank=(S[rows]>truesc[:,None]).sum(1)
print('rank of true S1 among all S1: ', {k:round(float((rank<k).mean()),4) for k in [1,2,5,10,20,50]})
print('score quantiles: matched-true', np.quantile(truesc,[.01,.05,.25,.5]).round(3), '| distractor best', np.quantile(o[o.true.isna()].score,[.5,.75,.95,.99]).round(3))
# Distractors: show examples with their best S1
print('\n--- Distractor (unmatched) S2/S3 records with their most similar S1 ---')
s1i=s1.set_index('entity_id')
for _,r in o[o.true.isna()].sort_values('score',ascending=False).iloc[::max(1,int(o.true.isna().sum()/15))].head(15).iterrows():
    b=s1i.loc[r.pred]; print(f'  {r.score:.2f}  {r.business_name!r} | {r.business_address!r}\n        -> S1 {b.business_name!r} | {b.business_address!r}')
# Singletons: best S2/S3 look-alike
sing=set(gt[gt.matched_entity_ids==''].source1_entity_id)&s1ids
print('\n--- Singleton S1 (no true matches) with most similar S2/S3 record ---', len(sing))
oo=o.reset_index(drop=True)
for e in list(sing)[:12]:
    j=idx[e]; k=S[:,j].argmax(); r=oo.iloc[k]; a=s1i.loc[e]
    tr=r.true if isinstance(r.true,str) else 'DISTRACTOR'
    trn = s1i.loc[tr].business_name if tr in s1i.index else tr
    print(f'  S1 {a.business_name!r} | {a.business_address!r}\n     best {S[k,j]:.2f} {r.entity_id[:2]} {r.business_name!r} | {r.business_address!r}  [belongs to: {trn}]')
o.to_parquet(f'micro_{ST}.parquet')
