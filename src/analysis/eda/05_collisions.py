"""How unique are S1 names/addresses? How confusable are entities? What do unmatched S2/S3 & singletons look like?"""
import os
def _root():                                   # repository root = first parent folder that contains src/
    d = os.path.dirname(os.path.abspath(__file__))
    while d != os.path.dirname(d) and not os.path.isdir(os.path.join(d, "src")):
        d = os.path.dirname(d)
    return d
ROOT = _root()

import pandas as pd, numpy as np, re
D=os.environ.get("ER_EDA_DIR", os.path.join(ROOT, "data_parquet"))
s1=pd.read_parquet(f'{D}/train_source1.parquet')
t1=pd.read_parquet(f'{D}/test_source1.parquet')
# Lower-case a name/address column and collapse punctuation and extra spaces (for collision counts).
def norm(s): return s.str.lower().str.replace(r'[^\w\s]',' ',regex=True).str.replace(r'\s+',' ',regex=True).str.strip()
LEGAL=r'\b(inc|llc|ltd|limited|pvt|private|corp|corporation|co|company|llp|lp|plc|sarl|sas|sa|eurl|sci|ei|incorporated)\b'
for nm,df in [('train S1',s1),('test S1',t1)]:
    df=df.copy(); df['n']=norm(df.business_name); df['core']=df.n.str.replace(LEGAL,'',regex=True).str.replace(r'\s+',' ',regex=True).str.strip()
    df['a']=norm(df.business_address)
    print(f'\n== {nm}')
    for c,g in df.groupby('country'):
        print(f'  {c:7} N={len(g):8d} | uniq name {g.n.nunique()/len(g):.3f} | uniq core-name {g.core.nunique()/len(g):.3f} | uniq addr {g.a.nunique()/len(g):.3f} | uniq name+addr {(g.n+"|"+g.a).nunique()/len(g):.4f}')
        vc=g.core.value_counts(); print('     most common core names:', vc.head(6).to_dict())
        print('     frac S1 whose core-name is shared with >=1 other S1: %.3f' % (g.core.map(vc)>1).mean())
        va=g.a.value_counts(); print('     frac S1 whose address is shared with >=1 other S1: %.3f' % (g.a.map(va)>1).mean())
# S1 pairs sharing the exact address: show examples (hard negatives inside S1)
g=s1.copy(); g['a']=norm(g.business_address); dup=g[g.a.duplicated(keep=False)].sort_values('a')
print('\nExamples of distinct S1 entities with identical address:')
print(dup.head(12)[['entity_id','business_name','business_address']].to_string(index=False))
