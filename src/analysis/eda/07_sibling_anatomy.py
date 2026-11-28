"""Anatomy of true copies vs distractor siblings: numbers & name-token differences, on a multi-block sample."""
import os
def _root():                                   # repository root = first parent folder that contains src/
    d = os.path.dirname(os.path.abspath(__file__))
    while d != os.path.dirname(d) and not os.path.isdir(os.path.join(d, "src")):
        d = os.path.dirname(d)
    return d
ROOT = _root()

import pandas as pd, numpy as np, re, sys, pyarrow.parquet as pq, pyarrow.compute as pc
from sklearn.feature_extraction.text import TfidfVectorizer
from collections import Counter
D=os.environ.get("ER_EDA_DIR", os.path.join(ROOT, "data_parquet"))
gt=pq.read_table(f'{D}/train_ground_truth.parquet').to_pandas()
lab={}
for a,l in zip(gt.source1_entity_id,gt.matched_entity_ids):
    for i in l.split(','):
        if i: lab[i]=a
del gt
BLOCKS=[('US',r'(?:,\s*VT\b|\bVT,|Vermont)'),('US',r'(?:,\s*WY\b|\bWY,|Wyoming)'),('US',r'(?:,\s*ND\b|\bND,|North Dakota)'),
        ('India',r'(?i)\b(?:nagpur)\b'),('India',r'(?i)\b(?:mysore|mysuru)\b'),('India',r'(?i)\b(?:bhopal)\b')]
def load(s,c,pat):
    """Load the records of one country whose address matches the given pattern."""
    t=pq.read_table(f'{D}/train_{s}.parquet'); t=t.filter(pc.and_(pc.equal(t['country'],c),pc.match_substring_regex(t['business_address'],pat)))
    return t.to_pandas()
NUM=re.compile(r'\d+')
# Set of the numbers in an address (leading zeros removed).
def nums(a): return frozenset(x.lstrip('0') or '0' for x in NUM.findall(a))
LEG=set('inc incorporated llc l.l.c ltd limited pvt private corp corporation co company llp lp plc pc p.c holdings group services society the'.split())
# Lower-case word tokens of a name (punctuation removed).
def toks(n): return [t for t in re.sub(r'[^\w\s]',' ',n.lower()).split()]
out=[]
for c,pat in BLOCKS:
    s1=load('source1',c,pat); o=pd.concat([load('source2',c,pat),load('source3',c,pat)],ignore_index=True)
    o['true']=o.entity_id.map(lab)
    txt=lambda d:(d.business_name+' '+d.business_address).str.lower()
    v=TfidfVectorizer(analyzer='char_wb',ngram_range=(3,3),min_df=1,sublinear_tf=True).fit(pd.concat([txt(s1),txt(o)]))
    A=v.transform(txt(o)).astype(np.float32); B=v.transform(txt(s1)).astype(np.float32).T.tocsc()
    b=np.zeros(len(o),int); sc=np.zeros(len(o),np.float32)
    for i in range(0,len(o),2000):
        M=(A[i:i+2000]@B).toarray(); b[i:i+2000]=M.argmax(1); sc[i:i+2000]=M.max(1)
    o['best']=s1.entity_id.values[b]; o['score']=sc
    o['b_name']=s1.business_name.values[b]; o['b_addr']=s1.business_address.values[b]
    o['blk']=pat[:25]; out.append(o)
o=pd.concat(out,ignore_index=True)
o['cat']=np.where(o.true.isna(),'distractor',np.where(o.true==o.best,'true_top1','true_other'))
print(o.groupby('blk').size().to_dict()); print(o.cat.value_counts().to_dict())
n1=o.b_addr.map(nums); n2=o.business_address.map(nums)
o['addr_empty']=o.business_address.str.strip()==''
o['num_equal']=[a==b for a,b in zip(n1,n2)]
o['s1num_subset']=[a<=b for a,b in zip(n1,n2)]
o['num_any']=[len(a&b)>0 for a,b in zip(n1,n2)]
def firstnum(a):
    """First number of an address, i.e. usually the house number (None if there is none)."""
    m=NUM.findall(a); return m[0].lstrip('0') if m else None
t1=[toks(x) for x in o.b_name]; t2=[toks(x) for x in o.business_name]
o['name_tokset_equal']=[set(a)==set(b) for a,b in zip(t1,t2)]
o['core_equal']=[set(a)-LEG==set(b)-LEG for a,b in zip(t1,t2)]
o['extra_tok']=[tuple(sorted(set(b)-set(a))) for a,b in zip(t1,t2)]
o['missing_tok']=[tuple(sorted(set(a)-set(b))) for a,b in zip(t1,t2)]
pd.set_option('display.width',200)
print('\n=== feature rates by category (non-empty address only for num features) ===')
ne=o[~o.addr_empty]
print(ne.groupby('cat')[['num_equal','s1num_subset','num_any']].mean().round(3))
print(o.groupby('cat')[['name_tokset_equal','core_equal','addr_empty']].mean().round(3))
d=o[o.cat=='distractor']; t=o[o.cat=='true_top1']
print('\nDistractor 2x2 (num_any x core_equal):'); print(pd.crosstab(d[~d.addr_empty].num_any, d[~d.addr_empty].core_equal, normalize=True).round(3))
print('True 2x2 (num_any x core_equal):'); print(pd.crosstab(t[~t.addr_empty].num_any, t[~t.addr_empty].core_equal, normalize=True).round(3))
# house-number deltas for distractors with similar name
def delta(a,b):
    """Difference between the house numbers of two addresses (how far a sibling was shifted)."""
    x=firstnum(a); y=firstnum(b)
    try: return int(y)-int(x)
    except: return None
d2=d[(d.score>0.6)&~d.addr_empty].copy(); d2['dnum']=[delta(a,b) for a,b in zip(d2.b_addr,d2.business_address)]
print('\nDistractor first-number delta (score>0.6):', d2.dnum.describe().round(1).to_dict())
print('   delta value counts top:', d2.dnum.value_counts().head(15).to_dict())
print('\nTop EXTRA name tokens in distractors (vs best S1):', Counter(x for e in d[d.score>0.6].extra_tok for x in e).most_common(40))
print('\nTop EXTRA name tokens in TRUE copies:', Counter(x for e in t.extra_tok for x in e).most_common(40))
print('\nTop MISSING tokens in distractors:', Counter(x for e in d[d.score>0.6].missing_tok for x in e).most_common(25))
print('\nTop MISSING tokens in TRUE copies:', Counter(x for e in t.missing_tok for x in e).most_common(25))
o.drop(columns=['extra_tok','missing_tok']).to_parquet('micro_multi.parquet')
