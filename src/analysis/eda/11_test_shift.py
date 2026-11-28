"""Compare train vs test composition of S2/S3 records relative to their best S1 (unsupervised)."""
import os
def _root():                                   # repository root = first parent folder that contains src/
    d = os.path.dirname(os.path.abspath(__file__))
    while d != os.path.dirname(d) and not os.path.isdir(os.path.join(d, "src")):
        d = os.path.dirname(d)
    return d
ROOT = _root()

import pandas as pd, numpy as np, re, pyarrow.parquet as pq, pyarrow.compute as pc
from sklearn.feature_extraction.text import TfidfVectorizer
D=os.environ.get("ER_EDA_DIR", os.path.join(ROOT, "data_parquet"))
NUM=re.compile(r'\d+'); fn=lambda a:((NUM.findall(a) or [''])[0]).lstrip('0')
BL=[('US',r'(?:,\s*VT\b|\bVT,|Vermont)'),('US',r'(?:,\s*WY\b|\bWY,|Wyoming)'),('India',r'(?i)\bnagpur\b'),('France',r'(?i)\bcalais\b'),('France',r'(?i)\bpessac\b')]
def load(sp,s,c,pat):
    """Load the records of one split/country whose address matches the pattern (train vs test comparison)."""
    t=pq.read_table(f'{D}/{sp}_{s}.parquet'); return t.filter(pc.and_(pc.equal(t['country'],c),pc.match_substring_regex(t['business_address'],pat))).to_pandas()
rows=[]
for sp in ['train','test']:
    for c,pat in BL:
        if sp=='train' and c=='France': continue
        s1=load(sp,'source1',c,pat); o=pd.concat([load(sp,'source2',c,pat),load(sp,'source3',c,pat)],ignore_index=True)
        if len(s1)==0: continue
        txt=lambda d:(d.business_name+' '+d.business_address).str.lower()
        v=TfidfVectorizer(analyzer='char_wb',ngram_range=(3,3),sublinear_tf=True).fit(pd.concat([txt(s1),txt(o)]))
        A=v.transform(txt(o)).astype(np.float32); B=v.transform(txt(s1)).astype(np.float32).T.tocsc()
        b=np.zeros(len(o),int); sc=np.zeros(len(o),np.float32)
        for i in range(0,len(o),2000):
            M=(A[i:i+2000]@B).toarray(); b[i:i+2000]=M.argmax(1); sc[i:i+2000]=M.max(1)
        num_eq=np.array([fn(x)==fn(y) and fn(x)!='' for x,y in zip(o.business_address,s1.business_address.values[b])])
        hi=sc>0.6
        # how many S2/S3 point to each S1 (as best)
        per=np.bincount(b,minlength=len(s1))
        rows.append(dict(split=sp,block=f'{c}:{pat[-12:]}',S1=len(s1),ratio=round(len(o)/len(s1),2),
            frac_hi=round(hi.mean(),3),frac_hi_numeq=round((hi&num_eq).mean(),3),frac_hi_numdiff=round((hi&~num_eq).mean(),3),
            frac_low=round((sc<0.4).mean(),3),S1_no_pointer=round((per==0).mean(),3),
            q50=round(float(np.median(sc)),3)))
print(pd.DataFrame(rows).to_string(index=False))
