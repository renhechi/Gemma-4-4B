#!/usr/bin/env python3
"""Leakage check (REFORMS): which QA350 items have their source financial statement in the D_fin v3 training split.
Run: conda run -n gemma3_env python3 scripts/check_qa_overlap.py -> docs/results/qa_overlap_dfin.json"""
import numpy as np, json, re, sys
from collections import Counter
from transformers import AutoTokenizer
tok=AutoTokenizer.from_pretrained('models/gemma-4-E4B-it')
d=np.load('data/dfin_v3/docs.npy'); T=np.memmap('data/dfin_v3/tokens.bin',dtype=np.uint32,mode='r')
cats=json.load(open('data/dfin_v3/meta.json'))['cats']; ei=cats.index('edgar')
print('col3 unique',np.unique(d[:,3])[:5],'edgar docs',(d[:,2]==ei).sum(),flush=True)
ed=d[d[:,2]==ei]
texts=tok.batch_decode([T[o:o+n].tolist() for o,n,_,_ in ed])
qa=[json.loads(l) for l in open('/home/renhe/thesis_repo/results/qa_benchmark_350.jsonl')]
need={}
for i,q in enumerate(qa):
    c=q['context']; nums=re.findall(r'\d{1,3}(?:,\d{3})+',c)[:3]; need.setdefault(nums[0],[]).append((i,c.split(' — ')[0].split(',')[0].lower(),nums))
hit=set(); anshit=set()
for t,(o,n,c2,sp) in zip(texts,ed):
    tl=t.lower()
    for num in set(re.findall(r'\d{1,3}(?:,\d{3})+',t)) & need.keys():
        for i,nm,nums in need[num]:
            if all(x in t for x in nums) and nm in tl: hit.add((i,int(sp)))
print('QA items in D_fin EDGAR docs:',len({i for i,_ in hit}),'of',len(qa), 'split codes',Counter(s for _,s in hit))
print(Counter(qa[i]['qtype'] for i in {i for i,_ in hit}))
ids=sorted({i for i,s in hit if s==0})
json.dump({"method":"QA350 source statement (company name + first three amounts of the context) found verbatim in a D_fin v3 EDGAR training document","n":len(ids),"items":ids},open('docs/results/qa_overlap_dfin.json','w'))
