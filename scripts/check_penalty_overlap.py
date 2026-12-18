import json,glob,re,unicodedata
def norm(s): return re.sub(r"\s+","",unicodedata.normalize("NFC",s))
corpus=[]
for fp in sorted(glob.glob("/home/renhe/gemma3_corpus_v2/penalty/*.jsonl")):
    for l in open(fp,errors="ignore"):
        try: r=json.loads(l)
        except: continue
        corpus.append(norm(r.get("text") or r.get("content") or ""))
big="\n".join(corpus); print("penalty docs",len(corpus),"chars",len(big))
cases=[json.loads(l) for l in open("/home/renhe/thesis_repo/results/penalty_task/cases.jsonl")]
W=20; cov=[]
for c in cases:
    for field in ("facts",):
        t=norm(c[field]); segs=[s for s in re.split(r"〔[^〕]*〕|○+",t) if len(s)>=W]
        wins=[s[i:i+W] for s in segs for i in range(0,len(s)-W+1,W)]
        cov.append(sum(w in big for w in wins)/len(wins) if wins else None)
v=[x for x in cov if x is not None]
print("cases with windows",len(v),"mean cov %.3f"%(sum(v)/len(v)),"cov>=0.5:",sum(x>=0.5 for x in v),"cov>=0.9:",sum(x>=0.9 for x in v),"cov==0:",sum(x==0 for x in v))
