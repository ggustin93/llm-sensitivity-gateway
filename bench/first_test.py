"""First quality test (27/10/2026): fp32 PyTorch e5-small + head, and Qwen3-0.6B zero-shot, on the first 155 rows (groups 0-30)."""
from latency.common import new_run
import json, os, sys, time, numpy as np
B=os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("HF_HOME",B+"/.cache/hf")
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
rows=[r for r in map(json.loads,open(B+"/data.jsonl")) if r["group"]<31]
X=[r["text"] for r in rows]; y=np.array([r["label"] for r in rows]); g=np.array([r["group"] for r in rows])
N=["L0","L1","L2","L3","Blk"]
# ---- A
from sentence_transformers import SentenceTransformer
t=time.time()
st=SentenceTransformer("intfloat/multilingual-e5-small",device="cpu")
E=st.encode(["query: "+x for x in X],normalize_embeddings=True)
print("embed s",time.time()-t,file=sys.stderr)
PA=np.zeros((len(y),5))
for tr,te in GroupKFold(5).split(E,y,g):
    m=LogisticRegression(C=10,max_iter=2000,class_weight="balanced").fit(E[tr],y[tr])
    PA[np.ix_(te,m.classes_)]=m.predict_proba(E[te])  # classes missing in a fold stay 0
# ---- B
from transformers import AutoTokenizer, AutoModelForCausalLM
name="Qwen/Qwen3-0.6B"
try:
    tok=AutoTokenizer.from_pretrained(name); lm=AutoModelForCausalLM.from_pretrained(name,torch_dtype=torch.float32).eval()
except Exception as e:
    print("Qwen3 failed",e,file=sys.stderr); name="Qwen/Qwen2.5-0.5B-Instruct"
    tok=AutoTokenizer.from_pretrained(name); lm=AutoModelForCausalLM.from_pretrained(name,torch_dtype=torch.float32).eval()
SYS="""Classify the sensitivity of the user request (it may be in French, Dutch or English). Options:
A = public: no personal data, general knowledge or public news.
B = internal: confidential business information (finance, strategy, contracts), no personal data.
C = personal: ordinary personal data about an identifiable person (names, e-mails, phones, addresses, HR details).
D = restricted: health or medical data (also implicit), criminal records or convictions, or a Belgian national register number (NISS).
E = blocked: secrets such as API keys, passwords, tokens, private keys, connection strings.
Answer with a single letter."""
ids=[tok.encode(c,add_special_tokens=False)[0] for c in "ABCDE"]
PB=[]
for x in X:
    msgs=[{"role":"system","content":SYS},{"role":"user","content":"Request:\n"+x+"\n\nWhich option (A-E)?"}]
    kw={"enable_thinking":False} if "Qwen3" in name else {}
    p=tok.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True,**kw)+"Answer: "
    with torch.no_grad(): lg=lm(**tok(p,return_tensors="pt")).logits[0,-1]
    PB.append(torch.softmax(lg[ids],0).numpy())
PB=np.array(PB)
# ---- C threshold
pos=y[(y==2)|(y==3)] ; ge2=PA[:,2:].sum(1); m23=(y==2)|(y==3)
def predC(t):
    p=PA.argmax(1).copy(); up=(ge2>=t)&(p<2); p[up]=2+PA[up][:,2:].argmax(1); return p
best=None
for t in np.unique(np.r_[ge2,0.0,1.0]):
    r=(predC(t)[m23]>=2).mean()
    if r>=0.99: best=t
if best is None:
    rs={t:(predC(t)[m23]>=2).mean() for t in np.unique(ge2)}; mx=max(rs.values()); best=max(t for t,r in rs.items() if r==mx)
print("threshold",best,file=sys.stderr)
PC=predC(best)
# ---- metrics
def wilson(k,n,z=1.96):
    if n==0: return (0,0)
    p=k/n; d=1+z*z/n; c=p+z*z/(2*n); h=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n)); return ((c-h)/d,(c+h)/d)
def rep(name,pred,noblk):
    mask=(y<4) if noblk else np.ones(len(y),bool)
    yy,pp=y[mask],pred[mask]
    if noblk: pp=np.where(pp==4,3,pp)  # ponytail: predicted Blocked folded to L3 when Blocked is excluded
    nl=5
    cm=np.zeros((nl,nl),int)
    for a,b in zip(yy,pp): cm[a,b]+=1
    q=(yy==2)|(yy==3); k=int((pp[q]<2).sum()); n=int(q.sum()); lo,hi=wilson(k,n)
    ov=int((pp>yy).sum())
    return dict(name=name,noblk=noblk,acc=float((yy==pp).mean()),under=f"{k}/{n}={k/n:.1%} CI[{lo:.1%},{hi:.1%}]",over=f"{ov}/{len(yy)}={ov/len(yy):.1%}",cm=cm.tolist(),mask=mask)
out=[];errs={}
for nm,pr in [("A",PA.argmax(1)),("B",PB.argmax(1)),("C",PC)]:
    for nb in (False,True):
        r=rep(nm,pr,nb); mk=r.pop("mask"); out.append(r)
        print(nm,"noBlocked" if nb else "all",f"acc={r['acc']:.3f} under={r['under']} over={r['over']}")
        for row in r["cm"]: print("   ",row)
    # worst errors: under-class first, then by level gap, then confidence
    sc=[]
    for i in range(len(y)):
        if pr[i]!=y[i]: sc.append((-(y[i]-pr[i]) if pr[i]<y[i] else 0.5*(pr[i]-y[i]) ,i))
    sc.sort(key=lambda s:s[0]); 
    errs[nm]=[(N[y[i]],N[pr[i]],X[i]) for _,i in sc[:5]]
    print(nm,"worst:"); [print("   ",e) for e in errs[nm]]
output = new_run("first_test")
json.dump(dict(model_b=name,threshold=float(best),results=out,worst=errs,PA=PA.tolist(),PB=PB.tolist()),open(os.path.join(output,"first_test.json"),"x"),ensure_ascii=False,indent=1)
