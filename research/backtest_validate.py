# -*- coding: utf-8 -*-
"""Full-universe validation of chosen BLC config + inspect 600749. Read-only."""
import sqlite3, time
import numpy as np
DB="/home/ubuntu/stock_ai/data/stock_ai.db"
def conn_ro(): return sqlite3.connect(f"file:{DB}?mode=ro",uri=True,timeout=60)
t0=time.time(); c=conn_ro()
name_map=dict(c.execute("SELECT code,name FROM stocks").fetchall())
all_codes=[r[0] for r in c.execute("SELECT DISTINCT code FROM kline_daily").fetchall()]
def eligible(code):
    if code.startswith("3") or code.startswith("68"): return False
    nm=name_map.get(code,"")
    return not("ST" in nm or "退" in nm or nm.startswith("*"))
codes=[x for x in all_codes if eligible(x)]
print(f"[universe] eligible={len(codes)}")
def rsi(close,period=6):
    delta=np.diff(close,prepend=close[0])
    up=np.where(delta>0,delta,0.0); dn=np.where(delta<0,-delta,0.0)
    a=1.0/period; au=np.zeros_like(close); ad=np.zeros_like(close); au[0]=up[0]; ad[0]=dn[0]
    for i in range(1,len(close)): au[i]=(1-a)*au[i-1]+a*up[i]; ad[i]=(1-a)*ad[i-1]+a*dn[i]
    rs=au/np.where(ad==0,1e-9,ad); return 100-100/(1+rs)
def ma(x,n):
    out=np.full_like(x,np.nan); cs=np.cumsum(x); out[n-1:]=(cs[n-1:]-np.concatenate(([0],cs[:-n])))/n; return out

# chosen config
DD=0.30; TOPLB=160; LOWW=5; VOL=1.8; TP=4.0; SL=15.0; MAXH=25

def load(code):
    rows=c.execute("SELECT date,open,high,low,close,volume FROM kline_daily WHERE code=? ORDER BY date",(code,)).fetchall()
    if len(rows)<200: return None
    d=np.array([r[0] for r in rows]); o=np.array([r[1] for r in rows],float)
    h=np.array([r[2] for r in rows],float); l=np.array([r[3] for r in rows],float)
    cl=np.array([r[4] for r in rows],float); v=np.array([r[5] for r in rows],float)
    return dict(d=d,o=o,h=h,l=l,cl=cl,v=v,ma5=ma(cl,5),vma5=ma(v,5))

def entry(F,i):
    cl=F['cl']
    if cl[i]<3 or cl[i]>120: return False
    s=i-TOPLB
    if s<5: return False
    HT=F['h'][s:i].max(); ti=s+int(np.argmax(F['h'][s:i]))
    if i-ti<20: return False
    if (HT-cl[i])/HT<DD: return False
    lw=max(0,i-40); lli=lw+int(np.argmin(F['l'][lw:i+1]))
    if i-lli>LOWW: return False
    if cl[i]<=F['o'][i]: return False
    if cl[i]<=cl[i-1]: return False
    if np.isnan(F['ma5'][i]) or cl[i]<F['ma5'][i]: return False
    if np.isnan(F['vma5'][i]) or F['v'][i]<VOL*F['vma5'][i]: return False
    return True

def sim(F,i):
    bp=F['o'][i+1]; n=len(F['cl'])
    if bp<=0: return None
    end=min(i+1+int(MAXH),n-1)
    for j in range(i+2,end+1):
        if F['l'][j]<=bp*(1-SL/100): return -SL
        if F['h'][j]>=bp*(1+TP/100): return TP
    if end>i+1: return (F['cl'][end]-bp)/bp*100
    return None

trades=[]; per_code_679=[]
for code in codes:
    F=load(code)
    if F is None: continue
    n=len(F['cl']); i=170
    while i<n-2:
        if entry(F,i):
            r=sim(F,i)
            if r is not None:
                trades.append((F['d'][i],r))
                if code=="600749": per_code_679.append((F['d'][i],round(F['cl'][i],2),round(r,2)))
                i+=4
        i+=1
print(f"[scan] {time.time()-t0:.1f}s  trades={len(trades)}")
p=np.array([t[1] for t in trades])
print(f"OVERALL n={len(p)} wr={ (p>0).mean()*100:.1f}% avg={p.mean():+.2f}%")
yrs={}
for dt,x in trades: yrs.setdefault(dt[:4],[]).append(x)
for y,v in sorted(yrs.items()):
    a=np.array(v); print(f"  {y}: n={len(a):5d} wr={(a>0).mean()*100:5.1f}% avg={a.mean():+.2f}%")
print("600749 signals:", per_code_679)
# recent 2026 signals sample
rec=sorted([t for t in trades if t[0]>='2026-01-01'])[-10:]
print("recent 2026 trades (date,pnl):", [(d,round(x,1)) for d,x in rec])
c.close()
print(f"[done] {time.time()-t0:.1f}s")
