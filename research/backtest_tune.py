# -*- coding: utf-8 -*-
"""BLC tuning v4: wave reversal + low-TP/wide-SL exit; refine entry. Read-only."""
import sqlite3, sys, time, random
import numpy as np
DB="/home/ubuntu/stock_ai/data/stock_ai.db"
SAMPLE=int(sys.argv[1]) if len(sys.argv)>1 else 800
def conn_ro(): return sqlite3.connect(f"file:{DB}?mode=ro",uri=True,timeout=60)
t0=time.time(); c=conn_ro()
name_map=dict(c.execute("SELECT code,name FROM stocks").fetchall())
all_codes=[r[0] for r in c.execute("SELECT DISTINCT code FROM kline_daily").fetchall()]
def eligible(code):
    if code.startswith("3") or code.startswith("68"): return False
    nm=name_map.get(code,"")
    return not("ST" in nm or "退" in nm or nm.startswith("*"))
codes=[x for x in all_codes if eligible(x)]
random.seed(7)
if SAMPLE and SAMPLE<len(codes): codes=random.sample(codes,SAMPLE)
def rsi(close,period=6):
    delta=np.diff(close,prepend=close[0])
    up=np.where(delta>0,delta,0.0); dn=np.where(delta<0,-delta,0.0)
    a=1.0/period; au=np.zeros_like(close); ad=np.zeros_like(close); au[0]=up[0]; ad[0]=dn[0]
    for i in range(1,len(close)): au[i]=(1-a)*au[i-1]+a*up[i]; ad[i]=(1-a)*ad[i-1]+a*dn[i]
    rs=au/np.where(ad==0,1e-9,ad); return 100-100/(1+rs)
def ma(x,n):
    out=np.full_like(x,np.nan); cs=np.cumsum(x); out[n-1:]=(cs[n-1:]-np.concatenate(([0],cs[:-n])))/n; return out
feat={}
for code in codes:
    rows=c.execute("SELECT date,open,high,low,close,volume FROM kline_daily WHERE code=? ORDER BY date",(code,)).fetchall()
    if len(rows)<200: continue
    d=np.array([r[0] for r in rows]); o=np.array([r[1] for r in rows],float)
    h=np.array([r[2] for r in rows],float); l=np.array([r[3] for r in rows],float)
    cl=np.array([r[4] for r in rows],float); v=np.array([r[5] for r in rows],float)
    feat[code]=dict(d=d,o=o,h=h,l=l,cl=cl,v=v,ma5=ma(cl,5),ma20=ma(cl,20),ma60=ma(cl,60),r6=rsi(cl,6),vma5=ma(v,5))
c.close(); print(f"[load] {len(feat)} codes ({time.time()-t0:.1f}s)")

def entry_wave(F,i,dd_min=0.30,top_lb=160,low_within=6,vol_mult=1.6,green_min=0.0):
    cl=F['cl']
    if cl[i]<3 or cl[i]>120: return False
    s=i-top_lb
    if s<5: return False
    HT=F['h'][s:i].max(); ti=s+int(np.argmax(F['h'][s:i]))
    if i-ti<20: return False
    if (HT-cl[i])/HT<dd_min: return False
    lw=max(0,i-40); lli=lw+int(np.argmin(F['l'][lw:i+1]))
    if i-lli>low_within: return False
    if cl[i]<=F['o'][i]*(1+green_min): return False
    if cl[i]<=cl[i-1]: return False
    if np.isnan(F['ma5'][i]) or cl[i]<F['ma5'][i]: return False
    if np.isnan(F['vma5'][i]) or F['v'][i]<vol_mult*F['vma5'][i]: return False
    return True

def tpsl(tp,sl,maxh,**kw):
    tr=[]
    for code,F in feat.items():
        n=len(F['cl']); i=170
        while i<n-2:
            if entry_wave(F,i,**kw):
                bp=F['o'][i+1]
                if bp>0:
                    end=min(i+1+maxh,n-1); r=None
                    for j in range(i+2,end+1):
                        if F['l'][j]<=bp*(1-sl/100): r=-sl; break
                        if F['h'][j]>=bp*(1+tp/100): r=tp; break
                    if r is None: r=(F['cl'][end]-bp)/bp*100
                    tr.append((F['d'][i],r)); i+=4
            i+=1
    return tr
def rep(name,tr):
    if not tr: print(f"{name:48s}| NO TRADES"); return
    p=np.array([t[1] for t in tr]); wr=(p>0).mean()*100
    m=np.array([x for (dt,x) in tr if dt>='2026-01-01'])
    wr26=(m>0).mean()*100 if len(m) else float('nan')
    yrs={}
    for dt,x in tr:
        y=dt[:4]; yrs.setdefault(y,[]).append(x)
    ybits=" ".join(f"{y}:{(np.array(v)>0).mean()*100:.0f}%({len(v)})" for y,v in sorted(yrs.items()))
    print(f"{name:48s}| n={len(tr):5d} wr={wr:5.1f}% avg={p.mean():+5.2f}% | 26 n={len(m):4d} wr={wr26:5.1f}% | {ybits}")

print("\n=== exit grid (entry dd0.30 vol1.6 low_within6) ===")
for tp in (3,4,5,6):
    for sl in (12,15,20):
        rep(f"tp{tp} sl{sl} mh25", tpsl(tp,sl,25,dd_min=0.30,vol_mult=1.6,low_within=6))
print("\n=== entry tightening (tp4 sl15 mh25) ===")
for dd in (0.30,0.35):
    for vm in (1.6,2.0):
        for lw in (4,6):
            rep(f"dd{dd} vol{vm} lw{lw}", tpsl(4,15,25,dd_min=dd,vol_mult=vm,low_within=lw))
print(f"[done] {time.time()-t0:.1f}s")
