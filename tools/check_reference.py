"""Compare regenerated table cells with the numerical reference files."""
from pathlib import Path
import csv,math
root=Path(__file__).resolve().parents[1]
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.reader(f))
for p in sorted((root/'reference').glob('*.csv')):
    a=rows(p);b=rows(root/'output'/p.name)
    if len(a)!=len(b):raise ValueError(p.name)
    for i,(u,v) in enumerate(zip(a,b),1):
        if len(u)!=len(v):raise ValueError((p.name,i))
        for s,t in zip(u,v):
            if s==t:continue
            try:match=math.isclose(float(s),float(t),rel_tol=1e-11,abs_tol=1e-11)
            except ValueError:match=False
            if not match:raise ValueError((p.name,i,s,t))
    print(p.name,'OK')
