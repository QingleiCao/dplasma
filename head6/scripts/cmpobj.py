import os,subprocess,sys,hashlib,collections
from concurrent.futures import ThreadPoolExecutor
R='/home/qcao3/review-pr191.Ug8qSY'; a,b=f'{R}/b-pre-Release/src',f'{R}/b-head-Release/src'
objs=[]
for d,_,fs in os.walk(b):
    for f in fs:
        if f.endswith('.o'): objs.append(os.path.relpath(os.path.join(d,f),b))
def text(p):
    # disassembly without addresses/symbol numbering: strip the names that carry JDF line numbers
    r=subprocess.run(['objdump','-d','--no-show-raw-insn','-w',p],capture_output=True,text=True).stdout
    import re
    out=[]
    for l in r.splitlines():
        if ':\t' not in l and '>:' not in l: continue
        l=re.sub(r'_line_\d+','_line_N',l); l=re.sub(r'inline_c_expr\d+','inline_c_exprN',l); out.append(l.split(':',1)[1] if ':\t' in l else l.split(' ',1)[-1])
    return out
def one(o):
    pa=os.path.join(a,o)
    if not os.path.exists(pa): return o,'missing',0
    x,y=text(pa),text(os.path.join(b,o))
    if x==y: return o,'same',0
    n=sum(1 for i,j in zip(x,y) if i!=j)+abs(len(x)-len(y)); return o,'diff',(len(x),len(y),n)
with ThreadPoolExecutor(8) as ex: res=list(ex.map(one,objs))
print(collections.Counter(s for _,s,_ in res))
for o,s,n in sorted(res):
    if s!='same': print(s,n,o)
