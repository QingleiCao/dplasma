import re,subprocess,collections
from concurrent.futures import ThreadPoolExecutor
R='/home/qcao3/review-pr191.Ug8qSY'
objs=[l.split()[-1] for l in open(R+'/logs/cmpobj.txt') if l.startswith('diff')]
def text(p):
    out=[]
    for l in subprocess.run(['objdump','-dr','--no-show-raw-insn','-w',p],capture_output=True,text=True).stdout.splitlines():
        if ':\t' in l: l=l.split(':',1)[1]
        elif '>:' in l: l=l.split(' ',1)[-1]
        else: continue
        out.append(re.sub(r'atline_\d+','atline_N',re.sub(r'_line_\d+','_line_N',re.sub(r'inline_c_expr\d+','inline_c_exprN',l))))
    return out
imm=re.compile(r'\$0x([0-9a-f]+)')
def one(o):
    x,y=(text(f'{R}/b-{t}-Release/src/{o}') for t in ('pre','head'))
    if len(x)!=len(y): return o,None,[('len',len(x),len(y))]
    d=collections.Counter(); odd=[]
    for i,j in zip(x,y):
        if i==j: continue
        a,b=imm.findall(i),imm.findall(j)
        if imm.sub('$I',i)==imm.sub('$I',j) and len(a)==1: d[int(b[0],16)-int(a[0],16)]+=1
        else: odd.append((i.strip()[:110],j.strip()[:110]))
    return o,d,odd
with ThreadPoolExecutor(16) as ex: res=list(ex.map(one,objs))
tot=collections.Counter(); nodd=0
for o,d,odd in res:
    if d: tot[(min(d),max(d))]+=1
    if odd: nodd+=1; print('ODD',o,len(odd),odd[:2])
print('files',len(res),'with non-immediate differences',nodd); print('range of immediate shift per file',tot.most_common(12))
