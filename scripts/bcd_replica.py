# Replica of dplasma_zgemm_New_ex selection + dplasma_zgemm_gpu_new b/c/d sizing (zgemm_wrapper.c),
# used only to pick configurations; the real values are read from the binaries with gdb.
import math, itertools
def cdiv(a,b): return -((-a)//b)
def wid(nt, g, blk):
    while True:
        nb = cdiv(nt, g*blk)
        if nb <= 1 or nt-(nb-1)*g*blk >= g: return blk
        blk += 1
def sizing(M,N,K,t,P,Q,ngpu,blocks,threads=2,eltsize=512*1024,elem=8,clamp_cpg=True):
    mt,nt,kt = cdiv(M,t),cdiv(N,t),cdiv(K,t)
    nbpt = cdiv(t*t*elem, eltsize); ntpg = blocks//nbpt
    nodes=P*Q
    LA = max(mt,nt) if nodes==1 else max(math.ceil(3*threads*nodes/(mt*nt)),2)
    active = mt*nt//(P*Q) + LA*mt//P + LA*nt//Q
    paced = active > 0.95*ntpg
    fact=1
    while fact<mt and fact<nt and ((mt//fact)*(nt//fact))//(P*Q*ngpu) > ntpg*0.75: fact+=1
    b,c = max(mt//(P*fact),1), max(nt//(Q*fact),1)
    cpg = c//ngpu
    if clamp_cpg: cpg=max(cpg,1)
    maxd = int((ntpg - b*cpg)/(b+cpg)) - 1   # C int division truncates toward 0
    d = max(min(maxd,kt),1)
    return dict(mt=mt,nt=nt,kt=kt,ntpg=ntpg,paced=paced,fact=fact,b=b,c=c,cpg=cpg,d=d,
                bw=wid(mt,P,b),cw=wid(nt,Q,c))
rows=[]
for (P,Q) in [(1,1),(2,2),(4,1)]:
  for M,N,K in itertools.product([3200,6400,12800,19200],[320,640,960],[6400,12800,19200]):
    for blocks in [21,41,61,101,201,401]:
      a=sizing(M,N,K,320,P,Q,2,blocks,clamp_cpg=False); n=sizing(M,N,K,320,P,Q,2,blocks)
      if a['paced'] and a['d']!=n['d']:
        rows.append((P,Q,M,N,K,blocks,a['ntpg'],a['b'],a['c'],a['d'],n['d'], a['b']*1 + a['d']*(a['b']+1), n['b']*1+n['d']*(n['b']+1)))
print("P Q M N K blocks ntpg b c d_before d_after tiles_on_busy_gpu_before tiles_after")
for r in rows[:60]: print(*r)
print(len(rows),"configs differ")
