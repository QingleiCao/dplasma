/* Review driver (PR 191): the same operation on a TILED and on a distributed LAPACK-storage matrix, results compared. */
#include "common.h"
#include <string.h>
typedef parsec_matrix_block_cyclic_t M_t; typedef parsec_tiled_matrix_t tm;
static int rk, PP, QQ, nb;
static int numroc(int n, int b, int p, int np){ int nblk=n/b, r=(nblk/np)*b, e=nblk%np; if(p<e) r+=b; else if(p==e) r+=n%b; return r; }
static void newT(M_t*A,int mb,int m,int n,parsec_matrix_type_t t){ parsec_matrix_block_cyclic_init(A,t,PARSEC_MATRIX_TILE,rk,mb,nb,m,n,0,0,m,n,PP,QQ,1,1,0,0);
  A->mat=parsec_data_allocate((size_t)A->super.nb_local_tiles*A->super.bsiz*8+8); parsec_data_collection_set_key((parsec_data_collection_t*)A,"T"); }
static void newL(M_t*A,int m,int n){ int r=rk/QQ,c=rk%QQ, ml=numroc(m,nb,r,PP)+3, nl=numroc(n,nb,c,QQ);
  parsec_matrix_block_cyclic_lapack_init(A,PARSEC_MATRIX_DOUBLE,PARSEC_MATRIX_LAPACK,rk,nb,nb,m,n,0,0,m,n,PP,QQ,1,1,0,0,ml,nl);
  A->mat=parsec_data_allocate((size_t)ml*(nl+nb)*8+8); parsec_data_collection_set_key((parsec_data_collection_t*)A,"L"); }
static double diff(parsec_context_t*p, M_t*L, M_t*T){ double nt=dplasma_dlange(p,dplasmaMaxNorm,(tm*)T);
  dplasma_dgeadd(p,dplasmaNoTrans,-1.0,(tm*)T,1.0,(tm*)L); return dplasma_dlange(p,dplasmaMaxNorm,(tm*)L)/(nt>0?nt:1); }
#define TM(x) ((tm*)&(x))
int main(int argc,char**argv){
  int iparam[IPARAM_SIZEOF]; iparam_default_facto(iparam); iparam_default_ibnbmb(iparam,8,32,32);
  parsec_context_t*ctx=setup_parsec(argc,argv,iparam); PASTE_CODE_IPARAM_LOCALS(iparam);
  rk=rank; PP=P; QQ=nodes/P; nb=NB; const char*op=getenv("OP"); int bad=0; double d;
  M_t AT,AL,BT,BL,CT,CL,T1,T2; newT(&AT,nb,N,N,PARSEC_MATRIX_DOUBLE); newL(&AL,N,N); newT(&BT,nb,N,M,PARSEC_MATRIX_DOUBLE); newL(&BL,N,M); newT(&CT,nb,N,M,PARSEC_MATRIX_DOUBLE); newL(&CL,N,M);
  newT(&T1,IB,((N+nb-1)/nb)*IB,N,PARSEC_MATRIX_DOUBLE); newT(&T2,IB,((N+nb-1)/nb)*IB,N,PARSEC_MATRIX_DOUBLE);
  int up[2]={dplasmaLower,dplasmaUpper}, tr[2]={dplasmaNoTrans,dplasmaTrans}, sd[2]={dplasmaLeft,dplasmaRight};
#define REP(name,v) do{ d=(v); if(!(d<1e-9)) bad=1; if(rk==0){ printf("LAP %s diff %.3e %s\n",name,d,(d<1e-9)?"OK":"DIFFERENT"); fflush(stdout);} }while(0)
#define GENS(u) dplasma_dplgsy(ctx,(double)N,dplasmaUpperLower,TM(AT),51); dplasma_dplgsy(ctx,(double)N,dplasmaUpperLower,TM(AL),51)
#define GENR() dplasma_dplrnt(ctx,0,TM(AT),51); dplasma_dplrnt(ctx,0,TM(AL),51)
#define GENB() dplasma_dplrnt(ctx,0,TM(BT),77); dplasma_dplrnt(ctx,0,TM(BL),77); dplasma_dplrnt(ctx,0,TM(CT),78); dplasma_dplrnt(ctx,0,TM(CL),78)
  char nm[64];
#define IS(s) (0==strcmp(op,s))
  if(IS("gen")){ GENS(0); REP("gen",diff(ctx,&AL,&AT)); GENR(); REP("lange1",fabs(dplasma_dlange(ctx,dplasmaOneNorm,TM(AL))-dplasma_dlange(ctx,dplasmaOneNorm,TM(AT)))); REP("langeF",fabs(dplasma_dlange(ctx,dplasmaFrobeniusNorm,TM(AL))-dplasma_dlange(ctx,dplasmaFrobeniusNorm,TM(AT)))); REP("langeI",fabs(dplasma_dlange(ctx,dplasmaInfNorm,TM(AL))-dplasma_dlange(ctx,dplasmaInfNorm,TM(AT)))); }
  for(int u=0;u<2;u++){
    if(IS("potrf")){ GENS(0); int i1=dplasma_dpotrf(ctx,up[u],TM(AT)), i2=dplasma_dpotrf(ctx,up[u],TM(AL)); sprintf(nm,"potrf-%d info %d %d",u,i1,i2); REP(nm,diff(ctx,&AL,&AT)); }
    if(IS("poinv")){ GENS(0); int i1=dplasma_dpoinv(ctx,up[u],TM(AT)), i2=dplasma_dpoinv(ctx,up[u],TM(AL)); sprintf(nm,"poinv-%d info %d %d",u,i1,i2); REP(nm,diff(ctx,&AL,&AT)); }
    if(IS("trtri")){ GENS(0); dplasma_dtrtri(ctx,up[u],dplasmaNonUnit,TM(AT)); dplasma_dtrtri(ctx,up[u],dplasmaNonUnit,TM(AL)); sprintf(nm,"trtri-%d",u); REP(nm,diff(ctx,&AL,&AT)); }
    if(IS("lauum")){ GENS(0); dplasma_dlauum(ctx,up[u],TM(AT)); dplasma_dlauum(ctx,up[u],TM(AL)); sprintf(nm,"lauum-%d",u); REP(nm,diff(ctx,&AL,&AT)); }
    for(int t=0;t<2;t++){
      if(IS("trsm")){ GENS(0); GENB(); dplasma_dtrsm(ctx,dplasmaLeft,up[u],tr[t],dplasmaNonUnit,1.0,TM(AT),TM(BT)); dplasma_dtrsm(ctx,dplasmaLeft,up[u],tr[t],dplasmaNonUnit,1.0,TM(AL),TM(BL)); sprintf(nm,"trsm-L%d%d",u,t); REP(nm,diff(ctx,&BL,&BT)); }
      if(IS("trsmr")){ GENS(0); M_t XT,XL; newT(&XT,nb,M,N,PARSEC_MATRIX_DOUBLE); newL(&XL,M,N); dplasma_dplrnt(ctx,0,TM(XT),77); dplasma_dplrnt(ctx,0,TM(XL),77); dplasma_dtrsm(ctx,dplasmaRight,up[u],tr[t],dplasmaNonUnit,1.0,TM(AT),TM(XT)); dplasma_dtrsm(ctx,dplasmaRight,up[u],tr[t],dplasmaNonUnit,1.0,TM(AL),TM(XL)); sprintf(nm,"trsm-R%d%d",u,t); REP(nm,diff(ctx,&XL,&XT)); }
      if(IS("trmm")){ GENR(); GENB(); dplasma_dtrmm(ctx,dplasmaLeft,up[u],tr[t],dplasmaNonUnit,1.0,TM(AT),TM(BT)); dplasma_dtrmm(ctx,dplasmaLeft,up[u],tr[t],dplasmaNonUnit,1.0,TM(AL),TM(BL)); sprintf(nm,"trmm-L%d%d",u,t); REP(nm,diff(ctx,&BL,&BT)); }
      if(IS("trmmr")){ GENR(); M_t XT,XL; newT(&XT,nb,M,N,PARSEC_MATRIX_DOUBLE); newL(&XL,M,N); dplasma_dplrnt(ctx,0,TM(XT),77); dplasma_dplrnt(ctx,0,TM(XL),77); dplasma_dtrmm(ctx,dplasmaRight,up[u],tr[t],dplasmaNonUnit,1.0,TM(AT),TM(XT)); dplasma_dtrmm(ctx,dplasmaRight,up[u],tr[t],dplasmaNonUnit,1.0,TM(AL),TM(XL)); sprintf(nm,"trmm-R%d%d",u,t); REP(nm,diff(ctx,&XL,&XT)); }
      if(IS("syrk")){ GENS(0); M_t XT,XL; newT(&XT,nb,t?M:N,t?N:M,PARSEC_MATRIX_DOUBLE); newL(&XL,t?M:N,t?N:M); dplasma_dplrnt(ctx,0,TM(XT),77); dplasma_dplrnt(ctx,0,TM(XL),77); dplasma_dsyrk(ctx,up[u],tr[t],0.5,TM(XT),1.0,TM(AT)); dplasma_dsyrk(ctx,up[u],tr[t],0.5,TM(XL),1.0,TM(AL)); sprintf(nm,"syrk-%d%d",u,t); REP(nm,diff(ctx,&AL,&AT)); }
      if(IS("syr2k")){ GENS(0); M_t XT,XL,YT,YL; newT(&XT,nb,t?M:N,t?N:M,PARSEC_MATRIX_DOUBLE); newL(&XL,t?M:N,t?N:M); newT(&YT,nb,t?M:N,t?N:M,PARSEC_MATRIX_DOUBLE); newL(&YL,t?M:N,t?N:M); dplasma_dplrnt(ctx,0,TM(XT),77); dplasma_dplrnt(ctx,0,TM(XL),77); dplasma_dplrnt(ctx,0,TM(YT),79); dplasma_dplrnt(ctx,0,TM(YL),79); dplasma_dsyr2k(ctx,up[u],tr[t],0.5,TM(XT),TM(YT),1.0,TM(AT)); dplasma_dsyr2k(ctx,up[u],tr[t],0.5,TM(XL),TM(YL),1.0,TM(AL)); sprintf(nm,"syr2k-%d%d",u,t); REP(nm,diff(ctx,&AL,&AT)); }
      if(IS("symm")&&t==0){ GENS(0); GENB(); dplasma_dsymm(ctx,sd[0],up[u],0.5,TM(AT),TM(BT),1.0,TM(CT)); dplasma_dsymm(ctx,sd[0],up[u],0.5,TM(AL),TM(BL),1.0,TM(CL)); sprintf(nm,"symm-L%d",u); REP(nm,diff(ctx,&CL,&CT)); }
      if(IS("gemm")){ /* C(N,N) = op(A) op(B), u,t = transA,transB */ M_t XT,XL,YT,YL; newT(&XT,nb,u?M:N,u?N:M,PARSEC_MATRIX_DOUBLE); newL(&XL,u?M:N,u?N:M); newT(&YT,nb,t?N:M,t?M:N,PARSEC_MATRIX_DOUBLE); newL(&YL,t?N:M,t?M:N); GENR(); dplasma_dplrnt(ctx,0,TM(XT),77); dplasma_dplrnt(ctx,0,TM(XL),77); dplasma_dplrnt(ctx,0,TM(YT),79); dplasma_dplrnt(ctx,0,TM(YL),79); dplasma_dgemm(ctx,tr[u],tr[t],0.5,TM(XT),TM(YT),1.0,TM(AT)); dplasma_dgemm(ctx,tr[u],tr[t],0.5,TM(XL),TM(YL),1.0,TM(AL)); sprintf(nm,"gemm-%d%d",u,t); REP(nm,diff(ctx,&AL,&AT)); }
    } }
  if(IS("getrf_nopiv")){ GENS(0); dplasma_dgetrf_nopiv(ctx,TM(AT)); dplasma_dgetrf_nopiv(ctx,TM(AL)); REP("getrf_nopiv",diff(ctx,&AL,&AT)); }
  if(IS("getrf_1d")){ GENR(); M_t I1,I2; newT(&I1,1,1,N,PARSEC_MATRIX_INTEGER); newT(&I2,1,1,N,PARSEC_MATRIX_INTEGER); dplasma_dgetrf_1d(ctx,TM(AT),TM(I1)); dplasma_dgetrf_1d(ctx,TM(AL),TM(I2)); REP("getrf_1d",diff(ctx,&AL,&AT)); }
  if(IS("geqrf")){ GENR(); dplasma_dgeqrf(ctx,TM(AT),TM(T1)); dplasma_dgeqrf(ctx,TM(AL),TM(T2)); REP("geqrf-T",diff(ctx,&T2,&T1)); REP("geqrf",diff(ctx,&AL,&AT)); }
  if(IS("ormqr")){ for(int t=0;t<2;t++){ GENR(); GENB(); dplasma_dgeqrf(ctx,TM(AT),TM(T1)); dplasma_dgeqrf(ctx,TM(AL),TM(T2)); dplasma_dormqr(ctx,dplasmaLeft,tr[t],TM(AT),TM(T1),TM(BT)); dplasma_dormqr(ctx,dplasmaLeft,tr[t],TM(AL),TM(T2),TM(BL)); sprintf(nm,"ormqr-L%d",t); REP(nm,diff(ctx,&BL,&BT)); } }
  if(IS("orgqr")){ GENR(); dplasma_dgeqrf(ctx,TM(AT),TM(T1)); dplasma_dgeqrf(ctx,TM(AL),TM(T2)); M_t XT,XL; newT(&XT,nb,N,N,PARSEC_MATRIX_DOUBLE); newL(&XL,N,N); dplasma_dorgqr(ctx,TM(AT),TM(T1),TM(XT)); dplasma_dorgqr(ctx,TM(AL),TM(T2),TM(XL)); REP("orgqr",diff(ctx,&XL,&XT)); }
  if(IS("gelqf")){ GENR(); dplasma_dgelqf(ctx,TM(AT),TM(T1)); dplasma_dgelqf(ctx,TM(AL),TM(T2)); REP("gelqf",diff(ctx,&AL,&AT)); }
  if(IS("ormlq")){ GENR(); GENB(); dplasma_dgelqf(ctx,TM(AT),TM(T1)); dplasma_dgelqf(ctx,TM(AL),TM(T2)); dplasma_dormlq(ctx,dplasmaLeft,dplasmaNoTrans,TM(AT),TM(T1),TM(BT)); dplasma_dormlq(ctx,dplasmaLeft,dplasmaNoTrans,TM(AL),TM(T2),TM(BL)); REP("ormlq",diff(ctx,&BL,&BT)); }
  if(rk==0) printf("LAPEND %s bad=%d\n",op,bad);
  cleanup_parsec(ctx,iparam); return bad; }
