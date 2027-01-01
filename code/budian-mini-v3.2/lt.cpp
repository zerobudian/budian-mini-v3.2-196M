#include <cublasLt.h>
#include <cstdint>
struct Plan {
 cublasLtHandle_t h{};
 cublasLtMatmulDesc_t op{};
 cublasLtMatrixLayout_t a{},b{},c{};
 cublasLtMatmulHeuristicResult_t res[32]{};
 int count=0;
 ~Plan(){if(c)cublasLtMatrixLayoutDestroy(c);if(b)cublasLtMatrixLayoutDestroy(b);if(a)cublasLtMatrixLayoutDestroy(a);if(op)cublasLtMatmulDescDestroy(op);if(h)cublasLtDestroy(h);}
};
extern "C" void release(Plan*p){delete p;}
extern "C" int init(Plan** out,int m,int n,int k,int ta,int tb){
 Plan *p=new Plan();
 *out=p;
 #define CHECK(x) if((x)!=CUBLAS_STATUS_SUCCESS)return -__LINE__
 CHECK(cublasLtCreate(&p->h));
 CHECK(cublasLtMatmulDescCreate(&p->op,CUBLAS_COMPUTE_32F,CUDA_R_32F));
 auto t1=tb?CUBLAS_OP_T:CUBLAS_OP_N,t2=ta?CUBLAS_OP_T:CUBLAS_OP_N;
 CHECK(cublasLtMatmulDescSetAttribute(p->op,CUBLASLT_MATMUL_DESC_TRANSA,&t1,sizeof(t1)));
 CHECK(cublasLtMatmulDescSetAttribute(p->op,CUBLASLT_MATMUL_DESC_TRANSB,&t2,sizeof(t2)));
 CHECK(cublasLtMatrixLayoutCreate(&p->a,CUDA_R_16BF,tb?k:n,tb?n:k,tb?k:n));
 CHECK(cublasLtMatrixLayoutCreate(&p->b,CUDA_R_16BF,ta?m:k,ta?k:m,ta?m:k));
 CHECK(cublasLtMatrixLayoutCreate(&p->c,CUDA_R_16BF,n,m,n));
 cublasLtMatmulPreference_t pref;
 CHECK(cublasLtMatmulPreferenceCreate(&pref));
 size_t sz=32<<20;
 CHECK(cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&sz,sizeof(sz)));
 auto s=cublasLtMatmulAlgoGetHeuristic(p->h,p->op,p->a,p->b,p->c,p->c,pref,32,p->res,&p->count);
 cublasLtMatmulPreferenceDestroy(pref);
 CHECK(s);
 return p->count;
}
extern "C" int run(Plan*p,int i,void*x,void*y,void*z,void*buf,cudaStream_t stream){
 if(i<0||i>=p->count||p->res[i].state!=CUBLAS_STATUS_SUCCESS)return -1;
 float alpha=1,beta=0;
 return cublasLtMatmul(p->h,p->op,&alpha,y,p->a,x,p->b,&beta,z,p->c,z,p->c,&p->res[i].algo,buf,32<<20,stream);
}
