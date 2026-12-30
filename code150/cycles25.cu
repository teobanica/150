// Tangent equations in Fourier bases of permutation cycles.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <algorithm>
#define CHECK(cmd) do {cudaError_t e=(cmd);if(e!=cudaSuccess){fprintf(stderr,"%s\n",cudaGetErrorString(e));exit(2);}}while(0)
constexpr int N=25, total_cases=3200000, side=26;
using small=unsigned char;
__device__ inline int root(small *t,int a){
    while(t[a]!=a){t[a]=t[t[a]];a=t[a];} return a;
}
__global__ void scan(unsigned* hist,unsigned* first,int offset,int end){
    int idx=offset+blockIdx.x*blockDim.x+threadIdx.x;
    if(idx>=end)return;
    small next[N],base[N],pos[N],len[N],t[26];
    int id=idx;
    for(int j=0;j<5;j++){
        int b=id%5,a=1+(id/5)%4;id/=20;
        for(int i=0;i<5;i++)next[5*i+j]=5*j+(a*i+b)%5;
    }
    for(int u=0;u<N;u++){base[u]=N;t[u]=u;} t[N]=N;
    int cur=0,cycles=0;
    for(int u=0;u<N;u++)if(base[u]==N){
        int a=u,k=0;
        do{base[a]=cur;pos[a]=k++;a=next[a];}while(a!=u);
        len[cur]=k;cur+=k;cycles++;
    }
    // Cycle and forward displacement. N is the forced value zero.
    for(int u=0;u<N;u++){
        int i=u/5,k=u%5,h=base[u],v=next[u];
        for(int d=1;d<len[h];d++,v=next[v]){
            int a=v/5,b=v%5,rr=5*((2*i+5-a)%5)+b,ss=5*i+(2*b+5-k)%5;
            int r=base[rr],j=N;
            if(r==base[ss])j=r+(pos[ss]+len[r]-pos[rr])%len[r];
            int A=root(t,h+d),B=root(t,j);
            if(A!=B)t[max(A,B)]=min(A,B);
        }
    }
    int dim=0;for(int a=0;a<=N;a++)dim+=t[a]==a;
    int bin=cycles*side+(dim-1);
    atomicAdd(hist+bin,1u);atomicMin(first+bin,unsigned(idx));
}
int main(){
    cudaDeviceProp dev;CHECK(cudaGetDeviceProperties(&dev,0));
    unsigned *D,*M,H[side*side],F[side*side];
    CHECK(cudaMalloc(&D,sizeof H)); CHECK(cudaMalloc(&M,sizeof F));
    CHECK(cudaMemset(D,0,sizeof H));CHECK(cudaMemset(M,255,sizeof F));
    printf("backend=cuda fallback=false device=%s compute=%d.%d runtime=%d threads=128 batch=100000\n",dev.name,dev.major,dev.minor,CUDART_VERSION);
    auto tic=std::chrono::steady_clock::now();
    for(int i=0;i<total_cases;i+=100000){
        scan<<<(100000+127)/128,128>>>(D,M,i,i+100000);
        CHECK(cudaGetLastError());CHECK(cudaDeviceSynchronize());
    }
    double sec=std::chrono::duration<double>(std::chrono::steady_clock::now()-tic).count();
    CHECK(cudaMemcpy(H,D,sizeof H,cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(F,M,sizeof F,cudaMemcpyDeviceToHost));
    int sum=0,bad=0,sixteen=0,hi=0;
    for(int j=0;j<side*side;j++)if(H[j]){
        int c=j/side,d=j%side; sum+=H[j];hi=std::max(hi,d);
        if(d>c)bad+=H[j];if(d>=16)sixteen+=H[j];
        printf("bin %d %d %u %u\n",c,d,H[j],F[j]);
    }
    printf("cases=%d excess=%d at_least_16=%d max_dimension=%d seconds=%.6f\n",sum,bad,sixteen,hi,sec);
    CHECK(cudaFree(D));CHECK(cudaFree(M));return sum==total_cases?0:1;
}
