// Tangent equations in Fourier bases of permutation cycles.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <algorithm>
#define CHECK(cmd) do {cudaError_t e=(cmd);if(e!=cudaSuccess){fprintf(stderr,"%s\n",cudaGetErrorString(e));exit(2);}}while(0)
__constant__ unsigned char nonaff[500];
using small=unsigned char;
__device__ inline int root(small *t,int a){
    while(t[a]!=a){t[a]=t[t[a]];a=t[a];} return a;
}
template<int n> __global__ void scan(unsigned* hist,unsigned* first,int offset,int end){
    int idx=offset+blockIdx.x*blockDim.x+threadIdx.x;
    if(idx>=end)return;
    constexpr int N=n*n,side=N+1; small next[N],base[N],pos[N],len[N],t[N+1],inv[n];
    int id=idx;
    if(n==5){
        for(int i=0;i<5;i++){
            int r=nonaff[5*(id%100)+i];
            next[i*n]=r;inv[r]=i;
        }
        id/=100;
    }
    for(int j=n==5?1:0;j<n;j++){
        int b=id%n,a=n==5?1+(id/5)%4:1+4*((id/6)%2);
        id/=n==5?20:12;
        for(int i=0;i<n;i++)next[n*i+j]=n*j+(a*i+b)%n;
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
        int i=u/n,k=u%n,h=base[u],v=next[u];
        for(int d=1;d<len[h];d++,v=next[v]){
            int a=v/n,b=v%n,ref=(2*i+n-a)%n;
            if(n==5 && b==0)ref=inv[(2*next[i*n]+n-next[a*n])%n];
            int rr=n*ref+b,ss=n*i+(2*b+n-k)%n;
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
template<int n> void run(int total_cases){
    constexpr int side=n*n+1;
    unsigned *D,*M,H[side*side],F[side*side];
    CHECK(cudaMalloc(&D,sizeof H)); CHECK(cudaMalloc(&M,sizeof F));
    CHECK(cudaMemset(D,0,sizeof H));CHECK(cudaMemset(M,255,sizeof F));
    auto tic=std::chrono::steady_clock::now();
    for(int i=0;i<total_cases;i+=100000){
        scan<n><<<(100000+127)/128,128>>>(D,M,i,std::min(i+100000,total_cases));
        CHECK(cudaGetLastError());CHECK(cudaDeviceSynchronize());
    }
    double sec=std::chrono::duration<double>(std::chrono::steady_clock::now()-tic).count();
    CHECK(cudaMemcpy(H,D,sizeof H,cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(F,M,sizeof F,cudaMemcpyDeviceToHost));
    int sum=0,bad=0,above=0,hi=0;
    for(int j=0;j<side*side;j++)if(H[j]){
        int c=j/side,d=j%side; sum+=H[j];hi=std::max(hi,d);
        if(d>c)bad+=H[j];if(d>n*(n+1)/2)above+=H[j];
        printf("bin %d %d %d %u %u\n",n,c,d,H[j],F[j]);
    }
    printf("n=%d cases=%d excess=%d above_square=%d max_dimension=%d seconds=%.6f\n",n,sum,bad,above,hi,sec);
    CHECK(cudaFree(D));CHECK(cudaFree(M));if(sum!=total_cases)exit(1);
}
int main(){
    cudaDeviceProp dev;CHECK(cudaGetDeviceProperties(&dev,0));
    printf("backend=cuda fallback=false device=%s compute=%d.%d runtime=%d threads=128 batch=100000\n",dev.name,dev.major,dev.minor,CUDART_VERSION);
    small list[500],p[5]={0,1,2,3,4};
    int n=0;
    do{
        bool linear=true;
        for(int i=2;i<5;i++)if((p[0]+i*(5+p[1]-p[0]))%5!=p[i])linear=false;
        if(!linear)for(int i=0;i<5;i++)list[n++]=p[i];
    }while(std::next_permutation(p,p+5));
    if(n!=500)return 2;
    CHECK(cudaMemcpyToSymbol(nonaff,list,sizeof list));
    run<5>(16000000);run<6>(2985984);
}
