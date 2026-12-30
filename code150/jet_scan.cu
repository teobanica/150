// Exact rank obstruction for tangent 11-planes at a real Walsh point.
// Build: nvcc -O3 -arch=sm_86 jet_scan.cu -o jet_scan
#include <cuda_runtime.h>
#include <array>
#include <vector>
#include <cstdio>
#include <cassert>
#include <numeric>
#include <chrono>
#include <cstdlib>
using namespace std;
constexpr int P=1009;
#define CHECK(z) do {auto err=(z); if(err!=cudaSuccess){fprintf(stderr,"%s\n",cudaGetErrorString(err));exit(2);}}while(0)
using Vec=array<int,16>;
struct Choice { unsigned char id[6]; };
vector<Vec> pool;
vector<int> signum;
int pairIDs[16][16][2][2];
int add(Vec a,int s) {pool.push_back(a);signum.push_back(s);return int(pool.size()-1);}
vector<Choice> matchings(int start,int count) {
    for(int i=0;i<count;i++)for(int j=i+1;j<count;j++)
     for(int t=0;t<2;t++)for(int side=0;side<2;side++){
        int a=t?3:1,b=t?4:1; Vec v;
        for(int q=0;q<16;q++)
          v[q]=(side?-b:a)*pool[start+i][q]+(side?a:b)*pool[start+j][q];
        pairIDs[i][j][t][side]=add(v,signum[start+i]);
     }
    vector<Choice> all;
    auto gen=[&](auto &&self,int mask,Choice c)->void{
        if(!mask){all.push_back(c);return;}
        int i=0;while(!(mask>>i&1))i++;
        mask^=1<<i;
        c.id[i]=start+i;self(self,mask,c);
        for(int j=i+1;j<count;j++)if(mask>>j&1)for(int t=0;t<2;t++){
            c.id[i]=pairIDs[i][j][t][0];c.id[j]=pairIDs[i][j][t][1];
            self(self,mask^(1<<j),c);
        }
    };gen(gen,(1<<count)-1,Choice{});return all;
}
__constant__ Choice D[25], A[331], B[331];
__constant__ int inv[P];
__global__ void scan(const int *weights,unsigned *hist,int size,int total){
    int z=blockIdx.x*blockDim.x+threadIdx.x;if(z>=total)return;
    Choice d=D[z%25],a=A[(z/25)%331],b=B[z/8275];
    int id[16];for(int i=0;i<16;i++)id[i]=i<4?d.id[i]:(i<10?a.id[i-4]:b.id[i-10]);
    int M[15][15];
    // Delete the last row and column of a matrix with zero row/column sums.
    for(int i=0;i<15;i++){
        int sum=0;
        for(int j=0;j<16;j++){
           int v=weights[id[i]*size+id[j]];
           if(i!=j)sum+=v;
           if(j<15)M[i][j]=v;
        }
        M[i][i]=(P-sum%P)%P;
    }
    int r=0;
    for(int j=0;j<15;j++){
       int u=r;while(u<15 && M[u][j]==0)u++;
       if(u==15)continue;
       int v=inv[M[u][j]];
       for(int l=j;l<15;l++){int t=M[u][l];M[u][l]=M[r][l];M[r][l]=t*v%P;}
       for(int i=r+1;i<15;i++){
           int f=M[i][j];if(!f)continue;
           for(int l=j+1;l<15;l++)M[i][l]=(M[i][l]+f*(P-M[r][l]))%P;
       }
       r++;
    }
    atomicAdd(hist+r,1u);
}
int main(){
    int H[16]={7,89,34,2,131,61,47,3,19,233,17,73,37,5,29,157};
    auto w=[](int i,int j){int x=i&j;return x==1||x==2?-1:1;};
    for(int i=0;i<4;i++){Vec v{}; for(int a=0;a<4;a++)v[4*i+a]=w(a,i);add(v,1);}
    for(int s:{1,-1})for(int i=0;i<4;i++)for(int j=i+1;j<4;j++){
        Vec v{};for(int a=0;a<4;a++){v[4*i+a]=w(a,j);v[4*j+a]=s*w(a,i);}add(v,s);
    }
    auto d=matchings(0,4),a=matchings(4,6),b=matchings(10,6);
    assert(d.size()==25 && a.size()==331 && b.size()==331);
    int size=int(pool.size()),total=25*331*331;
    vector<int> wt(size*size),norm(size);int inverse[P]={0,1};
    for(int i=2;i<P;i++)inverse[i]=P-(P/i)*inverse[P%i]%P;
    for(int i=0;i<size;i++)for(int x:pool[i])norm[i]+=x*x;
    for(int i=0;i<size;i++)for(int j=0;j<size;j++){
       int v=0; for(int k=0;k<16;k++)v+=H[k]*pool[i][k]*pool[j][k];
       int r=v%P;r=r*r%P*inverse[norm[i]]%P*inverse[norm[j]]%P;
       wt[i*size+j]=(P+r*signum[i]*signum[j])%P;
    }
    cudaDeviceProp prop; CHECK(cudaGetDeviceProperties(&prop,0));
    CHECK(cudaMemcpyToSymbol(D,d.data(),sizeof(D)));CHECK(cudaMemcpyToSymbol(A,a.data(),sizeof(A)));
    CHECK(cudaMemcpyToSymbol(B,b.data(),sizeof(B)));CHECK(cudaMemcpyToSymbol(inv,inverse,sizeof(inverse)));
    int *g;unsigned *out,hist[16]={};CHECK(cudaMalloc(&g,wt.size()*4));CHECK(cudaMalloc(&out,sizeof(hist)));
    CHECK(cudaMemcpy(g,wt.data(),wt.size()*4,cudaMemcpyHostToDevice));CHECK(cudaMemset(out,0,sizeof(hist)));
    auto t=chrono::steady_clock::now();
    for(int l=0;l<1;l++){scan<<<(total+127)/128,128>>>(g,out,size,total);CHECK(cudaGetLastError());CHECK(cudaDeviceSynchronize());}
    double sec=chrono::duration<double>(chrono::steady_clock::now()-t).count();
    CHECK(cudaMemcpy(hist,out,sizeof(hist),cudaMemcpyDeviceToHost));CHECK(cudaFree(out));CHECK(cudaFree(g));
    printf("backend=cuda fallback=false device=%s compute=%d.%d runtime=%d threads=128 blocks=%d seconds=%.6f\n",prop.name,prop.major,prop.minor,CUDART_VERSION,(total+127)/128,sec);
    printf("modulus=%d cases=%d\n",P,total);
    for(int i=0;i<16;i++)if(hist[i])printf("rank=%d count=%u\n",i,hist[i]);
    printf("survivors=%u\n",accumulate(hist,hist+11,0u));
    return accumulate(hist,hist+16,0u)!=total;
}
