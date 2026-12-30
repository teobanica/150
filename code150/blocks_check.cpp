// Independent CPU method: coefficient comparison on each frequency block.
// Equalities and zero constraints have the same rank over F_2 and C.
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <cassert>
using namespace std;
#include <array>
#include <vector>
using perm=array<int,5>;
vector<perm> others;
template<int m> void verify(int limit){
 constexpr int N=m*m;
 vector<int> result(limit);
 #pragma omp parallel for schedule(static)
 for(int id=0;id<limit;id++){
    int p[N],z=id,neg[N+1]={},label[N][N]={};
    if(m==5){
      for(int i=0;i<5;i++)p[m*i]=others[z%100][i];
      z/=100;
    }
    for(int j=(m==5);j<m;j++){
       int r=z%(m==5?20:12);z/=m==5?20:12;
       int slope=(m==5?1+(r/m):(r/m==0?1:-1));
       for(int i=0;i<m;i++)p[m*i+j]=m*j+(m+slope*i+r%m)%m;
    }
    unsigned long long basis[N];
    bool used[N]={};int h=0,c=0;
    memset(label,0,sizeof label);
    for(int start=N-1;start>=0;start--)if(!used[start]){
      int q[N],n=0,t=start;c++;
      do{used[t]=true;q[n++]=t;t=p[t];}while(t!=start);
      for(int d=0;d<n;d++){
        neg[1+h+d]=1+h+(n-d)%n;
        for(int j=0;j<n;j++)label[q[(j+d+1)%n]][q[j]]=h+1+d;
      }h+=n;
    }
    assert(h==N);
    memset(basis,0,sizeof basis);int dim=N;
    for(int i=0;i<m&&dim>c;i++)for(int j=0;j<m;j++){
      int origin=p[m*i+j]%m;
      // One of the two equations in each conjugate pair, and its conjugate.
      for(int k=0;k<=m/2;k++)for(int l=0;l<m;l++){ if((k==0||2*k==m)&&l>m/2)continue;
        int A=label[m*j+(origin+l)%m][m*i+(j+k)%m];
        int B=label[m*j+(origin+m-l)%m][m*i+(j+m-k)%m];
        for(int e=0;e<2;e++){
          unsigned long long row=((1ULL<<A)^(1ULL<<neg[B]))>>1;
          while(row){
            int slot=__builtin_ctzll(row);
            if(!basis[slot]){basis[slot]=row;dim--;break;}
            row^=basis[slot];
          }
          swap(A,B);
        }
      }
    }
    assert(c<=dim);result[id]=c*(N+1)+dim;
 }
 int hist[N+1][N+1]={},first[N+1][N+1]={};
 for(int i=0;i<limit;i++){
   int c=result[i]/(N+1),d=result[i]%(N+1);
   if(!hist[c][d]++)first[c][d]=i;
   if(d>m*(m+1)/2)printf("case %d %d %d %d\n",m,i,c,d);
 }
 for(int c=0;c<=N;c++)for(int d=0;d<=N;d++)if(hist[c][d])
  printf("bin %d %d %d %d %d\n",m,c,d,hist[c][d],first[c][d]);
 fflush(stdout);
}
int main(){
  perm p={0,1,2,3,4};
  do{
    bool affine=true;
    for(int i=0;i<5;i++)if((5+p[(i+1)%5]-p[i])%5!=(5+p[1]-p[0])%5)affine=false;
    if(!affine)others.push_back(p);
  }while(next_permutation(p.begin(),p.end()));
  assert(others.size()==100);
  verify<6>(2985984);verify<5>(16000000);
}
