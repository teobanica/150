// Independent second-order check in physical coordinates. No displacement graph.
// Compile with g++ -std=c++17 -O3 and run beside blocks_cpu.txt.
#include <algorithm>
#include <array>
#include <cassert>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
#ifdef NDEBUG
#error keep assertions enabled
#endif
using namespace std;
constexpr int n=6,N=n*n,M=N*N,p=601;
int mod(long long a){int b=a%p;return b<0?b+p:b;}
int pw(int x,int a){int t=1;for(;a;a/=2,x=x*x%p)if(a&1)t=t*x%p;return t;}
int root(int a){return pw(154,(a%60+60)%60);}
int inv(int a){assert(mod(a));return pw(a,p-2);}
using R=array<int,N>;
R A[M], B[M], J[M];
int rank_square(R Q[],int d){
    int h=0;
    for(int j=0;j<d;j++){
        int r=h;
        while(r<d&&!Q[r][j])++r;
        if(r==d)continue;
        swap(Q[r],Q[h]);
        int s=inv(Q[h][j]);
        for(int i=h+1;i<d;i++)if(Q[i][j]){
            int u=s*Q[i][j]%p;
            for(int k=j;k<d;k++)Q[i][k]=mod(Q[i][k]-u*Q[h][k]);
        }
        h++;
    }
    return h;
}
void check(int id,int c,int d){
    int perm[N],z=id;
    for(int j=0;j<n;j++){
        int b=z%n,a=z%12>=n?-1:1;
        z/=12;
        for(int i=0;i<n;i++)perm[n*i+j]=n*j+(a*i+b+n)%n;
    }
    int V[N][N]={},Vc[N][N]={},lambda[N],len[N];
    bool seen[N]={};int h=0,cycles=0;
    for(int l=0;l<N;l++)if(!seen[l]){
        vector<int> C;
        for(int i=l;!seen[i];i=perm[i]){C.push_back(i);seen[i]=true;}
        ++cycles;
        int m=C.size();assert(60%m==0);
        for(int j=0;j<m;j++,h++){
            lambda[h]=root(-j*60/m);len[h]=m;
            for(int k=0;k<m;k++)for(int t=0;t<n;t++){
                int u=C[k],r=n*(u/n)+t,e=j*k*60/m+10*(u%n)*t;
                V[r][h]=mod(V[r][h]+root(e));
                Vc[r][h]=mod(Vc[r][h]+root(-e));
            }
        }
    }
    assert(cycles==c&&h==N);
    for(int i=0;i<N;i++)for(int j=0;j<N;j++){
        int u=N*i+j,sum=0,total=0;
        for(int a=0;a<N;a++){
            int x=mod(inv(n*len[a])*V[i][a]*Vc[j][a]);
            int y=mod(inv(n*len[a])*V[j][a]*Vc[i][a]);
            A[u][a]=x*lambda[a]%p;B[u][a]=y*inv(lambda[a])%p;
            sum+=A[u][a];total+=B[u][a];
        }
        sum=mod(sum);total=mod(total);
        assert(mod(sum*total*N)==1);
        int x=inv(sum),y=inv(total);
        for(int a=0;a<N;a++){
            A[u][a]=mod(A[u][a]*x);B[u][a]=mod(B[u][a]*y);
            J[u][a]=mod(A[u][a]-B[u][a]);
        }
    }
    // Build reduced rows for the physical Jacobian while keeping provenance.
    int where[N];fill(where,where+N,-1);
    R rows[N]={},provenance[N]={};int keep[N];
    h=0;
    for(int r=0;r<M;r++){
        R v=J[r],coeff{};
        for(int a=0;a<N;a++)if(where[a]>=0&&v[a]){
            int i=where[a],f=v[a];
            for(int j=0;j<N;j++){
                v[j]=mod(v[j]-f*rows[i][j]);coeff[j]=mod(coeff[j]-f*provenance[i][j]);
            }
        }
        int a=0;while(a<N&&!v[a])a++;
        if(a==N)continue;
        assert(h<N);
        int x=inv(v[a]);keep[h]=r;coeff[h]=1;
        for(int j=0;j<N;j++){
            rows[h][j]=mod(v[j]*x);provenance[h][j]=mod(coeff[j]*x);
        }
        for(int i=0;i<h;i++){
            int f=rows[i][a];
            for(int j=0;j<N;j++){
                rows[i][j]=mod(rows[i][j]-f*rows[h][j]);
                provenance[i][j]=mod(provenance[i][j]-f*provenance[h][j]);
            }
        }
        where[a]=h++;
    }
    assert(h==N-d);
    R basis[N]={};int rank=0;
    for(int a=0;a<N;a++)if(where[a]<0){
        for(int j=0;j<N;j++)basis[rank][j]=where[j]>=0?mod(-rows[where[j]][a]):(j==a);
        rank++;
    }
    assert(rank==d);
    int bound=d,seedused=0,rr=0;
    for(int seed:{7,13,19,31,71}){
        int y[M];R v{};
        for(int j=0;j<M;j++){
            y[j]=pw(seed,j);
            for(int a=0;a<N;a++)v[a]=mod(v[a]+y[j]*J[j][a]);
        }
        for(int a=0;a<N;a++)if(where[a]>=0){
            for(int k=0;k<h;k++)y[keep[k]]=mod(y[keep[k]]-v[a]*provenance[where[a]][k]);
        }
        long long sum[N][N]={};
        for(int i=0;i<M;i++){
            for(int j=0;j<N;j++){
                sum[j][j]+=y[i]*(A[i][j]+B[i][j]);
                for(int k=0;k<N;k++)sum[j][k]-=y[i]*(A[i][j]*B[i][k]+B[i][j]*A[i][k]);
            }
        }
        for(int a=0;a<N;a++){
            int x=0;
            for(int j=0;j<M;j++)x=mod(x+y[j]*J[j][a]);
            assert(!x);
        }
        R Q[N]={};
        for(int i=0;i<d;i++)for(int j=0;j<d;j++){
            long long x=0;
            for(int k=0;k<N;k++)if(basis[i][k])for(int l=0;l<N;l++)
                x+=basis[i][k]*mod(sum[k][l])*basis[j][l];
            Q[i][j]=mod(x);
        }
        int r=rank_square(Q,d);
        if(d-(r+1)/2<bound){rr=r;bound=d-(r+1)/2;seedused=seed;}
        if(bound<=21)break;
    }
    cout<<id<<" "<<c<<" "<<d<<" "<<rr<<" "<<bound<<" "<<seedused<<endl;
    assert(c<=bound&&bound<=21);
}
int main(){
    for(int i=2;i*i<=p;i++)assert(p%i);
    assert(root(30)!=1&&root(20)!=1&&root(12)!=1&&pw(154,60)==1);
    ifstream in("blocks_cpu.txt");assert(in.good());
    string line,tag;
    int m,id,c,d,count=0;
    while(getline(in,line)){
        istringstream row(line);
        if(!(row>>tag>>m>>id>>c>>d)||tag!="case")continue;
        assert(m==6);
        check(id,c,d);count++;
    }
    assert(count==68);
}
