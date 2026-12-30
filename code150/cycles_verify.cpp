// Independent CPU method: coefficient comparison on each frequency block.
// Equalities and zero constraints have the same rank over F_2 and C.
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <cassert>
using namespace std;
int main(){
  int hist[26][26]={}, first[26][26]={};
  int a[5],b[5],p[25],neg[26]={},label[25][25],basis[25];
  for(int id=0;id<3200000;id++){
    int z=id;
    for(int j=0;j<5;j++){
      a[j]=1+z/5%4;b[j]=z%5;z/=20;
      for(int i=0;i<5;i++)p[5*i+j]=5*j+(a[j]*i+b[j])%5;
    }
    bool used[25]={};int h=0,c=0;
    memset(label,0,sizeof label);
    for(int start=24;start>=0;start--)if(!used[start]){
      int q[25],n=0,t=start;c++;
      do{used[t]=true;q[n++]=t;t=p[t];}while(t!=start);
      for(int d=0;d<n;d++){
        neg[1+h+d]=1+h+(n-d)%n;
        for(int j=0;j<n;j++)label[q[(j+d+1)%n]][q[j]]=h+1+d;
      }h+=n;
    }
    assert(h==25);
    memset(basis,0,sizeof basis);int dim=25;
    for(int i=0;i<5;i++)for(int j=0;j<5;j++){
      int origin=(a[j]*i+b[j])%5;
      // One of the two equations in each conjugate pair, and its conjugate.
      for(int k=0;k<=2;k++)for(int l=k?0:1;l<(k?5:3);l++){
        int A=label[5*j+(origin+l)%5][5*i+(j+k)%5];
        int B=label[5*j+(origin+5-l)%5][5*i+(j+5-k)%5];
        for(int e=0;e<2;e++){
          unsigned row=((1u<<A)^(1u<<neg[B]))>>1;
          while(row){
            int slot=__builtin_ctz(row);
            if(!basis[slot]){basis[slot]=row;dim--;break;}
            row^=basis[slot];
          }
          swap(A,B);
        }
      }
    }
    assert(dim>=c); if(!hist[c][dim]++)first[c][dim]=id;
  }
  for(int c=0;c<26;c++)for(int d=0;d<26;d++)if(hist[c][d])
    printf("bin %d %d %d %d\n",c,d,hist[c][d],first[c][d]);
}
