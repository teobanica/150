// Standalone CPU audit of the Walsh jet test. Build with
// g++ -O3 -std=c++17 jet_verify.cpp -o jet_verify
// No CUDA headers, precomputed histograms or input files are used.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <set>
#include <vector>

namespace {
constexpr int n=16, p=1009;
using Column=std::array<int,n>;
using Matrix=std::array<Column,n>;
using Projector=std::array<std::array<int,n>,n>;
constexpr Column H={7,89,34,2,131,61,47,3,19,233,17,73,37,5,29,157};
constexpr int Walsh[4][4]={{1,1,1,1},{1,-1,1,-1},{1,1,-1,-1},{1,-1,-1,1}};
std::vector<Projector> projectors;

int residue(std::int64_t x) {
    int t=int(x%p);
    return t<0 ? t+p : t;
}
int inverse(int x) {
    int y=1;
    for(int e=p-2; e; e>>=1,x=x*x%p) if(e&1) y=y*x%p;
    assert(x!=0);
    return y;
}
int register_column(const Column &c,int sign) {
    const int norm=std::inner_product(c.begin(),c.end(),c.begin(),0);
    int factor=sign*inverse(norm%p);
    assert(residue(factor*norm)==residue(sign));
    Projector mat{};
    for(int i=0;i<n;++i) for(int j=0;j<n;++j)
        mat[i][j]=residue(factor*c[i]*c[j]);
    projectors.push_back(mat);
    return int(projectors.size())-1;
}

using Selection=std::vector<int>;
std::vector<Selection> basis_options(int kind) {
    // kind 0: diagonal Walsh lines. The other two kinds are the + and -
    // combinations of distinct ordered Walsh labels.
    const int sign=kind<0 ? -1 : 1;
    std::vector<Column> basis;
    for(int i=0;i<4;++i) for(int j=i;j<4;++j) {
        if((i==j)!=(kind==0)) continue;
        Column v{};
        for(int a=0;a<4;++a) {
            v[4*i+a]=Walsh[j][a];
            if(i!=j) v[4*j+a]=sign*Walsh[i][a];
        }
        basis.push_back(v);
    }
    const int m=int(basis.size());
    Selection single(m);
    int pairs[6][6][2][2]={};
    for(int j=0;j<m;++j) {
        single[j]=register_column(basis[j],sign);
        for(int i=0;i<j;++i) for(int choice=0;choice<2;++choice) {
            const int left=choice?3:1, right=choice?4:1;
            Column u{},v{};
            for(int k=0;k<n;++k) {
                u[k]=left*basis[i][k]+right*basis[j][k];
                v[k]=left*basis[j][k]-right*basis[i][k];
            }
            assert(std::inner_product(u.begin(),u.end(),v.begin(),0)==0);
            pairs[i][j][choice][0]=register_column(u,sign);
            pairs[i][j][choice][1]=register_column(v,sign);
        }
    }
    std::vector<Selection> families;
    Selection positions(m);
    std::iota(positions.begin(),positions.end(),0);
    auto visit=[&](auto &self,Selection left,Selection result)->void{
        if(left.empty()) {
            std::sort(result.begin(),result.end());
            families.push_back(result);
            return;
        }
        const int j=left.back();
        left.pop_back();
        result.push_back(single[j]);
        self(self,left,result);
        result.pop_back();
        for(int k=0;k<int(left.size());++k) {
            int i=left[k];
            Selection rest=left;
            rest.erase(rest.begin()+k);
            for(int ch=0;ch<2;++ch) {
                auto next=result;
                next.push_back(pairs[i][j][ch][0]);
                next.push_back(pairs[i][j][ch][1]);
                self(self,rest,next);
            }
        }
    };
    visit(visit,positions,{});
    assert(std::set<Selection>(families.begin(),families.end()).size()==families.size());
    return families;
}

// Full 16 by 16 row elimination. Each update is multiplied by a nonzero
// pivot, so no modular division or precomputed inverse table is needed.
int rank_mod(Matrix &m) {
    int row=0;
    for(int col=n-1;col>=0;--col) {
        int s=row;
        while(s<n && m[s][col]==0) ++s;
        if(s==n) continue;
        if(row!=s) std::swap(m[row],m[s]);
        const int pivot=m[row][col];
        for(int i=row+1;i<n;++i) {
            const int f=m[i][col];
            if(f==0) continue;
            for(int j=0;j<col;++j)
                m[i][j]=(pivot*m[i][j]-f*m[row][j])%p;
            m[i][col]=0;
        }
        ++row;
    }
    return row;
}
}
int main() {
    auto diagonal=basis_options(0);
    auto positive=basis_options(1);
    auto negative=basis_options(-1);
    assert(diagonal.size()==25 && positive.size()==331 && negative.size()==331);
    const int size=int(projectors.size());
    std::vector<int> lookup(size*size);
    // Signed rank-one projectors P_i, diagonal H. Each off-diagonal
    // coefficient is tr(P_i H P_j H), calculated as a direct double sum.
    for(int i=0;i<size;++i) for(int j=0;j<i;++j) {
        std::int64_t t=0;
        for(int a=0;a<n;++a) for(int b=0;b<n;++b)
            t+=std::int64_t(projectors[i][a][b])*H[b]*projectors[j][b][a]*H[a];
        lookup[i*size+j]=lookup[j*size+i]=residue(t);
    }
    std::array<long long,n+1> hist{};
    for(const auto &d:diagonal) for(const auto &pos:positive) for(const auto &neg:negative) {
        Column id;
        std::copy(d.begin(),d.end(),id.begin());
        std::copy(pos.begin(),pos.end(),id.begin()+4);
        std::copy(neg.begin(),neg.end(),id.begin()+10);
        Matrix m{};
        for(int i=1;i<n;++i) for(int j=0;j<i;++j) {
            int w=lookup[id[i]*size+id[j]];
            m[i][j]=m[j][i]=w;
            m[i][i]-=w;
            m[j][j]-=w;
        }
        for(int i=0;i<n;++i) m[i][i]%=p;
        ++hist[rank_mod(m)];
    }
    const long long cases=std::accumulate(hist.begin(),hist.end(),0LL);
    assert(cases==25LL*331*331 && hist[n]==0);
    std::cout<<"modulus="<<p<<" cases="<<cases<<'\n';
    for(int r=0;r<=n;++r) if(hist[r]) std::cout<<"rank="<<r<<" count="<<hist[r]<<'\n';
    std::cout<<"survivors="<<std::accumulate(hist.begin(),hist.begin()+11,0LL)<<'\n';
}
