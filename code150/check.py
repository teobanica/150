"""Full CPU reproduction. Optional parallel execution for the largest additional sweep."""
from pathlib import Path
import os,sys,subprocess,tempfile
from collections import Counter
if not __debug__:raise SystemExit("Enable Python assertions")
root=Path(__file__).resolve().parent
def run(*args):
    return subprocess.check_output(list(args),cwd=root,text=True).splitlines()
def expected(name):return (root/(name+'.txt')).read_text().splitlines()
def script(name):
    lines=run(sys.executable,name+'.py')
    assert expected(name)==lines
    return lines
from tempfile import TemporaryDirectory
from math import isqrt
import shutil
here=root
compiler=os.environ.get('CXX') or shutil.which('g++') or shutil.which('clang++')
if not compiler:
    raise SystemExit("Set CXX to a C++17 compiler")
if len(sys.argv)>2 or (len(sys.argv)==2 and sys.argv[1]!='--parallel'):
    raise SystemExit("Usage: python3 check.py [--parallel]")
for name in ('smooth','lift','prefix_bound','leverage','price','weighted'):
    print(*script(name),sep='\n')
with TemporaryDirectory() as d:
    exe = Path(d)/('verify.exe' if os.name=='nt' else 'verify')
    subprocess.run([compiler, '-std=c++17', '-O3', str(here/'jet_verify.cpp'), '-o', str(exe)], check=True)
    log = subprocess.check_output([str(exe)], text=True).splitlines()
assert log == (here/'jet_cpu.txt').read_text().splitlines()
assert log == (here/'jet_cuda.txt').read_text().splitlines()[1:]
prime = 1009
assert all(prime%p for p in range(2,isqrt(prime)+1))
m = [1,1]
for n in range(2,7):
    m.append(m[-1]+2*(n-1)*m[-2])
assert m[4]*m[6]**2 == 2739025
hist = {int(line.split()[0].split('=')[1]):int(line.split()[1].split('=')[1])
        for line in log if line.startswith('rank=')}
assert sum(hist.values()) == m[4]*m[6]**2 and min(hist)>10 and max(hist)<=15
print(*log,sep='\n')
print('PASS jet_verify.cpp, full modular ranks agree with jet_cuda.txt')
with tempfile.TemporaryDirectory() as tmp:
    exe=Path(tmp)/('cycles.exe' if os.name=='nt' else 'cycles')
    subprocess.run([compiler,'-O3','-std=c++17','cycles_verify.cpp','-o',str(exe)],cwd=here,check=True)
    lines=subprocess.check_output([str(exe)],text=True)
    for source in ('cycles_cpu.txt','cycles_cuda.txt'):
        assert lines.splitlines()==[x for x in (here/source).read_text().splitlines() if x.startswith('bin ')]
    counts=[list(map(int,row.split()[1:])) for row in lines.splitlines()]
    assert sum(n for c,d,n,i in counts)==20**5
    assert sum(n for c,d,n,i in counts if c<d)==128013
    assert [row for row in counts if row[1]>=16]==[[15,17,1,0]]
    print(lines,end='')
print('PASS. All 3,200,000 cases accounted for. CPU and archived CUDA bins agree.')
with tempfile.TemporaryDirectory() as tmp:
    def build(name,flags):
        exe=str(Path(tmp)/(name+('.exe' if os.name=='nt' else '')))
        run(compiler,'-O3','-std=c++17',*flags,name+'.cpp','-o',exe)
        return run(exe)
    blocks=build('blocks_check',['-fopenmp'] if '--parallel' in sys.argv else [])
    assert blocks==expected('blocks_cpu')
    def bins(lines):return sorted(s for s in lines if s.startswith('bin '))
    assert bins(blocks)==bins(expected('blocks_cuda'))
    for m,count,large,maxD in [(5,16000000,0,15),(6,2985984,68,27)]:
        items=[tuple(map(int,x.split()[2:])) for x in bins(blocks) if x.startswith('bin '+str(m)+' ')]
        assert sum(h for c,d,h,i in items)==count and max(d for c,d,h,i in items)==maxD
        assert sum(h for c,d,h,i in items if 2*d>m*(m+1))==large
        print('PASS',m,'cases',count,'above square bound',large,'largest nullity',maxD)
    rows=script('blocks_quadratic')
    phys=build('physical_check',[])
    assert phys==expected('physical')
    assert len(phys)==len(rows)==68
    assert all(r.split()[:5]==p.split()[:5] for r,p in zip(rows,phys))
    assert all(int(x.split()[4])<=21 for x in rows)
    assert all(int(x.split()[5])==2 for x in rows)
    for v,k in sorted(Counter(tuple(map(int,x.split()[1:5])) for x in rows).items()):
        print('cycles dimension rank bound multiplicity',*v,k)
print('PASS. Exact quadratic obstructions agree in the displacement and physical calculations.')
