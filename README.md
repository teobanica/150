# Commuting families of Hadamard matrices 2: dimension bounds

**T. Banica and S. Pineda Montoya** (2026)

[Paper (PDF, 66 pages)](150.pdf) · [LaTeX source](150.tex) · [Code and reference files](code150/)

[Hexagon 2612.11659](https://hexagonmath.org/2612.11659v1) · [Zenodo 10.5281/zenodo.25772794](https://doi.org/10.5281/zenodo.25772794)

## Can a smooth family have more parameters than an affine one?

A symmetric $4\times4$ table has four diagonal entries and six independent off-diagonal entries. Using phases in those ten positions gives a commuting family in order 16. Could a smooth, nonaffine family have an eleventh parameter?

[Theorem A](150.pdf#page=2) gives the exact maximum of 10, counting the scalar phase. The [order 16 argument](150.pdf#page=18) studies how the supports of common eigenvectors restrict the motion of the eigenvalues. The affine upper bound also holds for smooth families in all orders through 14. Order 15 remains open, with an upper bound of 8 against the affine bound of 7.

## Reproducing the calculations

Use Python 3.10 or later and a C++17 compiler. Keep Python assertions enabled. The directory called `code2-5-6` in the paper is [code150/](code150/) here.

Start in the repository root.

```sh
cd code150
python3 -B check.py
```

[check.py](code150/check.py) locates `g++` or `clang++`, or uses the compiler named by `CXX`. It compiles four C++ programs in temporary directories. The checks include 2,739,025 modular rank tests, the cycle counts and the independent quadratic tests on the 68 cases that survive the dimension cut.

The largest block enumeration takes the most time. With an OpenMP compiler, use `python3 -B check.py --parallel` in place of the serial command. The archived [serial transcript](code150/checks.txt) ends with agreement between the displacement and physical calculations.

### Optional CUDA runs

The CPU checks above work without a GPU. To repeat the GPU calculations, run the following in `code150/` with the NVIDIA CUDA toolkit. The reference device used `sm_86`. Adjust the architecture flag for your GPU.

```sh
nvcc -O3 -std=c++17 -arch=sm_86 jet_scan.cu -o jet_scan
./jet_scan > jet_scan.cuda.out
nvcc -O3 -std=c++17 -arch=sm_86 cycles25.cu -o cycles25
./cycles25 > cycles25.cuda.out
nvcc -O3 -std=c++17 -arch=sm_86 cycle_blocks.cu -o cycle_blocks
./cycle_blocks > cycle_blocks.cuda.out
```

Compare the numerical results with the archived runs. Device names, timings and build notes may differ.

| CUDA program | Reference output |
| --- | --- |
| [jet_scan.cu](code150/jet_scan.cu) | [jet_cuda.txt](code150/jet_cuda.txt) |
| [cycles25.cu](code150/cycles25.cu) | [cycles_cuda.txt](code150/cycles_cuda.txt) |
| [cycle_blocks.cu](code150/cycle_blocks.cu) | [blocks_cuda.txt](code150/blocks_cuda.txt) |

## Building the paper

Run `pdflatex 150.tex` three times from the repository root to resolve the contents and cross-references. The [computational section](150.pdf#page=65) describes how the programs relate to the proofs.
