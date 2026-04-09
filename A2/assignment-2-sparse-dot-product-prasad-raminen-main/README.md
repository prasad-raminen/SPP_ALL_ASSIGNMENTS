[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.github.com/a/oLIwN0ji)
# Sparse Dot Product Template

Mirrors `gemm_template` but targets the dot product of two sparse vectors in coordinate (COO) form.

## Data layout
- Input files: binary, first `int32_t nnz`, followed by `nnz` pairs `(int32_t index, float value)`.
- Indices are unique and in ascending order.
- Vector length `n` is passed separately via CLI.
- Output: file containing one `float` with the dot product.

## Build & run
```bash
./runner_script.sh
# manual
mkdir -p build && cd build
cmake .. && make -j
./bin/tester 1048576 0.01 42
```

Starter implementation is a correct baseline; replace `src/main.cpp` with your optimized version.
