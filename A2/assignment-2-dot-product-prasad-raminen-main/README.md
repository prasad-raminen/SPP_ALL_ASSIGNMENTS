[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.github.com/a/q3we1Qu-)
# Dot Product Template

Skeleton matching `gemm_template` but for computing a single dot product. Starter code is correct but naive.

## Build & run
```bash
./runner_script.sh
# manual
mkdir -p build && cd build
cmake .. && make -j
./bin/tester 1048576 42
```

Inputs are two vectors of length `n` stored as binary floats. Your `solution::compute` must return the path to a file containing one `float` with the dot product.
