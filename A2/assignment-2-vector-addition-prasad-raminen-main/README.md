[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.github.com/a/WG33vojr)
# Vector Addition Template

This repository mirrors the `gemm_template` structure but targets vector addition. Fill in `src/main.cpp` with your optimized kernel; the provided code is a correct baseline.

## Build & run

```bash
./runner_script.sh
# or manually
mkdir -p build && cd build
cmake .. && make -j
./bin/tester 1048576 42
```

## File layout
- CMakeLists.txt: root build config
- include/studentlib.h: declares `solution::compute`
- src/: your implementation compiled into `studentlib`
- tester/: harness that generates inputs, calls your code, and verifies output
- runner_script.sh: convenience build + run with sample size
