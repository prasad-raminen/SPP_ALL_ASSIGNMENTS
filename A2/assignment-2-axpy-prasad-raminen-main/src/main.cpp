
#include <vector>
#include <fstream>
#include <string>
#include <filesystem>
#include <studentlib.h>
#include <cstdlib>
#include <cstring>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

namespace solution {

std::string compute(const std::string &x_path, const std::string &y_path, float alpha, int n) {
    const size_t size = n * sizeof(double);
    const double alpha_d = static_cast<double>(alpha);
    
    // Memory-map input files
    int fd_x = open(x_path.c_str(), O_RDONLY);
    int fd_y = open(y_path.c_str(), O_RDONLY);
    
    const double* __restrict__ x = static_cast<const double*>(mmap(nullptr, size, PROT_READ, MAP_PRIVATE | MAP_POPULATE, fd_x, 0));
    const double* __restrict__ y_in = static_cast<const double*>(mmap(nullptr, size, PROT_READ, MAP_PRIVATE | MAP_POPULATE, fd_y, 0));
    
    // Allocate aligned output buffer
    double* __restrict__ y = static_cast<double*>(aligned_alloc(64, size));
    
    // Fused AXPY 
    #pragma omp parallel for simd aligned(y:64) schedule(static)
    for (int i = 0; i < n; ++i) {
        y[i] = y_in[i] + alpha_d * x[i];
    }
    
    // Cleanup input mappings
    munmap(const_cast<double*>(x), size);
    munmap(const_cast<double*>(y_in), size);
    close(fd_x);
    close(fd_y);

    // Write output - fast POSIX write
    const std::string out_path = (std::filesystem::temp_directory_path() / "axpy_out.dat").string();
    int fd_out = open(out_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    ssize_t written __attribute__((unused)) = write(fd_out, y, size);
    close(fd_out);
    
    free(y);
    
    return out_path;
}
} // namespace solution

