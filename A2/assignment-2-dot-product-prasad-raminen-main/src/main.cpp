#include <vector>
#include <fstream>
#include <string>
#include <filesystem>
#include <studentlib.h>
#include <immintrin.h>
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <omp.h>

namespace solution {
namespace {
// Memory-mapped file reader for zero-copy access
struct MappedFile {
    const double* data;
    size_t size;
    void* mapped_addr;
    int fd;
    
    MappedFile(const std::string& path, int n) {
        fd = open(path.c_str(), O_RDONLY);
        size = n * sizeof(double);
        mapped_addr = mmap(nullptr, size, PROT_READ, MAP_PRIVATE | MAP_POPULATE, fd, 0);
        data = static_cast<const double*>(mapped_addr);
        // Prefetch the data for better cache performance
        madvise(mapped_addr, size, MADV_SEQUENTIAL | MADV_WILLNEED);
    }
    
    ~MappedFile() {
        if (mapped_addr != MAP_FAILED) {
            munmap(mapped_addr, size);
        }
        if (fd >= 0) {
            close(fd);
        }
    }
};

std::string write_scalar(double value) {
    const std::string out_path = (std::filesystem::temp_directory_path() / "dot_out.dat").string();
    // Direct write without buffering
    int fd = open(out_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    write(fd, &value, sizeof(double));
    close(fd);
    return out_path;
}
} // namespace

std::string compute(const std::string &a_path, const std::string &b_path, int n) {
    // Memory-mapped files for zero-copy access
    MappedFile a_file(a_path, n);
    MappedFile b_file(b_path, n);
    
    const double* __restrict__ a_data = a_file.data;
    const double* __restrict__ b_data = b_file.data;
    
    // Single-threaded ultra-optimized SIMD with 4 accumulators
    __m256d acc1 = _mm256_setzero_pd();
    __m256d acc2 = _mm256_setzero_pd();
    __m256d acc3 = _mm256_setzero_pd();
    __m256d acc4 = _mm256_setzero_pd();
    
    int i = 0;
    const int simd_end = n & (~15); // Process 16 doubles at a time
    
    // Main SIMD loop with 4-way unrolling
    for (; i < simd_end; i += 16) {
        acc1 = _mm256_fmadd_pd(_mm256_loadu_pd(&a_data[i]), _mm256_loadu_pd(&b_data[i]), acc1);
        acc2 = _mm256_fmadd_pd(_mm256_loadu_pd(&a_data[i+4]), _mm256_loadu_pd(&b_data[i+4]), acc2);
        acc3 = _mm256_fmadd_pd(_mm256_loadu_pd(&a_data[i+8]), _mm256_loadu_pd(&b_data[i+8]), acc3);
        acc4 = _mm256_fmadd_pd(_mm256_loadu_pd(&a_data[i+12]), _mm256_loadu_pd(&b_data[i+12]), acc4);
    }
    
    // Combine accumulators
    __m256d final_acc = _mm256_add_pd(_mm256_add_pd(acc1, acc2), _mm256_add_pd(acc3, acc4));
    
    // Handle remainder elements in groups of 4
    for (; i + 3 < n; i += 4) {
        final_acc = _mm256_fmadd_pd(_mm256_loadu_pd(&a_data[i]), _mm256_loadu_pd(&b_data[i]), final_acc);
    }
    
    // Horizontal sum
    __m128d high = _mm256_extractf128_pd(final_acc, 1);
    __m128d low = _mm256_castpd256_pd128(final_acc);
    __m128d sum128 = _mm_add_pd(low, high);
    sum128 = _mm_hadd_pd(sum128, sum128);
    double acc = _mm_cvtsd_f64(sum128);
    
    // Handle final scalar elements
    for (; i < n; ++i) {
        acc += a_data[i] * b_data[i];
    }
    
    return write_scalar(acc);
}
} // namespace solution
