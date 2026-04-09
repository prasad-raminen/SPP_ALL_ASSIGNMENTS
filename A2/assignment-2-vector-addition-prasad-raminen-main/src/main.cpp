#include <fstream>
#include <string>
#include <filesystem>
#include <immintrin.h>
#include <studentlib.h>
#include <memory>

namespace solution {
std::string compute(const std::string &x_path, const std::string &y_path, int n) {
    // Open files
    std::ifstream x_in(x_path, std::ios::binary);
    std::ifstream y_in(y_path, std::ios::binary);
    
    // Result file
    const std::string out_path = (std::filesystem::temp_directory_path() / "vecadd_out.dat").string();
    std::ofstream out(out_path, std::ios::binary | std::ios::trunc);
    
    // Use 512KB chunks for L3 cache efficiency
    constexpr size_t CHUNK_SIZE = 65536;
    
    auto x_buf = std::make_unique<double[]>(CHUNK_SIZE);
    auto y_buf = std::make_unique<double[]>(CHUNK_SIZE);
    
    // Process chunks
    for (size_t off = 0; off < n; off += CHUNK_SIZE) {
        size_t sz = std::min(CHUNK_SIZE, (size_t)(n - off));
        
        // Read
        x_in.read(reinterpret_cast<char*>(x_buf.get()), sz * sizeof(double));
        y_in.read(reinterpret_cast<char*>(y_buf.get()), sz * sizeof(double));
        
        double * __restrict x = x_buf.get();
        double * __restrict y = y_buf.get();
        
        // ===== SUPER OPTIMIZED SIMD =====
        size_t limit = (sz / 64) * 64;
        
        // Process 64 doubles per iteration (16 registers)
        for (size_t i = 0; i < limit; i += 64) {
            // Prefetch ahead
            _mm_prefetch((const char*)&x[i + 256], _MM_HINT_T0);
            _mm_prefetch((const char*)&y[i + 256], _MM_HINT_T0);
            
            // 8 SIMD operations per loop
            for (int j = 0; j < 64; j += 8) {
                __m256d xv = _mm256_loadu_pd(&x[i+j]);
                __m256d yv = _mm256_loadu_pd(&y[i+j]);
                _mm256_storeu_pd(&y[i+j], _mm256_add_pd(xv, yv));
                
                __m256d xv2 = _mm256_loadu_pd(&x[i+j+4]);
                __m256d yv2 = _mm256_loadu_pd(&y[i+j+4]);
                _mm256_storeu_pd(&y[i+j+4], _mm256_add_pd(xv2, yv2));
            }
        }
        
        // Tail
        for (size_t i = limit; i < sz; ++i) {
            y[i] += x[i];
        }
        // ===== END SUPER OPTIMIZED =====
        
        // Write
        out.write(reinterpret_cast<const char*>(y), sz * sizeof(double));
    }
    
    return out_path;
}
} // namespace solution
