
#include <vector>
#include <fstream>
#include <string>
#include <filesystem>
#include <algorithm>
#include <studentlib.h>

namespace solution {
struct Entry {
    int index;
    double value;
};

namespace {
std::vector<Entry> read_sparse(const std::string &path) {
    std::ifstream in(path, std::ios::binary);
    int nnz = 0;
    in.read(reinterpret_cast<char*>(&nnz), sizeof(int));
    std::vector<Entry> data(nnz);
    for (int i = 0; i < nnz; ++i) {
        in.read(reinterpret_cast<char*>(&data[i].index), sizeof(int));
        in.read(reinterpret_cast<char*>(&data[i].value), sizeof(double));
    }
    return data;
}

std::string write_scalar(double value) {
    const std::string out_path = (std::filesystem::temp_directory_path() / "sparse_dot_out.dat").string();
    std::ofstream out(out_path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(&value), sizeof(double));
    return out_path;
}
} // namespace

std::string compute(const std::string &a_path, const std::string &b_path, int /*n*/) {
    auto a = read_sparse(a_path);
    auto b = read_sparse(b_path);

    double acc = 0.0;
    const size_t BLOCK_SIZE = 1024;  // Tune this based on L1 cache size
    
    size_t i = 0, j = 0;
    const size_t a_size = a.size();
    const size_t b_size = b.size();
    
    const Entry* a_data = a.data();
    const Entry* b_data = b.data();
    
    while (i < a_size && j < b_size) {
        // Process blocks that fit in cache
        size_t i_end = std::min(i + BLOCK_SIZE, a_size);
        size_t j_end = std::min(j + BLOCK_SIZE, b_size);
        
        // Local intersection within block (hot in cache)
        size_t i_local = i;
        size_t j_local = j;
        
        while (i_local < i_end && j_local < j_end) {
            if (a_data[i_local].index == b_data[j_local].index) {
                acc += a_data[i_local].value * b_data[j_local].value;
                ++i_local; ++j_local;
            } else if (a_data[i_local].index < b_data[j_local].index) {
                ++i_local;
            } else {
                ++j_local;
            }
        }
        
        i = i_local;
        j = j_local;
        
        // Skip ahead optimization for large gaps
        if (i == i_end && i < a_size && j < b_size && a_data[i].index > b_data[j].index) {
            // Skip in b to catch up with a
            int target_idx = a_data[i].index;
            while (j < b_size && b_data[j].index < target_idx) ++j;
        }
        if (j == j_end && j < b_size && i < a_size && b_data[j].index > a_data[i].index) {
            // Skip in a to catch up with b
            int target_idx = b_data[j].index;
            while (i < a_size && a_data[i].index < target_idx) ++i;
        }
    }

    return write_scalar(acc);
}
}

