#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <unordered_set>
#include <vector>
#include <studentlib.h>

struct Entry {
    int index;
    double value;
};

namespace {
std::vector<Entry> make_sparse(int n, double density, std::mt19937 &rng) {
    int nnz = static_cast<int>(n * density);
    nnz = std::max(1, nnz);
    std::uniform_int_distribution<int> idx_dist(0, n - 1);
    std::uniform_real_distribution<double> val_dist(-5.0, 5.0);

    std::unordered_set<int> used;
    used.reserve(nnz * 2);
    std::vector<Entry> data;
    data.reserve(nnz);
    while (static_cast<int>(data.size()) < nnz) {
        int idx = idx_dist(rng);
        if (used.insert(idx).second) {
            data.push_back({idx, val_dist(rng)});
        }
    }
    std::sort(data.begin(), data.end(), [](const Entry &a, const Entry &b){ return a.index < b.index; });
    return data;
}

std::string write_sparse(const std::string &path, const std::vector<Entry> &v) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    int nnz = static_cast<int>(v.size());
    out.write(reinterpret_cast<const char*>(&nnz), sizeof(int));
    for (const auto &e : v) {
        out.write(reinterpret_cast<const char*>(&e.index), sizeof(int));
        out.write(reinterpret_cast<const char*>(&e.value), sizeof(double));
    }
    return path;
}

double read_scalar(const std::string &path) {
    double v = 0.0;
    std::ifstream in(path, std::ios::binary);
    in.read(reinterpret_cast<char*>(&v), sizeof(double));
    return v;
}
} // namespace

int main(int argc, char *argv[]) {
    if (argc < 3) {
        std::cerr << "Usage: ./tester <n> <density 0..1> [seed]\n";
        return 1;
    }
    const int n = std::atoi(argv[1]);
    const double density = std::atof(argv[2]);
    const int seed = (argc > 3) ? std::atoi(argv[3]) : std::random_device{}();
    std::mt19937 rng(seed);

    const std::string a_path = (std::filesystem::temp_directory_path() / ("sparsedot_a_" + std::to_string(n) + ".dat")).string();
    const std::string b_path = (std::filesystem::temp_directory_path() / ("sparsedot_b_" + std::to_string(n) + ".dat")).string();

    auto a = make_sparse(n, density, rng);
    auto b = make_sparse(n, density, rng);
    write_sparse(a_path, a);
    write_sparse(b_path, b);

    auto start = std::chrono::high_resolution_clock::now();
    const std::string out_path = solution::compute(a_path, b_path, n);
    auto stop = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::nanoseconds>(stop - start);

    double student = read_scalar(out_path);
    double ref = 0.0;
    size_t i = 0, j = 0;
    while (i < a.size() && j < b.size()) {
        if (a[i].index == b[j].index) {
            ref += a[i].value * b[j].value;
            ++i; ++j;
        } else if (a[i].index < b[j].index) {
            ++i;
        } else {
            ++j;
        }
    }

    double rel_err = std::abs(student - ref) / std::max(std::abs(ref), 1e-12);
    if (rel_err > 1e-12) {
        std::cerr << "Mismatch got " << student << " expected " << ref << " rel_err " << rel_err << "\n";
        std::cout << -1 << std::endl;
        return 0;
    }

    std::filesystem::remove(out_path);
    std::cout << "OK in " << duration.count() << " ns" << std::endl;
    return 0;
}
