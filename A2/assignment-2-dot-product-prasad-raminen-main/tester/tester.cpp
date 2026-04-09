#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>
#include <studentlib.h>

namespace {
std::vector<double> make_vec(int n, std::mt19937 &rng) {
    std::uniform_real_distribution<double> dist(-5.0, 5.0);
    std::vector<double> data(n);
    for (int i = 0; i < n; ++i) data[i] = dist(rng);
    return data;
}

std::string write_vec(const std::string &path, const std::vector<double> &v) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(v.data()), sizeof(double) * v.size());
    return path;
}

std::vector<double> read_vec(const std::string &path, int n) {
    std::vector<double> data(n);
    std::ifstream in(path, std::ios::binary);
    in.read(reinterpret_cast<char*>(data.data()), sizeof(double) * n);
    return data;
}

double read_scalar(const std::string &path) {
    double v = 0.0;
    std::ifstream in(path, std::ios::binary);
    in.read(reinterpret_cast<char*>(&v), sizeof(double));
    return v;
}
} // namespace

int main(int argc, char *argv[]) {
    if (argc < 2) {
        std::cerr << "Usage: ./tester <n> [seed]\n";
        return 1;
    }
    const int n = std::atoi(argv[1]);
    const int seed = (argc > 2) ? std::atoi(argv[2]) : std::random_device{}();
    std::mt19937 rng(seed);

    const std::string a_path = (std::filesystem::temp_directory_path() / ("dot_a_" + std::to_string(n) + ".dat")).string();
    const std::string b_path = (std::filesystem::temp_directory_path() / ("dot_b_" + std::to_string(n) + ".dat")).string();

    auto a = make_vec(n, rng);
    auto b = make_vec(n, rng);
    write_vec(a_path, a);
    write_vec(b_path, b);

    auto start = std::chrono::high_resolution_clock::now();
    const std::string out_path = solution::compute(a_path, b_path, n);
    auto stop = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::nanoseconds>(stop - start);

    double student = read_scalar(out_path);
    double ref = 0.0;
    for (int i = 0; i < n; ++i) ref += a[i] * b[i];

    double rel_err = std::abs(student - ref) / std::max(std::abs(ref), 1e-12);
    if (rel_err > 1e-12) {
        std::cerr << "Mismatch: got " << student << " expected " << ref << " rel_err " << rel_err << "\n";
        std::cout << -1 << std::endl;
        return 0;
    }

    std::filesystem::remove(out_path);
    std::cout << "OK in " << duration.count() << " ns" << std::endl;
    return 0;
}
