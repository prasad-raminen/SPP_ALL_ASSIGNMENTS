#pragma once
#include <string>

namespace solution {
    // Computes c = a + b for vectors of length n. Returns path to output file.
    std::string compute(const std::string &a_path, const std::string &b_path, int n);
}
