#pragma once
#include <string>

namespace solution {
    // Computes dot product of two sparse vectors stored in COO format. Returns path to a file containing one float.
    std::string compute(const std::string &a_path, const std::string &b_path, int n);
}
