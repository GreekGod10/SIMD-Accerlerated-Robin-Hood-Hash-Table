#include "v1_linear/rh_map_v1.hpp"
#include <fstream>
#include <iostream>
#include <random>
#include <vector>

int main(int argc, char** argv) {
    std::size_t n = (argc > 1) ? std::stoul(argv[1]) : 100000;
    std::string out_path = (argc > 2) ? argv[2] : "../results/phase1_probe_distribution.csv";

    std::vector<int> keys(n);
    std::mt19937 rng(42); // same seed as your other benchmarks, for consistency
    std::uniform_int_distribution<int> dist(0, 10'000'000);
    for (auto& k : keys) k = dist(rng);

    RHMapV1Linear<int, int> map;
    for (int k : keys) map.insert(k, k);

    auto distribution = map.probe_length_distribution();

    std::ofstream out(out_path);
    out << "probe_length\n";
    for (auto p : distribution) out << p << "\n";

    std::cout << "Wrote " << distribution.size() << " probe lengths to " << out_path << "\n";
    std::cout << "Average probe length: " << map.average_probe_length() << "\n";
    std::cout << "Max probe length: "     << map.max_probe_length()     << "\n";
    return 0;
}