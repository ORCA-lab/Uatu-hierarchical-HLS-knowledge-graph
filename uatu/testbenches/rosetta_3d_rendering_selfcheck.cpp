#include "rendering.h"
#include "host/input_data.h"

#include <cctype>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

static bit8 unpack_pixel(const bit32 output[NUM_FB], int x, int y) {
    const bit32 word = output[x * MAX_Y / 4 + y / 4];
    const int lo = 8 * (y % 4);
    return word(lo + 7, lo);
}

int main() {
    static bit32 input[3 * NUM_3D_TRI];
    static bit32 output[NUM_FB];

    for (int i = 0; i < NUM_3D_TRI; i++) {
        input[3 * i](7, 0) = triangle_3ds[i].x0;
        input[3 * i](15, 8) = triangle_3ds[i].y0;
        input[3 * i](23, 16) = triangle_3ds[i].z0;
        input[3 * i](31, 24) = triangle_3ds[i].x1;
        input[3 * i + 1](7, 0) = triangle_3ds[i].y1;
        input[3 * i + 1](15, 8) = triangle_3ds[i].z1;
        input[3 * i + 1](23, 16) = triangle_3ds[i].x2;
        input[3 * i + 1](31, 24) = triangle_3ds[i].y2;
        input[3 * i + 2](7, 0) = triangle_3ds[i].z2;
        input[3 * i + 2](31, 8) = 0;
    }

    rendering(input, output);

    std::ifstream golden("outputs_golden.txt");
    if (!golden) {
        std::cerr << "FAIL: missing outputs_golden.txt\n";
        return 1;
    }

    std::string line;
    std::getline(golden, line);
    std::vector<std::string> rows;
    while (std::getline(golden, line)) {
        std::string bits;
        for (char ch : line) {
            if (ch == '0' || ch == '1') {
                bits.push_back(ch);
            }
        }
        if (!bits.empty()) {
            rows.push_back(bits);
        }
    }

    if (rows.size() != MAX_X) {
        std::cerr << "FAIL: expected " << MAX_X << " golden rows, got " << rows.size() << "\n";
        return 1;
    }

    int mismatches = 0;
    for (int line_idx = 0; line_idx < MAX_X; line_idx++) {
        if (rows[line_idx].size() != MAX_Y) {
            std::cerr << "FAIL: malformed golden row " << line_idx << "\n";
            return 1;
        }
        const int y = MAX_X - 1 - line_idx;
        for (int x = 0; x < MAX_Y; x++) {
            const bool expected = rows[line_idx][x] == '1';
            const bool actual = unpack_pixel(output, x, y).to_uint() != 0;
            if (expected != actual) {
                if (mismatches < 8) {
                    std::cerr << "mismatch x=" << x << " y=" << y
                              << " expected=" << expected << " actual=" << actual << "\n";
                }
                mismatches++;
            }
        }
    }

    if (mismatches) {
        std::cerr << "FAIL: " << mismatches << " framebuffer mismatches\n";
        return 1;
    }
    std::cout << "PASS: 3D rendering framebuffer matches golden\n";
    return 0;
}
