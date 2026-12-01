#include "optical_flow.h"

#include <cmath>
#include <iostream>

int main() {
    static frames_t frames[MAX_HEIGHT][MAX_WIDTH];
    static velocity_t outputs[MAX_HEIGHT][MAX_WIDTH];

    for (int r = 0; r < MAX_HEIGHT; r++) {
        for (int c = 0; c < MAX_WIDTH; c++) {
            frames[r][c] = 0;
        }
    }

    optical_flow(frames, outputs);

    int mismatches = 0;
    for (int r = 0; r < MAX_HEIGHT; r++) {
        for (int c = 0; c < MAX_WIDTH; c++) {
            const double vx = outputs[r][c].x.to_double();
            const double vy = outputs[r][c].y.to_double();
            if (std::fabs(vx) > 1e-9 || std::fabs(vy) > 1e-9) {
                if (mismatches < 8) {
                    std::cerr << "mismatch r=" << r << " c=" << c
                              << " vx=" << vx << " vy=" << vy << "\n";
                }
                mismatches++;
            }
        }
    }

    if (mismatches) {
        std::cerr << "FAIL: " << mismatches << " nonzero zero-flow outputs\n";
        return 1;
    }
    std::cout << "PASS: zero frames produce zero optical flow\n";
    return 0;
}
