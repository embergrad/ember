// Optional CPU path. Compile with -ffp-contract=off, without fast-math.
#include <algorithm>
#include <array>
#include <cstddef>
#include <vector>

namespace {
struct Box {
    float x, y, r, b, area;
};
}

// Input has already been sorted stably by score and filtered by the decoder.
extern "C" int oi20_nms(const float* rows, std::size_t n, float threshold,
                        unsigned char* keep) noexcept {
    try {
        std::array<std::vector<Box>, 20> groups;
        for (std::size_t i = 0; i < n; ++i, rows += 6) {
            if (!(rows[0] >= 0 && rows[0] < 20)) return 1;
            auto& accepted = groups[static_cast<int>(rows[0])];
            const float x = rows[2], y = rows[3], r = rows[4], b = rows[5];
            const float area = (r - x) * (b - y);
            keep[i] = 1;
            for (const Box& a : accepted) {
                if (a.x >= r || a.r <= x || a.y >= b || a.b <= y) continue;
                const float w = std::min(a.r, r) - std::max(a.x, x);
                const float h = std::min(a.b, b) - std::max(a.y, y);
                const float inter = w * h;
                if (inter > threshold * (a.area + area - inter)) {
                    keep[i] = 0;
                    break;
                }
            }
            if (keep[i]) accepted.push_back({x,y,r,b,area});
        }
        return 0;
    } catch (...) {
        return 2;
    }
}
