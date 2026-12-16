// CPU data path for quality_data.Dataset. Preserve FP32 rounding boundaries.
#include <algorithm>
#include <array>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>
#include <tuple>
#include <vector>

namespace {
using Index = std::int64_t;
constexpr int max_side = 448;
constexpr int max_cells = 5 * (max_side / 16) * (max_side / 16);

struct Job {
    int size, cells, batch;
    bool multi, assignment;
    const unsigned char* images;
    const double* labels;
    const Index *offsets, *indices, *windows;
    const unsigned char* flips;
    const float* scales;
    float *inputs, *targets, *weights;
};

struct Box {
    int label;
    double x, y, r, b;
    double area() const { return (r - x) * (b - y); }
    bool operator<(const Box& other) const {
        if (area() != other.area()) return area() > other.area();
        return std::tie(label,x,y,r,b) < std::tie(other.label,other.x,other.y,other.r,other.b);
    }
};

struct Crop {
    int span, left, top;
    bool mirror;
};

bool clip(Box& a, const Crop crop, int size) {
    if (crop.mirror) {
        const double left = 1 - a.r;
        a.r = 1 - a.x;
        a.x = left;
    }
    a.x = (a.x * size - crop.left) / crop.span;
    a.r = (a.r * size - crop.left) / crop.span;
    a.y = (a.y * size - crop.top) / crop.span;
    a.b = (a.b * size - crop.top) / crop.span;
    const double area = a.area();
    a.x = std::max(0.,a.x);
    a.y = std::max(0.,a.y);
    a.r = std::min(1.,a.r);
    a.b = std::min(1.,a.b);
    return a.x < a.r && a.y < a.b && a.area() >= area * 0.5;
}

void pixels(const Job& job, int i, Crop crop) {
    const int size = job.size, plane = size * size;
    const auto* src = job.images + job.indices[i] * (3 * plane);
    auto* out = job.inputs + Index(i) * (3 * plane);
    const float scale = job.scales[i];
    if (crop.span == size && crop.left == 0 && crop.top == 0 && !crop.mirror) {
        for (int j = 0; j < 3 * plane; ++j)
            out[j] = std::min(1.f, src[j] * scale);
        return;
    }
    int cols[max_side], rows[max_side];
    int first = 0, last = size;
    for (int j = 0; j < size; ++j) {
        const int center = (2 * j + 1) * crop.span / (2 * size);
        const int x = center + crop.left;
        if (x < 0) first = j + 1;
        if (x >= size) last = std::min(last, j);
        cols[j] = crop.mirror ? size - 1 - x : x;
        rows[j] = center + crop.top;
    }
    float table[256];
    for (int k = 0; k < 256; ++k) table[k] = std::min(1.f, k * scale);
    for (int c = 0; c < 3; ++c) {
        for (int y = 0; y < size; ++y, out += size) {
            if (rows[y] < 0 || rows[y] >= size) {
                std::fill_n(out,size,table[114]);
                continue;
            }
            const auto* row = src + c * plane + rows[y] * size;
            std::fill(out,out+first,table[114]);
            for (int x = first; x < last; ++x) out[x] = table[row[cols[x]]];
            std::fill(out+last,out+size,table[114]);
        }
    }
}

struct Target {
    int cell, other, label;
    float x,y,w,h;
};

bool sample(const Job& job, int i) {
    const auto index = job.indices[i];
    const int size = job.size, cells = job.cells;
    const bool mirror = job.flips[i];
    Crop crop{size,0,0,mirror};
    if (job.windows) {
        const auto* win = job.windows + 3*i;
        if (win[0] < 1 || win[0] > size || win[1] < -size || win[1] > size ||
            win[2] < -size || win[2] > size) return false;
        crop.span = int(win[0]);
        crop.left = (size-crop.span)/2 + int(win[1]);
        crop.top = (size-crop.span)/2 + int(win[2]);
    }
    std::vector<Box> boxes;
    auto load = [&](bool transform) {
        for (Index j = job.offsets[index]; j < job.offsets[index+1]; ++j) {
            const double* a = job.labels + 5*j;
            if (!(a[0]>=0 && a[0]<20 && a[0]==int(a[0]) &&
                  a[1]>=0 && a[1]<a[3] && a[3]<=1 &&
                  a[2]>=0 && a[2]<a[4] && a[4]<=1)) return false;
            Box box{int(a[0]),a[1],a[2],a[3],a[4]};
            if (!transform || clip(box,crop,size)) boxes.push_back(box);
        }
        return true;
    };
    if (!load(job.windows != nullptr)) return false;
    if (boxes.empty()) {
        crop = {size,0,0,false};
        if (!load(false) || boxes.empty()) return false;
    }
    std::sort(boxes.begin(),boxes.end());
    std::vector<Target> targets, rescue;
    bool occupied[max_cells]{};
    const int fine = size/8, coarse = size/16;
    for (const auto& a : boxes) {
        const bool large = job.multi && a.area() >= .04;
        double x = (a.x+a.r)/2, y = (a.y+a.b)/2;
        if (!job.windows && mirror) x = 1 - x;
        auto locate = [&](bool bigger) {
            const int grid = !job.multi || bigger ? coarse : fine;
            const double gx = x*grid, gy = y*grid;
            const int cell = (bigger ? fine*fine : 0) + int(gy)*grid + int(gx);
            return Target{cell,0,a.label,float(gx-int(gx)),float(gy-int(gy)),
                          float(std::pow(a.r-a.x,.5)),float(std::pow(a.b-a.y,.5))};
        };
        auto t = locate(large);
        if (t.cell < 0 || t.cell >= cells) return false;
        if (job.assignment) {
            auto alt = locate(!large);
            if (alt.cell < 0 || alt.cell >= cells) return false;
            t.other = alt.cell;
            alt.other = t.cell;
            if (occupied[t.cell]) rescue.push_back(alt);
        }
        if (!occupied[t.cell]) {
            occupied[t.cell] = true;
            targets.push_back(t);
        }
    }
    for (const auto& t : rescue) {
        if (!occupied[t.cell]) {
            occupied[t.cell] = true;
            targets.push_back(t);
        }
    }
    auto* target = job.targets + Index(i)*25*cells;
    auto* weights = job.weights + Index(i)*25*cells;
    std::fill_n(target,25*cells,0.f);
    std::fill_n(weights,25*cells,0.f);
    const int count = int(targets.size());
    const float positive = 1.f / count;
    int negatives = cells - count;
    if (job.assignment) {
        for (const auto& t : targets) {
            if (!occupied[t.other] && weights[t.other] == 0) {
                weights[t.other] = 4;
                negatives += 3;
            }
        }
    }
    const float bg = 1.f / std::max(1,negatives);
    for (int j=0; j<cells; ++j) weights[j] = (weights[j] == 4 ? 4*bg : bg) / job.batch;
    for (const auto& t : targets) {
        float* v = target+t.cell;
        float* w = weights+t.cell;
        v[0] = v[(5+t.label)*cells] = 1;
        v[cells] = t.x;
        v[2*cells] = t.y;
        v[3*cells] = t.w;
        v[4*cells] = t.h;
        w[0] = positive / job.batch;
        for (int c=1; c<5; ++c) w[c*cells] = (5*positive) / job.batch;
        for (int c=5; c<25; ++c) w[c*cells] = w[0];
    }
    pixels(job,i,crop);
    return true;
}

} // namespace

extern "C" int oi20_loader_abi() { return 1; }

// Each call owns a disjoint range of samples. The Python executor waits for
// all workers before returning the buffers to the upload pipeline.
extern "C" int oi20_fill(int start,int stop,int n,int batch,int size,int cells,
                         int multi,int assignment,Index nlabels,
                         const unsigned char* images,const double* labels,
                         const Index* offsets,const Index* indices,const Index* windows,
                         const unsigned char* flips,const float* scales,
                         float* inputs,float* targets,float* weights) noexcept {
    if (size<=0 || size>max_side || size%16 || (assignment&&!multi) ||
        cells!=(multi?5:1)*(size/16)*(size/16) || start<0 || start>=stop ||
        stop>batch || batch>50000 || n<=0 || n>50000 || nlabels<=0 ||
        !images || !labels || !offsets || !indices || !flips || !scales ||
        !inputs || !targets || !weights) return 1;
    Job job{size,cells,batch,bool(multi),bool(assignment),images,labels,offsets,
            indices,windows,flips,scales,inputs,targets,weights};
    try {
        for (int i=start; i<stop; ++i) {
            const auto idx=indices[i];
            if(idx<0 || idx>=n || offsets[idx]<0 || offsets[idx+1]>nlabels ||
               offsets[idx]>=offsets[idx+1] || !sample(job,i)) return 2;
        }
    } catch (...) { return 3; }
    return 0;
}
