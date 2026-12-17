#include <hip/hip_runtime.h>
#include <cstdio>
#include <vector>
int main() {
    hipDeviceProp_t p; hipGetDeviceProperties(&p, 0);
    std::printf("device=%s\n", p.name);
    size_t freeb = 0, totalb = 0; hipMemGetInfo(&freeb, &totalb);
    std::printf("free=%.1f MiB total=%.1f MiB\n", freeb/1048576.0, totalb/1048576.0);
    size_t need = 1742ull << 20;
    void* d = nullptr;
    hipError_t e = hipMalloc(&d, need);
    std::printf("malloc need=%.1f MiB err=%d ptr=%p\n", need/1048576.0, (int)e, d);
    if (e != hipSuccess) return 2;
    std::vector<uint8_t> h(need, 0x5a);
    std::printf("host=%p\n", h.data());
    e = hipMemcpy(d, h.data(), 4096, hipMemcpyHostToDevice);
    std::printf("memcpy4k err=%d\n", (int)e);
    e = hipMemcpy(d, h.data(), 64ull << 20, hipMemcpyHostToDevice);
    std::printf("memcpy64m err=%d\n", (int)e);
    hipStream_t s{};
    e = hipStreamCreateWithFlags(&s, hipStreamNonBlocking);
    std::printf("stream err=%d ptr=%p\n", (int)e, (void*)s);
    hipFree(d);
    return 0;
}
