#include <hip/hip_runtime.h>
#include <cstdio>
#include <vector>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
int main() {
    const char* path = "models/Qwen4-35B-A3B-exl3-4.17bpw_h5_ng8/ngram_embedding.safetensors";
    int fd = open(path, O_RDONLY);
    struct stat st{}; fstat(fd, &st);
    void* map = mmap(nullptr, (size_t) st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    std::printf("mapped %.1f GiB at %p\n", st.st_size / 1073741824.0, map);
    void* d = nullptr;
    hipError_t e = hipMalloc(&d, 1ull << 30);
    std::printf("malloc 1GiB err=%d ptr=%p\n", (int)e, d);
    std::vector<uint8_t> h(4u << 20, 0x5a);
    e = hipMemcpy(d, h.data(), 4u << 20, hipMemcpyHostToDevice);
    std::printf("memcpy4m err=%d\n", (int)e);
    e = hipMemcpy(d, (const uint8_t*) map + 1000000, 4u << 20, hipMemcpyHostToDevice);
    std::printf("memcpy-from-map err=%d\n", (int)e);
    return 0;
}
