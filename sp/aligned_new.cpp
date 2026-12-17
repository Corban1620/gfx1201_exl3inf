// Workaround for ROCm 10.1 / libamdhip64 7.16: amd::ReferenceCountedObject's class-scope
// operator new hands 16-byte-aligned storage to objects with alignas(64) members (VirtualGPU),
// and the AVX aligned stores in the constructor fault. Force 64-byte alignment globally.
#include <cstdlib>
#include <new>

void* operator new(std::size_t n) {
    void* p = nullptr;
    if (::posix_memalign(&p, 64, n ? n : 1) != 0) throw std::bad_alloc();
    return p;
}
void* operator new[](std::size_t n) { return ::operator new(n); }
void operator delete(void* p) noexcept { ::free(p); }
void operator delete[](void* p) noexcept { ::free(p); }
void operator delete(void* p, std::size_t) noexcept { ::free(p); }
void operator delete[](void* p, std::size_t) noexcept { ::free(p); }
void* operator new(std::size_t n, std::align_val_t a) {
    void* p = nullptr;
    std::size_t al = static_cast<std::size_t>(a);
    if (al < 64) al = 64;
    if (::posix_memalign(&p, al, n ? n : 1) != 0) throw std::bad_alloc();
    return p;
}
void* operator new[](std::size_t n, std::align_val_t a) { return ::operator new(n, a); }
void operator delete(void* p, std::align_val_t) noexcept { ::free(p); }
void operator delete[](void* p, std::align_val_t) noexcept { ::free(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { ::free(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { ::free(p); }
