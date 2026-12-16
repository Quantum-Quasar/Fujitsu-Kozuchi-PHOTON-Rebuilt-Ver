#define _GNU_SOURCE
#define _LARGEFILE64_SOURCE
#include <dlfcn.h>
#include <stddef.h>
#include <stdatomic.h>
#include <stdint.h>
#include <sys/mman.h>

/* Keep very large CPU weight mappings demand-paged at worker startup,
 * cache dlsym(RTLD_NEXT) once to avoid global ld.so lock contention,
 * interpose mmap64, and advise MADV_HUGEPAGE on multi-GiB file mappings. */
typedef void *(*mmap_fn)(void *, size_t, int, int, int, off_t);
static _Atomic mmap_fn real_mmap = NULL;

__attribute__((constructor))
static void init_photon_mmap(void) {
    atomic_store_explicit(
        &real_mmap, (mmap_fn)dlsym(RTLD_NEXT, "mmap"), memory_order_release);
}

static inline mmap_fn get_real_mmap(void) {
    mmap_fn fn = atomic_load_explicit(&real_mmap, memory_order_acquire);
    if (__builtin_expect(!fn, 0)) {
        fn = (mmap_fn)dlsym(RTLD_NEXT, "mmap");
        atomic_store_explicit(&real_mmap, fn, memory_order_release);
    }
    return fn;
}

static void *photon_mmap_impl(void *address, size_t length, int protection, int flags, int fd, off_t offset) {
    int large_file = (fd >= 0 && length >= UINT64_C(8589934592));
    if (large_file) {
        flags &= ~MAP_POPULATE;
    }
    void *ptr = get_real_mmap()(address, length, protection, flags, fd, offset);
#ifdef MADV_HUGEPAGE
    if (large_file && ptr != MAP_FAILED) {
        madvise(ptr, length, MADV_HUGEPAGE);
    }
#endif
    return ptr;
}

void *mmap(void *address, size_t length, int protection, int flags, int fd, off_t offset) {
    return photon_mmap_impl(address, length, protection, flags, fd, offset);
}

void *mmap64(void *address, size_t length, int protection, int flags, int fd, off_t offset) {
    return photon_mmap_impl(address, length, protection, flags, fd, (off_t)offset);
}
