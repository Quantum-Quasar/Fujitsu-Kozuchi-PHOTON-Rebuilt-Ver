#define _GNU_SOURCE
#include <dlfcn.h>
#include <stddef.h>
#include <stdint.h>
#include <sys/mman.h>

typedef void *(*mmap_fn_t)(void *, size_t, int, int, int, off_t);

static mmap_fn_t cached_original_mmap = NULL;

__attribute__((constructor))
static void photon_mmap_init(void) {
    if (cached_original_mmap == NULL) {
        cached_original_mmap = (mmap_fn_t)dlsym(RTLD_NEXT, "mmap");
    }
}

/* Keep very large CPU weight mappings demand-paged at worker startup and enable THP for >= 2 MiB mappings. */
void *mmap(void *address, size_t length, int protection, int flags, int fd, off_t offset) {
    mmap_fn_t original = cached_original_mmap;
    if (__builtin_expect(original == NULL, 0)) {
        original = (mmap_fn_t)dlsym(RTLD_NEXT, "mmap");
        cached_original_mmap = original;
    }
    if (fd >= 0 && length >= UINT64_C(8589934592)) {
        flags &= ~MAP_POPULATE;
    }
    void *ptr = original(address, length, protection, flags, fd, offset);
#ifdef MADV_HUGEPAGE
    if (ptr != MAP_FAILED && length >= (size_t)(2u * 1024u * 1024u)) {
        (void)madvise(ptr, length, MADV_HUGEPAGE);
    }
#endif
    return ptr;
}
