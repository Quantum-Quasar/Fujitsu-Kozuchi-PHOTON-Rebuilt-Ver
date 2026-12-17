#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdint.h>
#include <sys/mman.h>
#include <unistd.h>

typedef void *(*mmap_fn_t)(void *, size_t, int, int, int, off_t);

/*
 * Selective madvise for mapped GGUF weight files:
 * - Apply MADV_RANDOM strictly to the page-aligned token_embd.weight slice
 *   (random token ID lookups benefit from suppressing sequential readahead).
 * - Apply MADV_HUGEPAGE and MADV_WILLNEED (or MADV_SEQUENTIAL for >4 GiB)
 *   to the transformer layer slice outside token_embd.weight.
 * - NEVER apply MADV_RANDOM to the entire GGUF mapping (causes a 13.3x
 *   sequential weight-sweep regression).
 */
int photon_madvise_token_embd(void *mapped_base, size_t mapped_size,
                              size_t embd_offset, size_t embd_bytes) {
    if (mapped_base == NULL || mapped_size == 0 || embd_bytes == 0 ||
        embd_offset >= mapped_size) {
        return -1;
    }

    long ps = sysconf(_SC_PAGESIZE);
    size_t page_size = (ps > 0) ? (size_t)ps : (size_t)4096;
    size_t page_mask = page_size - 1;
    uint8_t *base = (uint8_t *)mapped_base;

    size_t embd_start = embd_offset & ~page_mask;
    size_t embd_end = embd_offset + embd_bytes;
    if (embd_end < embd_offset || embd_end > mapped_size) {
        embd_end = mapped_size;
    }

    int rc = 0;
    if (embd_end > embd_start) {
        if (madvise(base + embd_start, embd_end - embd_start, MADV_RANDOM) != 0) {
            rc = -1;
        }
    }

    size_t layers_start = (embd_end + page_mask) & ~page_mask;
    if (layers_start < mapped_size) {
        size_t layers_len = mapped_size - layers_start;
#ifdef MADV_HUGEPAGE
        (void)madvise(base + layers_start, layers_len, MADV_HUGEPAGE);
#endif
        if (layers_len <= (UINT64_C(4) << 30)) {
            (void)madvise(base + layers_start, layers_len, MADV_WILLNEED);
        } else {
            (void)madvise(base + layers_start, layers_len, MADV_SEQUENTIAL);
        }
    }
    return rc;
}

/* Keep very large CPU weight mappings demand-paged at worker startup. */
void *mmap(void *address, size_t length, int protection, int flags, int fd, off_t offset) {
    static mmap_fn_t original_cached = NULL;
    mmap_fn_t original = __atomic_load_n(&original_cached, __ATOMIC_ACQUIRE);
    if (original == NULL) {
        original = (mmap_fn_t)dlsym(RTLD_NEXT, "mmap");
        if (original != NULL) {
            __atomic_store_n(&original_cached, original, __ATOMIC_RELEASE);
        } else {
            return MAP_FAILED;
        }
    }
    if (fd >= 0 && length >= UINT64_C(8589934592)) {
        flags &= ~MAP_POPULATE;
    }
    void *mapped = original(address, length, protection, flags, fd, offset);
    if (mapped != MAP_FAILED && fd >= 0 &&
        (protection & PROT_READ) && !(protection & PROT_WRITE) &&
        length >= (UINT64_C(2) << 20)) {
        /* Never apply MADV_RANDOM on the whole GGUF mapping; only hint hugepages. */
#ifdef MADV_HUGEPAGE
        (void)madvise(mapped, length, MADV_HUGEPAGE);
#endif
    }
    return mapped;
}
