#include "crc32c.h"

#if defined(__SSE4_2__) && (defined(__x86_64__) || defined(_M_X64))
#include <nmmintrin.h>
#define PRISMKV_HAS_HW_CRC32C 1
#else
#define PRISMKV_HAS_HW_CRC32C 0
#endif

namespace prismkv {

#if !PRISMKV_HAS_HW_CRC32C
namespace {

uint32_t compute_crc32c_sw(const uint8_t* data, size_t length, uint32_t seed) noexcept {
    uint32_t crc = ~seed;
    for (size_t i = 0; i < length; ++i) {
        crc ^= data[i];
        for (int b = 0; b < 8; ++b) {
            uint32_t mask = -(crc & 1u);
            crc = (crc >> 1) ^ (0x82F63B78u & mask);
        }
    }
    return ~crc;
}

}  // namespace
#endif

uint32_t compute_crc32c(const uint8_t* data, size_t length, uint32_t seed) noexcept {
#if PRISMKV_HAS_HW_CRC32C
    uint64_t crc = ~static_cast<uint64_t>(seed);
    size_t i = 0;
    while (i + 8 <= length) {
        uint64_t word = 0;
        __builtin_memcpy(&word, data + i, sizeof(uint64_t));
        crc = _mm_crc32_u64(crc, word);
        i += 8;
    }
    uint32_t crc32 = static_cast<uint32_t>(crc);
    while (i < length) {
        crc32 = _mm_crc32_u8(crc32, data[i]);
        ++i;
    }
    return ~crc32;
#else
    return compute_crc32c_sw(data, length, seed);
#endif
}

}  // namespace prismkv
