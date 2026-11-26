#pragma once

#include <cstddef>
#include <cstdint>

namespace prismkv {

// Compute Castagnoli CRC-32C checksum (uses hardware SSE4.2 intrinsics on x86_64).
uint32_t compute_crc32c(const uint8_t* data, size_t length, uint32_t seed = 0) noexcept;

}  // namespace prismkv
