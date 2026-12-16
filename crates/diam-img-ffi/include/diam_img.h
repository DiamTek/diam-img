// diam-img
// Copyright (C) 2026 DiamTek / Alexéy Shishkin
//
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU Affero General Public License as
// published by the Free Software Foundation, either version 3 of the
// License, or (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU Affero General Public License for more details.
//
// You should have received a copy of the GNU Affero General Public License
// along with this program.  If not, see <https://www.gnu.org/licenses/>.

#ifndef DIAM_IMG_H
#define DIAM_IMG_H

#include <stddef.h>
#include <stdint.h>

#define DIAM_IMG_VERSION_MAJOR 0
#define DIAM_IMG_VERSION_MINOR 2
#define DIAM_IMG_VERSION_PATCH 0

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    DIAM_OK = 0,
    DIAM_ERR_INVALID_HEADER = 1,
    DIAM_ERR_DECOMPRESSION_BOMB = 2,
    DIAM_ERR_UNSUPPORTED_FORMAT = 3,
    DIAM_ERR_CORRUPT_BITSTREAM = 4,
    DIAM_ERR_OUTPUT_BUFFER_TOO_SMALL = 5,
    DIAM_ERR_ARENA_EXHAUSTED = 6,
    DIAM_ERR_TIMEOUT = 7,
    DIAM_ERR_DIMENSION_OVERFLOW = 8,
    DIAM_ERR_UNEXPECTED_EOF = 9,
    DIAM_ERR_PROGRESSIVE_TOO_LARGE = 10,
    DIAM_ERR_ANIMATION_REJECTED = 11,
    DIAM_ERR_INFLATION_RATIO_EXCEEDED = 12,
    DIAM_ERR_INVALID_POLICY = 13,
    DIAM_ERR_SANDBOX_ERROR = 14,
    DIAM_ERR_IO_ERROR = 15,
    DIAM_ERR_NULL_POINTER = 16
} DiamStatus;

typedef enum {
    DIAM_PROFILE_STANDARD = 0,
    DIAM_PROFILE_PARANOID = 1
} DiamSecurityProfile;

typedef struct {
    uint32_t max_width;
    uint32_t max_height;
    uint64_t max_pixels;
    uint32_t target_max_width;
    uint32_t target_max_height;
    uint8_t output_format;
    uint8_t quality;
    uint8_t profile;
    uint8_t allow_orientation;
} DiamPolicy;

typedef struct DiamContext DiamContext;

DiamPolicy diam_policy_default(void);

DiamContext *diam_ctx_create(size_t arena_bytes);

/* Thread safety: a DiamContext must not be used concurrently from multiple threads. */
DiamStatus diam_sanitize_buffer(
    DiamContext *ctx,
    const DiamPolicy *policy,
    const uint8_t *in_ptr,
    size_t in_len,
    uint8_t *out_ptr,
    size_t out_cap,
    size_t *out_written
);

void diam_ctx_destroy(DiamContext *ctx);

const char *diam_version(void);

const char *diam_status_str(DiamStatus status);

#ifdef __cplusplus
}
#endif

#endif /* DIAM_IMG_H */