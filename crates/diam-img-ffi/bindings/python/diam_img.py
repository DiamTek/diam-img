# diam-img
# Copyright (C) 2026 DiamTek / Alexéy Shishkin
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as
# published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""Python ctypes binding for libdiam_img_ffi."""

import ctypes
from pathlib import Path


class DiamPolicy(ctypes.Structure):
    _fields_ = [
        ("max_width", ctypes.c_uint32),
        ("max_height", ctypes.c_uint32),
        ("max_pixels", ctypes.c_uint64),
        ("target_max_width", ctypes.c_uint32),
        ("target_max_height", ctypes.c_uint32),
        ("output_format", ctypes.c_uint8),
        ("quality", ctypes.c_uint8),
        ("profile", ctypes.c_uint8),
        ("allow_orientation", ctypes.c_uint8),
    ]


class DiamImg:
    """Thread-unsafe wrapper around a DiamContext handle."""

    def __init__(self, lib_path: str | Path, arena_bytes: int = 4 * 1024 * 1024) -> None:
        self._lib = ctypes.CDLL(str(lib_path))
        self._lib.diam_ctx_create.argtypes = [ctypes.c_size_t]
        self._lib.diam_ctx_create.restype = ctypes.c_void_p
        self._lib.diam_ctx_destroy.argtypes = [ctypes.c_void_p]
        self._lib.diam_ctx_destroy.restype = None
        self._lib.diam_policy_default.argtypes = []
        self._lib.diam_policy_default.restype = DiamPolicy
        self._lib.diam_sanitize_buffer.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(DiamPolicy),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        self._lib.diam_sanitize_buffer.restype = ctypes.c_int

        self._ctx = self._lib.diam_ctx_create(arena_bytes)
        if not self._ctx:
            raise MemoryError("diam_ctx_create returned NULL")

    def sanitize(self, data: bytes, output_format: int = 0, quality: int = 85, profile: int = 0) -> bytes:
        if not self._ctx:
            raise RuntimeError("DiamImg context is closed")
        policy = self._lib.diam_policy_default()
        policy.output_format = output_format
        policy.quality = quality
        policy.profile = profile

        in_buf = (ctypes.c_uint8 * len(data)).from_buffer_copy(data)
        out_cap = max(262_144, len(data) * 4)
        written = ctypes.c_size_t(0)
        for _ in range(6):
            out_buf = (ctypes.c_uint8 * out_cap)()
            status = self._lib.diam_sanitize_buffer(
                self._ctx, ctypes.byref(policy), in_buf, len(data), out_buf, out_cap, ctypes.byref(written)
            )
            if status == 0:
                return bytes(out_buf[: written.value])
            if status != 5:
                raise RuntimeError(f"diam_sanitize_buffer failed with status {status}")
            out_cap *= 2
        raise RuntimeError("diam_sanitize_buffer failed: output buffer too small")

    def close(self) -> None:
        if self._ctx:
            self._lib.diam_ctx_destroy(self._ctx)
            self._ctx = None

    def __enter__(self) -> "DiamImg":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()