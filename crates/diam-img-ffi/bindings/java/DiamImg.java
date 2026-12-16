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

package io.diamtek.diamimg;

import java.lang.foreign.*;
import java.lang.invoke.MethodHandle;
import java.nio.file.Path;

/**
 * Java 22+ Project Panama Foreign Function & Memory (FFM) binding for {@code libdiam_img_ffi}.
 */
public final class DiamImg implements AutoCloseable {
    public static final int DIAM_OK = 0;
    public static final int DIAM_ERR_OUTPUT_BUFFER_TOO_SMALL = 5;
    public static final byte FORMAT_WEBP = 0;
    public static final byte FORMAT_AVIF = 1;
    public static final byte FORMAT_PNG = 2;
    public static final byte FORMAT_JPEG = 3;
    public static final byte PROFILE_STANDARD = 0;
    public static final byte PROFILE_PARANOID = 1;

    public static final StructLayout POLICY_LAYOUT = MemoryLayout.structLayout(
        ValueLayout.JAVA_INT.withName("max_width"),
        ValueLayout.JAVA_INT.withName("max_height"),
        ValueLayout.JAVA_LONG.withName("max_pixels"),
        ValueLayout.JAVA_INT.withName("target_max_width"),
        ValueLayout.JAVA_INT.withName("target_max_height"),
        ValueLayout.JAVA_BYTE.withName("output_format"),
        ValueLayout.JAVA_BYTE.withName("quality"),
        ValueLayout.JAVA_BYTE.withName("profile"),
        ValueLayout.JAVA_BYTE.withName("allow_orientation"),
        MemoryLayout.paddingLayout(4)
    );

    private final MethodHandle sanitizeHandle;
    private final MethodHandle destroyHandle;
    private final MemorySegment ctx;
    private boolean closed = false;

    public DiamImg(Path libraryPath, long arenaBytes) {
        Arena arena = Arena.global();
        SymbolLookup lookup = SymbolLookup.libraryLookup(libraryPath, arena);
        Linker linker = Linker.nativeLinker();

        MethodHandle createHandle = linker.downcallHandle(
            lookup.find("diam_ctx_create").orElseThrow(),
            FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.JAVA_LONG)
        );
        this.sanitizeHandle = linker.downcallHandle(
            lookup.find("diam_sanitize_buffer").orElseThrow(),
            FunctionDescriptor.of(
                ValueLayout.JAVA_INT,
                ValueLayout.ADDRESS,
                ValueLayout.ADDRESS,
                ValueLayout.ADDRESS,
                ValueLayout.JAVA_LONG,
                ValueLayout.ADDRESS,
                ValueLayout.JAVA_LONG,
                ValueLayout.ADDRESS
            )
        );
        this.destroyHandle = linker.downcallHandle(
            lookup.find("diam_ctx_destroy").orElseThrow(),
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS)
        );

        try {
            this.ctx = (MemorySegment) createHandle.invokeExact(arenaBytes);
        } catch (Throwable t) {
            throw new IllegalStateException("Failed to create DiamContext", t);
        }
        if (this.ctx.equals(MemorySegment.NULL)) {
            throw new IllegalStateException("diam_ctx_create returned NULL");
        }
    }

    public synchronized byte[] sanitize(byte[] input, byte outputFormat, byte quality, byte profile) {
        if (closed) {
            throw new IllegalStateException("DiamImg context is closed");
        }
        try (Arena callArena = Arena.ofConfined()) {
            MemorySegment policySeg = callArena.allocate(POLICY_LAYOUT);
            policySeg.set(ValueLayout.JAVA_INT, 0, 16384);
            policySeg.set(ValueLayout.JAVA_INT, 4, 16384);
            policySeg.set(ValueLayout.JAVA_LONG, 8, 100_000_000L);
            policySeg.set(ValueLayout.JAVA_INT, 16, 0);
            policySeg.set(ValueLayout.JAVA_INT, 20, 0);
            policySeg.set(ValueLayout.JAVA_BYTE, 24, outputFormat);
            policySeg.set(ValueLayout.JAVA_BYTE, 25, quality);
            policySeg.set(ValueLayout.JAVA_BYTE, 26, profile);
            policySeg.set(ValueLayout.JAVA_BYTE, 27, (byte) 0);

            MemorySegment inSeg = callArena.allocateFrom(ValueLayout.JAVA_BYTE, input);
            MemorySegment writtenSeg = callArena.allocate(ValueLayout.JAVA_LONG);
            long outCap = Math.max(262_144L, (long) input.length * 4L);
            for (int attempt = 0; attempt < 6; attempt++) {
                MemorySegment outSeg = callArena.allocate(outCap);
                int status = (int) sanitizeHandle.invokeExact(
                    ctx,
                    policySeg,
                    inSeg,
                    (long) input.length,
                    outSeg,
                    outCap,
                    writtenSeg
                );
                if (status == DIAM_OK) {
                    long written = writtenSeg.get(ValueLayout.JAVA_LONG, 0);
                    return outSeg.asSlice(0, written).toArray(ValueLayout.JAVA_BYTE);
                }
                if (status != DIAM_ERR_OUTPUT_BUFFER_TOO_SMALL) {
                    throw new IllegalStateException("diam_sanitize_buffer failed with status " + status);
                }
                outCap *= 2L;
            }
            throw new IllegalStateException("diam_sanitize_buffer failed: output buffer too small");
        } catch (RuntimeException e) {
            throw e;
        } catch (Throwable t) {
            throw new IllegalStateException("FFM invocation failed", t);
        }
    }

    @Override
    public synchronized void close() {
        if (!closed) {
            closed = true;
            try {
                destroyHandle.invokeExact(ctx);
            } catch (Throwable ignored) {
            }
        }
    }
}