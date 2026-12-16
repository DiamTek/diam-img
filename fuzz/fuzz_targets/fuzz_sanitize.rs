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

#![no_main]

use diam_img_codecs::{inspect_image, sanitize_image};
use diam_img_core::{Arena, SecurityPolicy};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let policy = SecurityPolicy::default();
    let _ = inspect_image(data, &policy);
    let mut arena_buf = vec![0u8; 4 * 1024 * 1024];
    let mut out_buf = vec![0u8; 4 * 1024 * 1024];
    let mut arena = Arena::new(&mut arena_buf);
    let _ = sanitize_image(data, &mut out_buf, &mut arena, &policy);
});