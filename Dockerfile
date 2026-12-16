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

FROM rust:1.102-slim AS builder
WORKDIR /src
COPY . .
RUN cargo build --release -p diam-img-serve

FROM gcr.io/distroless/cc-debian12
COPY --from=builder /src/target/release/diam-img-serve /usr/local/bin/diam-img-serve
EXPOSE 8080
USER 65532:65532
ENTRYPOINT ["/usr/local/bin/diam-img-serve", "--bind", "0.0.0.0:8080"]