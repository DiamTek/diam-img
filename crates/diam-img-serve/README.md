# `diam-img-serve`

Hardened pure-Rust HTTP image sanitization microservice with a privacy-preserving SHA-256 hash-chained audit log.

## Endpoints

- `POST /v1/sanitize`: Accepts up to 25 MiB raw image stream and returns a canonical sanitized binary image with `X-Diam-Input-Sha256`, `X-Diam-Output-Sha256`, `X-Diam-Processing-Us`, `Content-Security-Policy: sandbox`, and `X-Content-Type-Options: nosniff`.
- `GET /v1/health`: Returns JSON health and active sandbox status.
- `GET /v1/metrics`: Exports Prometheus-compatible request, rejection, and arena peak gauges.

## License

Licensed under `AGPL-3.0-only`. See [LICENSE](LICENSE) for full terms.