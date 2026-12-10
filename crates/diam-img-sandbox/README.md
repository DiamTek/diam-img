# `diam-img-sandbox`

Cross-platform OS sandboxing and physical memory-locking primitives for `diam-img`.

## Backends

- **Linux:** `PR_SET_NO_NEW_PRIVS`, `RLIMIT_CORE = 0`, `RLIMIT_AS`, `Landlock`, and `seccomp-bpf`.
- **Windows:** Win32 Job Object (`PROCESS_MEMORY`, `ACTIVE_PROCESS`, `UILIMIT_ALL`) and dynamic-code mitigation (`ACG`).
- **macOS:** `setrlimit` (`RLIMIT_CORE = 0`, `RLIMIT_AS`) and POSIX `mlock`.
- **WASM / Portable:** Safe fallback for software fault isolation targets.

## License

Licensed under `AGPL-3.0-only`. See [LICENSE](LICENSE) for full terms.