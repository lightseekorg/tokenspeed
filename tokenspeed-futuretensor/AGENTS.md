# FutureTensor

## C++ style

Use the Google defaults for clang-format, clang-tidy and cpplint, with a
120-column limit. Install clang-format and cpplint from `requirements-lint.txt`.
Use Ubuntu 24.04's `clang-tidy-18` (LLVM 18.1.3) with a Clang compilation
database that includes the Python bindings and tests.

## Diagnostic messages

Use the same wording in C++ logs and status messages, Python exceptions,
warnings, and cleanup notes.

| Situation | Wording | Example |
| --- | --- | --- |
| Operation failed | `Fail to <verb> <object>` followed by the cause when known | `Fail to call epoll_wait: Bad file descriptor` |
| Invalid value | Show the value and constraint | `Invalid io_depth=0, must be positive` |
| Wrong type | Give the expected and actual types | `io_depth must be an int, got float` |
| Unsupported option | Suggest a supported alternative when possible | `Unsupported backend=URING for files in memory, use Backend.MMAP` |
| State conflict | Describe the current state | `Plan is already coalesced` |
| Fallback warning | Name the fallback and the reason | `Fall back to backend=MMAP: URING is not available on every rank` |

Use `key=value` for relevant context such as `rank=1` or `offset=4096`.
Use paired single quotes for paths and free-form strings, as in
`Fail to open 'weights.safetensors'`.
Add context only when it helps locate the failure.

Keep the C++ core exception-free. Return recoverable errors through `Status`,
`StatusOr`, or `Result` without logging them again. Use `fmt` on the error path.
Reserve `Assert` for internal invariants. It supplies `Check failed: `.
Use `Fatal` for unrecoverable operation failures. Pass the saved error code
to `ErrnoStatus` or `Fatal` for system errors.

Preserve status codes, Python exception types and causes. Attach secondary
cleanup failures with `add_note()`. Keep the `FUTURETENSOR_LOAD` JSON format
unchanged when editing messages.

## Performance

For changes to a critical path, compare the affected [benchmarks](benchmarks/README.md)
against the base revision using the same inputs and build settings.
