<p align="center">
  <strong>English</strong> · <a href="CONTRIBUTING.ru.md">Русский</a>
</p>

# Contributing

Thank you for contributing to OffRAM.

## Building and Testing

Keep the runtime free of external dependencies (standard C++20, platform I/O, and Apple Metal on macOS). Compiler warnings are treated as errors (`-Wall -Wextra -Werror`).

Run the build and test suite before submitting a pull request:

```bash
make clean
make -j4 all
make check
```

CMake builds are also verified in CI:

```bash
cmake -S . -B build-cmake -DCMAKE_BUILD_TYPE=Release
cmake --build build-cmake --config Release --parallel
ctest --test-dir build-cmake -C Release --output-on-failure
```

On Linux, CI additionally runs AddressSanitizer + UndefinedBehaviorSanitizer (`ASan + UBSan`).

## License

Copyright (C) 2026 OffRAM Contributors.

By submitting a contribution to this repository, you agree that your contribution will be licensed under **AGPL-3.0-only**. See [LICENSE](LICENSE).
