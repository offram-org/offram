<p align="center">
  <a href="CONTRIBUTING.md">English</a> · <strong>Русский</strong>
</p>

# Участие в разработке

Спасибо за интерес к развитию OffRAM.

## Сборка и тестирование

Ядро не должно зависеть от сторонних библиотек (только стандартный C++20, системный I/O и Apple Metal на macOS). Предупреждения компилятора трактуются как ошибки (`-Wall -Wextra -Werror`).

Перед отправкой pull request выполните сборку и проверки:

```bash
make clean
make -j4 all
make check
```

В CI также проверяется сборка через CMake:

```bash
cmake -S . -B build-cmake -DCMAKE_BUILD_TYPE=Release
cmake --build build-cmake --config Release --parallel
ctest --test-dir build-cmake -C Release --output-on-failure
```

На Linux дополнительно прогоняются AddressSanitizer + UndefinedBehaviorSanitizer (`ASan + UBSan`).

## Лицензия

Copyright (C) 2026 OffRAM Contributors.

Отправляя вклад в этот репозиторий, вы соглашаетесь лицензировать его под **AGPL-3.0-only**. См. [LICENSE](LICENSE).
