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

## Лицензия и CLA

Copyright (C) 2026 OffRAM Contributors.

OffRAM Community распространяется под **AGPL-3.0-only** (см. [LICENSE](LICENSE)). Проект использует двойное лицензирование: те же правообладатели продают коммерческую лицензию (**OffRAM Pro**, [offram.io](https://offram.io)).

Чтобы это оставалось возможным, каждый контрибьютор принимает **[Contributor License Agreement](CLA.md)** (текст на английском):

- добавьте в первый pull request строку `I have read the OffRAM CLA (CLA.md) and agree to its terms.`;
- подписывайте каждый коммит (`git commit -s`).

Pull request без строки CLA не может быть принят.
