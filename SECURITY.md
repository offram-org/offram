<p align="center">
  <strong>English</strong> · <a href="SECURITY.ru.md">Русский</a>
</p>

# Security Policy

## Supported Versions

| Version | Supported |
| :--- | :--- |
| `0.1.x` | Yes |

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for security vulnerabilities.

Report vulnerabilities privately via GitHub Security Advisories:
- https://github.com/offram-org/offram/security/advisories/new

Include reproduction steps, affected version and platform, and potential impact. We will acknowledge receipt and coordinate a fix before public disclosure.

## Deployment Security Guidance

- **Loopback by default:** `offram serve` binds to `127.0.0.1` by default. Do not expose it directly to untrusted networks without authentication and TLS.
- **API key protection:** prefer `--api-key-file <path>` (or `OFFRAM_API_KEY_FILE` / `OFFRAM_API_KEY`) over `--api-key <key>`, which is visible in `ps` and shell history. `GET /health` and `OPTIONS` stay unauthenticated; all other endpoints require `Authorization: Bearer <key>` or `x-api-key`.
- **No built-in TLS:** terminate TLS in a reverse proxy (Caddy, nginx, etc.) whenever binding outside loopback.
- **CORS:** disabled by default. Avoid `--cors-origin '*'` on authenticated or sensitive endpoints.
- **Untrusted GGUF files:** loading validates GGUF header bounds, dimensions, and tensor offsets, and model downloads enforce HTTPS by default (`--proto =https`). Only load `.gguf` files from trusted sources.
