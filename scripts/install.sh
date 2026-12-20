#!/bin/sh
set -eu

OFFRAM_REPO="${OFFRAM_REPO:-offram-org/offram}"
OFFRAM_VERSION="${OFFRAM_VERSION:-latest}"
OFFRAM_INSTALL_DIR="${OFFRAM_INSTALL_DIR:-$HOME/.local/bin}"

FROM_SOURCE=0

usage() {
    cat <<EOF
Usage: install.sh [OPTIONS]

Install the offram binary from GitHub Releases or build from source.

Options:
  --from-source    Skip release download and build from source
  -h, --help       Show this help message and exit

Environment variables:
  OFFRAM_REPO         GitHub repository (default: offram-org/offram)
  OFFRAM_VERSION      Release tag or 'latest' (default: latest)
  OFFRAM_INSTALL_DIR  Destination directory (default: \$HOME/.local/bin)
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --from-source)
            FROM_SOURCE=1
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            printf 'Error: unknown option: %s\n' "$1" >&2
            usage >&2
            exit 1
            ;;
    esac
    shift
done

detect_os() {
    case "$(uname -s)" in
        Darwin) printf 'darwin' ;;
        Linux)  printf 'linux' ;;
        *)
            printf 'Error: unsupported OS: %s\n' "$(uname -s)" >&2
            exit 1
            ;;
    esac
}

detect_arch() {
    case "$(uname -m)" in
        arm64|aarch64) printf 'arm64' ;;
        x86_64|amd64)  printf 'x86_64' ;;
        *)
            printf 'Error: unsupported architecture: %s\n' "$(uname -m)" >&2
            exit 1
            ;;
    esac
}

OS_TAG="$(detect_os)"
ARCH_TAG="$(detect_arch)"

TMPDIR_WORK="$(mktemp -d "${TMPDIR:-/tmp}/offram-install.XXXXXX")"
cleanup() {
    rm -rf "$TMPDIR_WORK"
}
trap cleanup EXIT INT TERM

print_path_hint() {
    case ":${PATH:-}:" in
        *":$OFFRAM_INSTALL_DIR:"*) ;;
        *)
            printf 'NOTE: add %s to PATH: export PATH="%s:$PATH"\n' "$OFFRAM_INSTALL_DIR" "$OFFRAM_INSTALL_DIR"
            ;;
    esac
}

try_release_install() {
    if ! command -v curl >/dev/null 2>&1 || ! command -v tar >/dev/null 2>&1; then
        return 1
    fi

    asset_name="offram-${OS_TAG}-${ARCH_TAG}.tar.gz"
    if [ "$OFFRAM_VERSION" = "latest" ]; then
        release_url="https://github.com/${OFFRAM_REPO}/releases/latest/download/${asset_name}"
    else
        release_url="https://github.com/${OFFRAM_REPO}/releases/download/${OFFRAM_VERSION}/${asset_name}"
    fi

    archive_path="${TMPDIR_WORK}/${asset_name}"
    extract_dir="${TMPDIR_WORK}/extract"
    mkdir -p "$extract_dir"

    printf 'Downloading %s...\n' "$release_url"
    if ! curl -fsSL "$release_url" -o "$archive_path"; then
        return 1
    fi
    if ! tar -xzf "$archive_path" -C "$extract_dir"; then
        return 1
    fi

    bin_path=""
    if [ -f "${extract_dir}/offram" ]; then
        bin_path="${extract_dir}/offram"
    else
        bin_path="$(find "$extract_dir" -type f -name offram | head -n 1 || true)"
    fi
    if [ -z "$bin_path" ] || [ ! -f "$bin_path" ]; then
        return 1
    fi

    mkdir -p "$OFFRAM_INSTALL_DIR"
    rm -f "${OFFRAM_INSTALL_DIR}/offram"
    install -m 0755 "$bin_path" "${OFFRAM_INSTALL_DIR}/offram"
    printf 'Installed offram -> %s/offram\n' "$OFFRAM_INSTALL_DIR"
    print_path_hint
    return 0
}

install_from_source() {
    if ! command -v git >/dev/null 2>&1; then
        printf 'Error: git is required for --from-source installation.\n' >&2
        exit 1
    fi
    if ! command -v make >/dev/null 2>&1; then
        printf 'Error: make is required for --from-source installation.\n' >&2
        exit 1
    fi

    src_dir="${TMPDIR_WORK}/src"
    repo_url="https://github.com/${OFFRAM_REPO}.git"

    printf 'Cloning %s...\n' "$repo_url"
    if [ "$OFFRAM_VERSION" = "latest" ]; then
        git clone --depth 1 "$repo_url" "$src_dir"
    else
        if ! git clone --depth 1 --branch "$OFFRAM_VERSION" "$repo_url" "$src_dir"; then
            git clone "$repo_url" "$src_dir"
            (cd "$src_dir" && git checkout "$OFFRAM_VERSION")
        fi
    fi

    install_prefix="$(dirname "$OFFRAM_INSTALL_DIR")"
    printf 'Building offram from source...\n'
    (
        cd "$src_dir"
        make clean
        make offram
        make install PREFIX="$install_prefix" BINDIR="$OFFRAM_INSTALL_DIR"
    )
}

if [ "$FROM_SOURCE" -eq 0 ]; then
    if try_release_install; then
        exit 0
    fi
    printf 'Release binary unavailable; falling back to source build...\n' >&2
fi

install_from_source
