#!/usr/bin/env python3
"""
Strict pure-binary bit-to-byte packer for BinaryCalculator.app.

Reads bits/01_macho_headers.bits .. bits/05_got_data_linkedit.bits in order,
strips '# ...' comments and whitespace, verifies every remaining character is
strictly '0' or '1', packs 8 bits (MSB-first) -> 1 byte, writes the Mach-O
executable into BinaryCalculator.app/Contents/MacOS/BinaryCalculator, creates
Info.plist, sets executable permissions, and applies an ad-hoc arm64 code
signature via `codesign -f -s -`.

Contains NO compiler, assembler, linker, or code-generation logic.
"""

import os
import stat
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BITS_DIR = ROOT / "bits"
APP_DIR = ROOT / "BinaryCalculator.app"
CONTENTS_DIR = APP_DIR / "Contents"
MACOS_DIR = CONTENTS_DIR / "MacOS"
EXEC_PATH = MACOS_DIR / "BinaryCalculator"
PLIST_PATH = CONTENTS_DIR / "Info.plist"

EXPECTED_FILES = [
    ("01_macho_headers.bits", 16384),
    ("02_calc_engine.bits", 4096),
    ("03_gui_app.bits", 8192),
    ("04_rodata.bits", 4096),
    ("05_got_data_linkedit.bits", 33080),
]

INFO_PLIST = """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleDevelopmentRegion</key>
    <string>en</string>
    <key>CFBundleExecutable</key>
    <string>BinaryCalculator</string>
    <key>CFBundleIdentifier</key>
    <string>com.binary.calculator</string>
    <key>CFBundleInfoDictionaryVersion</key>
    <string>6.0</string>
    <key>CFBundleName</key>
    <string>Binary Calculator</string>
    <key>CFBundleDisplayName</key>
    <string>Binary Calculator</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>1.0</string>
    <key>CFBundleVersion</key>
    <string>1</string>
    <key>LSMinimumSystemVersion</key>
    <string>14.0</string>
    <key>NSHighResolutionCapable</key>
    <true/>
    <key>NSPrincipalClass</key>
    <string>NSApplication</string>
</dict>
</plist>
"""


def parse_bits_file(path: Path, expected_bytes: int) -> bytes:
    if not path.is_file():
        raise FileNotFoundError(f"Missing required bits file: {path}")

    bit_chunks = []
    with path.open("r", encoding="utf-8") as f:
        for lineno, raw_line in enumerate(f, start=1):
            code = raw_line.split("#", 1)[0]
            cleaned = "".join(code.split())
            if not cleaned:
                continue
            bad = set(cleaned) - {"0", "1"}
            if bad:
                raise ValueError(
                    f"{path.name}:{lineno}: non-binary character(s) {sorted(bad)!r}"
                )
            bit_chunks.append(cleaned)

    bits = "".join(bit_chunks)
    if len(bits) % 8 != 0:
        raise ValueError(
            f"{path.name}: bit count {len(bits)} is not a multiple of 8"
        )

    actual_bytes = len(bits) // 8
    if actual_bytes != expected_bytes:
        raise ValueError(
            f"{path.name}: expected exactly {expected_bytes} bytes "
            f"({expected_bytes * 8} bits), got {actual_bytes} bytes ({len(bits)} bits)"
        )

    out = bytearray(actual_bytes)
    for i in range(actual_bytes):
        out[i] = int(bits[i * 8 : (i + 1) * 8], 2)
    return bytes(out)


def main() -> int:
    packed_parts = []
    total_bytes = 0

    for filename, expected_bytes in EXPECTED_FILES:
        path = BITS_DIR / filename
        data = parse_bits_file(path, expected_bytes)
        packed_parts.append(data)
        total_bytes += len(data)
        print(f"  [OK] {filename:<28} {len(data):>6} bytes ({len(data) * 8:>7} bits)")

    binary = b"".join(packed_parts)

    MACOS_DIR.mkdir(parents=True, exist_ok=True)
    PLIST_PATH.write_text(INFO_PLIST, encoding="utf-8")
    EXEC_PATH.write_bytes(binary)

    # chmod +x
    mode = EXEC_PATH.stat().st_mode
    EXEC_PATH.chmod(mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    print(f"Wrote {total_bytes} raw bytes -> {EXEC_PATH}")

    # Ad-hoc code signature required by Apple Silicon macOS
    res = subprocess.run(
        ["codesign", "-f", "-s", "-", str(APP_DIR)],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        print("codesign failed:", res.stderr, file=sys.stderr)
        return res.returncode

    print(f"Signed {APP_DIR} (ad-hoc arm64)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
