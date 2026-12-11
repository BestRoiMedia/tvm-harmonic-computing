# Binary Calculator (Pure Raw-Binary macOS ARM64 Desktop App)

A native macOS Apple Silicon (`arm64`) AppKit desktop calculator written **straight up in raw binary** — every single byte of the Mach-O executable (Mach-O headers, load commands, ARM64 machine code for the calculator engine and AppKit GUI, UTF-8/ASCII strings, IEEE-754 constants, GOT chained fixups, `__DATA`, and `__LINKEDIT`) is stored literally as raw `'0'` and `'1'` bits in `bits/*.bits`.

No C, C++, Swift, Objective-C, compiler, assembler, or linker is used anywhere in the build pipeline.

---

## Project Structure

```text
binary-calculator/
├── bits/
│   ├── 01_macho_headers.bits     # 16,384 B  (0x0000..0x3FFF)  Mach-O 64-bit header + 17 load commands
│   ├── 02_calc_engine.bits       #  4,096 B  (0x4000..0x4FFF)  ARM64 calculator engine (calc_init, calc_press)
│   ├── 03_gui_app.bits           #  8,192 B  (0x5000..0x6FFF)  ARM64 AppKit GUI (_main, ObjC IMPs)
│   ├── 04_rodata.bits            #  4,096 B  (0x7000..0x7FFF)  Read-only C-strings, doubles, button table
│   └── 05_got_data_linkedit.bits # 33,080 B  (0x8000..0x10137) __DATA_CONST/__got, __DATA, __LINKEDIT fixups
├── spec/
│   └── layout.md                 # Single source of truth for virtual memory map, GOT, and ABI
├── pack_bits.py                  # Strict bit-to-byte packer (strips # comments & whitespace, packs 8 bits -> 1 byte)
└── BinaryCalculator.app/         # Packed & ad-hoc codesigned macOS application bundle
```

---

## Pure-Binary Architecture

- **Mach-O 64-bit ARM64 PIE Executable (`01_macho_headers.bits` + `05_got_data_linkedit.bits`)**:
  - 16KB (`0x4000`) page-aligned segments: `__PAGEZERO`, `__TEXT` (`__text` + `__const`), `__DATA_CONST` (`__got`), `__DATA` (`__data`), and `__LINKEDIT`.
  - Dynamic linkage against `libSystem.B.dylib`, `libobjc.A.dylib`, `Foundation`, and `AppKit` using `LC_DYLD_CHAINED_FIXUPS` (`DYLD_CHAINED_PTR_64_OFFSET`) binding 10 GOT slots starting at `0x100008000`.
  - Entry point via `LC_MAIN` (`entryoff = 0x5000` -> `0x100005000`).
- **ARM64 Calculator Engine (`02_calc_engine.bits`)**:
  - Self-contained IEEE-754 double-precision arithmetic and ASCII formatting (`calc_init` at `0x100004000`, `calc_press` at `0x100004100`), state & display buffer in `__DATA` (`0x10000C000..0x10000C3FF`).
  - Supports digits `0`–`9`, `.`, `C`, `±`, `%`, `⌫`, `+`, `-`, `×`, `÷`, `=`, chained operations, and division-by-zero `"Error"` handling.
- **ARM64 AppKit GUI (`03_gui_app.bits` + `04_rodata.bits`)**:
  - Dynamically registers an Objective-C `CalcHandler : NSObject` class at runtime via `objc_allocateClassPair` / `class_addMethod` / `objc_registerClassPair` and drives AppKit (`NSApplication`, `NSWindow`, `NSTextField`, `NSButton`, `NSColor`, `NSFont`) directly via `objc_msgSend`.
  - Dark-mode 320×460 desktop window with recessed display card and 4×5 color-coded button grid.

---

## Build & Run

Pack the raw binary `.bits` files into `BinaryCalculator.app` and apply the ad-hoc arm64 code signature required by Apple Silicon macOS:

```bash
python3 /Users/mitch/binary-calculator/pack_bits.py
```

Launch the native desktop app:

```bash
open /Users/mitch/binary-calculator/BinaryCalculator.app
```

Inspect the packed Mach-O binary:

```bash
file BinaryCalculator.app/Contents/MacOS/BinaryCalculator
otool -hv BinaryCalculator.app/Contents/MacOS/BinaryCalculator
otool -l BinaryCalculator.app/Contents/MacOS/BinaryCalculator
dyld_info -fixups BinaryCalculator.app/Contents/MacOS/BinaryCalculator
otool -tV BinaryCalculator.app/Contents/MacOS/BinaryCalculator
codesign -dv BinaryCalculator.app
```
