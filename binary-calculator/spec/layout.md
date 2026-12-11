# BinaryCalculator — Pure-Binary ARM64 Mach-O Memory & ABI Specification

This document is the single source of truth for the exact binary layout, virtual addresses, fixed file sizes, GOT imports, `__DATA` partitions, and calling conventions of `BinaryCalculator.app` on macOS 26.6 (Apple Silicon `arm64`, 16KB page size `0x4000`).

---

## 1. Bit-to-Byte Packing Convention (`pack_bits.py`)

- Every byte of the pre-signature Mach-O executable is stored literally as 8 ASCII `'0'`/`'1'` characters across the 5 files in `bits/` (concatenated in lexicographical order `01` through `05`).
- `pack_bits.py` strips `# ...` comments to end-of-line and all whitespace, verifies every remaining character is strictly `'0'` or `'1'`, verifies each file's exact byte count, and packs each 8-bit group **MSB-first** (`int(bits[i:i+8], 2)`) into one byte.
- **ARM64 Little-Endian Instruction Order**: A 32-bit ARM64 instruction word `0xW3W2W1W0` (bytes `W0, W1, W2, W3`) MUST be written in little-endian byte order:
  - Example: `stp x29, x30, [sp, #-16]!` = `0xA9BF7BFD` -> bytes `FD 7B BF A9` -> `11111101 01111011 10111111 10101001`.
  - Example: `nop` = `0xD503201F` -> bytes `1F 20 03 D5` -> `00011111 00100000 00000011 11010101`.
  - Recommended unused code padding in `02_calc_engine.bits` and `03_gui_app.bits`: `nop` (`00011111 00100000 00000011 11010101`) or `00000000` (after `ret`). `nop` disassembles cleanly in `otool -tV`.

---

## 2. Exact File Concatenation & Virtual Memory Map

Base `__TEXT` virtual address: `0x0000000100000000` (PIE executable; all code references MUST be PC-relative via `ADRP` / `ADR` / `B` / `BL`).

| Order | File | Owner | File Offset | Virtual Address | Exact Size (Bytes) | Exact Size (Bits) | Segment / Section |
|---:|---|---|---:|---:|---:|---:|---|
| 1 | `bits/01_macho_headers.bits` | `macho-arch` | `0x0000`..`0x3FFF` | `0x100000000`..`0x100003FFF` | **16,384** (`0x4000`) | 131,072 | `__TEXT` (Mach-O header + 17 load commands + zero pad) |
| 2 | `bits/02_calc_engine.bits` | `calc-engine` | `0x4000`..`0x4FFF` | `0x100004000`..`0x100004FFF` | **4,096** (`0x1000`) | 32,768 | `__TEXT,__text` (part 1: calc engine) |
| 3 | `bits/03_gui_app.bits` | `gui-coder` | `0x5000`..`0x6FFF` | `0x100005000`..`0x100006FFF` | **8,192** (`0x2000`) | 65,536 | `__TEXT,__text` (part 2: `_main` + AppKit GUI) |
| 4 | `bits/04_rodata.bits` | `gui-coder` | `0x7000`..`0x7FFF` | `0x100007000`..`0x100007FFF` | **4,096** (`0x1000`) | 32,768 | `__TEXT,__const` (C-strings & constant tables) |
| 5 | `bits/05_got_data_linkedit.bits` | `macho-arch` | `0x8000`..`0x10137` | `0x100008000`..`0x100010137` | **33,080** (`0x8138`) | 264,640 | `__DATA_CONST,__got` + `__DATA,__data` + `__LINKEDIT` |

**Total pre-codesign executable size**: **65,848 bytes (`0x10138`)** = **526,784 bits**.
(`codesign -f -s -` subsequently appends `LC_CODE_SIGNATURE` and code signature data to `__LINKEDIT`.)

### Segment Summary

| Seg # | Segment | `vmaddr` | `vmsize` | `fileoff` | `filesize` | Prot (init/max) | Flags |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0 | `__PAGEZERO` | `0x0000000000000000` | `0x100000000` | `0` | `0` | `0 / 0` (---) | `0x0` |
| 1 | `__TEXT` | `0x0000000100000000` | `0x8000` | `0x0000` | `0x8000` | `5 / 5` (R-X) | `0x0` |
| 2 | `__DATA_CONST` | `0x0000000100008000` | `0x4000` | `0x8000` | `0x4000` | `3 / 3` (RW-) | `0x10` (`SG_READ_ONLY`) |
| 3 | `__DATA` | `0x000000010000C000` | `0x4000` | `0xC000` | `0x4000` | `3 / 3` (RW-) | `0x0` |
| 4 | `__LINKEDIT` | `0x0000000100010000` | `0x4000` | `0x10000` | `0x0138` (312) | `1 / 1` (R--) | `0x0` |

### Sections

- `(__TEXT,__text)`: `addr = 0x100004000`, `size = 0x3000`, `offset = 0x4000`, `align = 2^2 (4)`, `flags = 0x80000400`
- `(__TEXT,__const)`: `addr = 0x100007000`, `size = 0x1000`, `offset = 0x7000`, `align = 2^3 (8)`, `flags = 0x00000000`
- `(__DATA_CONST,__got)`: `addr = 0x100008000`, `size = 0x0050` (80 bytes = 10 slots), `offset = 0x8000`, `align = 2^3 (8)`, `flags = 0x00000000`
- `(__DATA,__data)`: `addr = 0x10000C000`, `size = 0x4000`, `offset = 0xC000`, `align = 2^3 (8)`, `flags = 0x00000000`

---

## 3. Fixed Code Entry Points

| Function | File | File Offset | Virtual Address | Max Budget | Signature / Notes |
|---|---|---:|---:|---:|---|
| `calc_init` | `02_calc_engine.bits` | `0x4000` | `0x100004000` | `0x0100` (256 B / 64 insns) | `void calc_init(void)` — initializes calc state in `__DATA` and sets display string to `"0\0"` |
| `calc_press` | `02_calc_engine.bits` | `0x4100` | `0x100004100` | `0x0F00` (3,840 B / 960 insns) | `const char *calc_press(int64_t tag)` — `x0 = tag`, returns `x0 = pointer to null-terminated ASCII display string in __DATA` |
| `_main` | `03_gui_app.bits` | `0x5000` | `0x100005000` | `0x2000` (8,192 B / 2,048 insns) | `LC_MAIN` `entryoff = 0x5000`. `int main(int argc, char **argv)` |

> **Note for `calc-engine`**: If `calc_init` ever needs helper routines, it may `b` / `bl` into code above `0x4100` (or keep all helpers cleanly inside `0x4100..0x4FFF` after `calc_press`), as long as `calc_init` entry is strictly at `0x4000` and `calc_press` entry is strictly at `0x4100`.

---

## 4. Linked Dylibs & `__DATA_CONST,__got` Import Table

All GOT slots reside in a single 4KB ARM64 page (`0x100008000`) and are bound at load time via `LC_DYLD_CHAINED_FIXUPS` (`DYLD_CHAINED_PTR_64_OFFSET`, format `6`, verified on macOS 26.6 arm64).

### Linked Dylibs (`LC_LOAD_DYLIB`, 1-based `lib_ordinal`)

| Ordinal | Install Name |
|---:|---|
| 1 | `/usr/lib/libSystem.B.dylib` |
| 2 | `/usr/lib/libobjc.A.dylib` |
| 3 | `/System/Library/Frameworks/Foundation.framework/Versions/C/Foundation` |
| 4 | `/System/Library/Frameworks/AppKit.framework/Versions/C/AppKit` |

### GOT Slots (`0x100008000` .. `0x10000804F`)

| Slot # | Symbol | Lib Ordinal | Virtual Address | Offset from `0x100008000` | Usage |
|---:|---|---:|---:|---:|---|
| 0 | `_objc_getClass` | 2 (`libobjc`) | `0x100008000` | `+0x00` (`#0`) | `Class objc_getClass(const char *name)` |
| 1 | `_sel_registerName` | 2 (`libobjc`) | `0x100008008` | `+0x08` (`#8`) | `SEL sel_registerName(const char *str)` |
| 2 | `_objc_msgSend` | 2 (`libobjc`) | `0x100008010` | `+0x10` (`#16`) | `id objc_msgSend(id self, SEL _cmd, ...)` |
| 3 | `_objc_allocateClassPair` | 2 (`libobjc`) | `0x100008018` | `+0x18` (`#24`) | `Class objc_allocateClassPair(Class super, const char *name, size_t extra)` |
| 4 | `_class_addMethod` | 2 (`libobjc`) | `0x100008020` | `+0x20` (`#32`) | `BOOL class_addMethod(Class cls, SEL name, IMP imp, const char *types)` |
| 5 | `_objc_registerClassPair` | 2 (`libobjc`) | `0x100008028` | `+0x28` (`#40`) | `void objc_registerClassPair(Class cls)` |
| 6 | `_objc_autoreleasePoolPush` | 2 (`libobjc`) | `0x100008030` | `+0x30` (`#48`) | `void *objc_autoreleasePoolPush(void)` |
| 7 | `_objc_autoreleasePoolPop` | 2 (`libobjc`) | `0x100008038` | `+0x38` (`#56`) | `void objc_autoreleasePoolPop(void *pool)` |
| 8 | `_exit` | 1 (`libSystem`) | `0x100008040` | `+0x40` (`#64`) | `void exit(int status)` |
| 9 | `_NSApp` | 4 (`AppKit`) | `0x100008048` | `+0x48` (`#72`) | Global pointer address to `NSApp` (binds AppKit directly; `objc_getClass("NSApplication")` verified non-NULL) |

**Calling a GOT function from ARM64 code** (example calling `_objc_msgSend` from page `0x100005000`):
```
adrp x16, #3            ; 0x100005000 -> 0x100008000 (delta = +3 4KB pages)
ldr  x16, [x16, #0x10]  ; load _objc_msgSend function pointer from 0x100008010
blr  x16                ; call _objc_msgSend
```
> **IMPORTANT**: Check your current PC's 4KB page (`PC & ~0xFFF`) when computing `ADRP` page deltas! Code in `0x5000..0x5FFF` is on page `0x5000`, whereas code in `0x6000..0x6FFF` is on page `0x6000` (so its `ADRP` delta to `0x8000` is `+2`, not `+3`!).

### Quick `ADRP` 4KB-Page Delta Reference

| Current Code 4KB Page | To `0x100007000` (`__const`) | To `0x100008000` (`__got`) | To `0x10000C000` (`__data`) |
|---|---:|---:|---:|
| `0x100004000` (`02_calc_engine.bits`) | `+3` pages | `+4` pages | `+8` pages |
| `0x100005000` (`03_gui_app.bits` low 4KB) | `+2` pages | `+3` pages | `+7` pages |
| `0x100006000` (`03_gui_app.bits` high 4KB) | `+1` page | `+2` pages | `+6` pages |

---

## 5. `__DATA,__data` Read-Write Memory Partition (`0x10000C000` .. `0x10000FFFF`)

All bytes in `__DATA,__data` are zero-initialized at startup (`0x00`). Both partitions live within the same 4KB ARM64 page (`0x10000C000`), reachable with a single `ADRP` + 12-bit offset.

| Address Range | Offset from `0x10000C000` | Size | Owner | Purpose |
|---|---:|---:|---|---|
| `0x10000C000` .. `0x10000C3FF` | `+0x000` .. `+0x3FF` | 1,024 B | `calc-engine` | Calculator engine state (accumulator, current value, pending op, flags, ASCII display buffer) |
| `0x10000C400` .. `0x10000C7FF` | `+0x400` .. `+0x7FF` | 1,024 B | `gui-coder` | GUI globals (`NSApp`, `NSWindow*`, `NSTextField* displayField`, `CalcHandler*`, cached selectors/classes) |
| `0x10000C800` .. `0x10000FFFF` | `+0x800` .. `+0x3FFF` | 14,336 B | Reserved | Zero-initialized spare RAM |

---

## 6. Calculator Engine Interface & Button Tag ABI

Agreed contract between `calc-engine` and `gui-coder`:

- **Calling convention**: Standard Apple ARM64 AAPCS64
  - `sp` MUST be 16-byte aligned at every `BL` / `BLR` call.
  - Callee preserves `x19`–`x29`, `x30` (LR), and `d8`–`d15`.
  - Caller may clobber `x0`–`x18`, `d0`–`d7`, `d16`–`d31`.
- **`calc_init()`** at `0x100004000`:
  - Arguments: none. Return: void.
  - Initializes all calculator state in `0x10000C000..0x10000C3FF` and writes `"0\0"` to the display buffer.
- **`calc_press(int64_t tag)`** at `0x100004100`:
  - Argument: `x0` = button tag integer (`0..19`).
  - Return: `x0` = `const char*` pointing to a persistent, null-terminated ASCII display string inside `0x10000C000..0x10000C3FF`.

### Button Tag Table

| Tag (`x0`) | Button | Action |
|---:|---|---|
| `0`..`9` | `0`..`9` | Digit input |
| `10` | `.` | Decimal point |
| `11` | `C` | Clear all / reset to `"0"` |
| `12` | `±` | Negate current value |
| `13` | `%` | Percent (divide current value by 100) |
| `14` | `⌫` | Backspace last digit |
| `15` | `+` | Add |
| `16` | `-` | Subtract |
| `17` | `×` | Multiply |
| `18` | `÷` | Divide |
| `19` | `=` | Evaluate pending operation |

---

## 7. ARM64 Objective-C / AppKit ABI Reminders (for `gui-coder`)

- `NSRect` (`CGRect`) = `{ double x, double y, double w, double h }` is an HFA of 4 `double`s -> passed directly in `d0, d1, d2, d3` (NOT on the stack!).
- `CGFloat` = `double` on arm64 -> passed in `d0..d7` (e.g., `colorWithSRGBRed:green:blue:alpha:` takes `d0, d1, d2, d3`; `systemFontOfSize:weight:` takes `d0, d1`).
- `objc_msgSend` on arm64 handles struct returns (`NSRect`, etc.) directly — there is NO `objc_msgSend_stret` on arm64.
- `SEL` is passed in `x1`, receiver (`self`) in `x0`, integer/pointer arguments in `x2..x7`, floating-point arguments in `d0..d7`.
- `NSString *` from C-string: `objc_msgSend(NSStringClass, @selector(stringWithUTF8String:), cstr_ptr)` (`x0=NSString`, `x1=sel`, `x2=cstr_ptr`).
- Dynamic ObjC IMP `buttonPressed:(id)sender` has signature `(id self /*x0*/, SEL _cmd /*x1*/, id sender /*x2*/)` and type encoding `"v@:@"`.
- Delegate method `applicationShouldTerminateAfterLastWindowClosed:(id)sender` has signature `(id self /*x0*/, SEL _cmd /*x1*/, id sender /*x2*/) -> BOOL /*w0=1*/` and type encoding `"B@:@"` (or `"c@:@"`).
