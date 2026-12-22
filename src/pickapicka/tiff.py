"""The tags of a TIFF structure, read straight from a file's bytes.

Nearly every RAW is a TIFF underneath, or holds one: ARW, NEF and DNG are TIFFs,
RW2 and ORF differ in their first four bytes, a RAF has one further in, and a
maker note is one more, with its own idea of where offsets count from. This reads
the directories and the numbers in them and nothing else, for the few tags the
app wants that neither libraw nor Pillow hands over.

A tag that points outside the file, or has a type TIFF does not have, is left
out, as if the file did not have it.
"""
from __future__ import annotations

import mmap
import struct
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, NamedTuple

MAGIC = (b"II*\x00", b"MM\x00*")
_OTHER_MAGIC = (b"IIU\x00", b"IIRO", b"IIRS", b"MMOR")     # Panasonic's and Olympus's own

SUB_IFDS, EXIF_IFD, MAKER_NOTE, ORIENTATION = 0x014A, 0x8769, 0x927C, 0x0112

# TIFF type: (struct code, bytes). Rationals are two of their code.
_TYPES = {1: ("B", 1), 2: ("c", 1), 3: ("H", 2), 4: ("I", 4), 5: ("I", 8), 6: ("b", 1), 7: ("B", 1),
          8: ("h", 2), 9: ("i", 4), 10: ("i", 8), 11: ("f", 4), 12: ("d", 8), 13: ("I", 4)}
_ENTRIES_MAX = 4096


class Entry(NamedTuple):
    type: int
    count: int
    at: int          # where its value is, in the buffer


class Tiff:
    """One TIFF structure in `buf`: offsets count from `base`, in byte order `order`."""

    def __init__(self, buf: "bytes | mmap.mmap", base: int = 0, order: str | None = None) -> None:
        self.buf, self.base = buf, base
        self.order = order or ("<" if buf[base:base + 2] == b"II" else ">")

    def first(self) -> dict[int, Entry]:
        """The first directory, where the header says it is."""
        return self.ifd(self._int(self.base + 4))

    def _int(self, at: int) -> int:
        return struct.unpack_from(self.order + "I", self.buf, at)[0] if at + 4 <= len(self.buf) else -1

    def ifd(self, offset: int) -> dict[int, Entry]:
        """The directory at `offset`; empty when there is none there."""
        at, end = self.base + offset, len(self.buf)
        if offset < 0 or at + 2 > end:
            return {}
        n = struct.unpack_from(self.order + "H", self.buf, at)[0]
        if n > _ENTRIES_MAX or at + 2 + 12 * n > end:
            return {}
        out: dict[int, Entry] = {}
        for i in range(n):
            here = at + 2 + 12 * i
            tag, typ, count = struct.unpack_from(self.order + "HHI", self.buf, here)
            if typ not in _TYPES:
                continue
            size = _TYPES[typ][1] * count
            value = here + 8 if size <= 4 else self.base + self._int(here + 8)
            if value >= 0 and value + size <= end:
                out[tag] = Entry(typ, count, value)
        return out

    def subs(self, ifd: dict[int, Entry], tag: int = SUB_IFDS) -> list[dict[int, Entry]]:
        """The directories a tag points at."""
        return [self.ifd(int(o)) for o in self.numbers(ifd[tag])] if tag in ifd else []

    def numbers(self, entry: Entry) -> tuple[float, ...]:
        """A tag's numbers. A rational over nothing is 0."""
        code, _ = _TYPES[entry.type]
        assert code != "c", "a text tag has no numbers"
        if entry.type in (5, 10):
            v = struct.unpack_from(f"{self.order}{2 * entry.count}{code}", self.buf, entry.at)
            return tuple(a / b if b else 0.0 for a, b in zip(v[::2], v[1::2]))
        return struct.unpack_from(f"{self.order}{entry.count}{code}", self.buf, entry.at)

    def raw(self, entry: Entry) -> bytes:
        return bytes(self.buf[entry.at:entry.at + _TYPES[entry.type][1] * entry.count])


@contextmanager
def opened(path: Path) -> "Iterator[mmap.mmap]":
    """A file's bytes, only the pages that are touched being read."""
    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as buf:
        yield buf


def is_tiff(buf: "bytes | mmap.mmap") -> bool:
    return bytes(buf[:4]) in MAGIC + _OTHER_MAGIC
