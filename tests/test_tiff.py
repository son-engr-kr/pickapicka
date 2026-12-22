"""The reader of a TIFF's directories, which most RAW files are underneath.

    uv run pytest tests/test_tiff.py
"""
from __future__ import annotations

import struct

import pytest
import rawfile

from pickapicka import tiff
from pickapicka.tiff import Tiff

NUMBERS = {
    1: [0, 7, 255], 3: [1, 500, 65535], 4: [70000, 2 ** 32 - 1], 5: [0.5, 1234.25], 6: [-3, 4, 5, 6, 7],
    7: [9, 8], 8: [-32768, 12, 32767], 9: [-70000, 70000], 10: [-0.25, 3.5], 11: [0.5, -2.0], 12: [0.1, 1e9],
}


@pytest.mark.parametrize("order", ["<", ">"])
def test_every_kind_of_number_is_read_in_either_byte_order(order) -> None:
    buf = rawfile.tiff({100 + kind: (kind, values) for kind, values in NUMBERS.items()}, order)
    t = Tiff(buf)
    first = t.first()
    assert t.order == order and tiff.is_tiff(buf)
    for kind, values in NUMBERS.items():
        entry = first[100 + kind]
        assert (entry.type, entry.count) == (kind, len(values))
        assert t.numbers(entry) == pytest.approx(values)


def test_a_value_of_four_bytes_lies_in_the_tag_itself() -> None:
    buf = rawfile.tiff({1: (3, [11, 22]), 2: (3, [11, 22, 33])})
    first = Tiff(buf).first()
    assert first[1].at == 8 + 2 + 8                      # the first tag's own field
    assert first[2].at >= 8 + 2 + 12 * 2 + 4             # behind the directory
    assert Tiff(buf).raw(first[2]) == struct.pack("<3H", 11, 22, 33)


def test_directories_under_a_directory_are_followed() -> None:
    buf = rawfile.tiff({tiff.SUB_IFDS: (4, [{5: (3, [1])}, {5: (3, [2])}]), 9: (13, {5: (3, [3])})})
    t = Tiff(buf)
    assert [t.numbers(d[5]) for d in t.subs(t.first())] == [(1,), (2,)]
    assert [t.numbers(d[5]) for d in t.subs(t.first(), 9)] == [(3,)]
    assert t.subs(t.first(), 77) == []


def test_offsets_count_from_the_structures_own_start() -> None:
    """A maker note, and the TIFF inside a RAF, lie anywhere in the file."""
    inside = rawfile.tiff({7: (4, [1, 2, 3])}, ">")
    t = Tiff(b"x" * 37 + inside + b"y" * 5, 37)
    assert t.numbers(t.first()[7]) == (1, 2, 3)


def test_what_a_broken_file_points_at_is_left_out() -> None:
    buf = rawfile.tiff({1: (4, [1, 2, 3, 4]), 2: (3, [5])})
    assert set(Tiff(buf).first()) == {1, 2}
    assert set(Tiff(buf[:-4]).first()) == {2}, "a value that runs past the end"
    assert Tiff(buf[:20]).first() == {} and Tiff(b"II*\0").first() == {}
    unknown = bytearray(buf)
    struct.pack_into("<H", unknown, 8 + 2 + 2, 99)
    assert set(Tiff(bytes(unknown)).first()) == {2}, "a type TIFF does not have"
    assert Tiff(buf).ifd(-5) == {} and Tiff(buf).ifd(10 ** 6) == {}
    crowded = b"II*\0" + struct.pack("<IH", 8, 60000) + b"\0" * 800000
    assert Tiff(crowded).first() == {}


def test_a_rational_over_nothing_is_nothing() -> None:
    buf = b"II*\0" + struct.pack("<IH", 8, 1) + struct.pack("<HHII", 3, 5, 1, 26) + b"\0" * 4 + struct.pack("<II", 5, 0)
    assert Tiff(buf).numbers(Tiff(buf).first()[3]) == (0.0,)


def test_what_counts_as_a_tiff() -> None:
    for magic in (b"II*\0", b"MM\0*", b"IIU\0", b"IIRO", b"IIRS", b"MMOR"):
        assert tiff.is_tiff(magic + b"\0" * 20)
    for other in (b"\xff\xd8\xff\xe1", b"FUJI", b"\0\0\0\x18", b""):
        assert not tiff.is_tiff(other + b"\0" * 20 if other else other)


def test_a_file_is_read_without_being_changed(tmp_path) -> None:
    path = tmp_path / "a.tif"
    path.write_bytes(rawfile.tiff({1: (3, [42])}))
    with tiff.opened(path) as buf:
        t = Tiff(buf)
        assert t.numbers(t.first()[1]) == (42,)
        with pytest.raises(TypeError):
            buf[0] = 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
