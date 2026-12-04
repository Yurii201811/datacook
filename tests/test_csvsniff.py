"""Tests for pure-Python CSV dialect sniffing (`datacook.engine.csvsniff`)."""

import codecs
from typing import TYPE_CHECKING

from datacook.engine.csvsniff import CsvDetection, detect_csv, detect_encoding


if TYPE_CHECKING:
    import pathlib


def test_detect_encoding_variants() -> None:
    assert detect_encoding(b"") is None
    assert detect_encoding("a,b\nMünchen,1\n".encode()) is None
    assert detect_encoding(codecs.BOM_UTF8 + b"a,b\n1,2\n") == "utf-8-sig"
    assert detect_encoding("a,b\n1,2\n".encode("utf-16")) == "utf-16"
    assert detect_encoding("a,b\n1,2\n".encode("utf-32")) == "utf-32"
    # cp1252 printable punctuation in 0x80..0x9F (€ = 0x80)
    assert detect_encoding("Preis;10 €\n".encode("cp1252")) == "cp1252"
    # plain Latin-1 umlauts without 0x80..0x9F bytes
    assert detect_encoding("Stadt;München\n".encode("iso-8859-1")) == "iso-8859-1"


def test_detect_encoding_handles_truncated_utf8_prefix() -> None:
    raw = ("a," + "ä" * 50).encode("utf-8")
    # Drop the final continuation byte of a 2-byte UTF-8 sequence
    assert detect_encoding(raw[:-1]) is None


def test_detect_standard_utf8_csv_keeps_defaults(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "plain.csv"
    path.write_text("store_id,city,opened\n1,Kiel,1995\n2,Munich,2016\n", encoding="utf-8")
    assert detect_csv(path) == CsvDetection()


def test_detect_german_erp_csv(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "erp.csv"
    path.write_bytes(
        "# Exported from ERP\n"
        "Produkt;Menge;Preis;Umsatz\n"
        "Äpfel;10;1,99;1.234,50\n"
        "Öl;3;12,50;2.500,00\n".encode("cp1252")
    )
    detected = detect_csv(path)
    assert detected.encoding == "iso-8859-1"
    assert detected.sep == ";"
    assert detected.decimal == ","
    assert detected.thousands == "."
    assert detected.header == "infer"
    assert detected.comment == "#"


def test_detect_hash_in_header_is_not_comment(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "hash_header.csv"
    path.write_text("#id,name,val\n1,a,10\n2,b,20\n", encoding="utf-8")
    detected = detect_csv(path)
    assert detected.comment is None
    assert detected.sep == ","
    assert detected.header == "infer"


def test_detect_tsv_and_pipe(tmp_path: pathlib.Path) -> None:
    tsv = tmp_path / "items.tsv"
    tsv.write_text("a\tb\tc\n1\t2\t3\n4\t5\t6\n", encoding="utf-8")
    assert detect_csv(tsv).sep == "\t"

    pipe = tmp_path / "items.txt"
    pipe.write_text("a|b|c\n1|2|3\n4|5|6\n", encoding="utf-8")
    assert detect_csv(pipe).sep == "|"


def test_detect_headerless_numeric_csv(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "numbers.csv"
    path.write_text("1,2.5,10\n3,4.5,20\n5,6.5,30\n", encoding="utf-8")
    detected = detect_csv(path)
    assert detected.header is None
    assert detected.sep == ","
    assert detected.decimal == "."


def test_detect_missing_or_empty_file(tmp_path: pathlib.Path) -> None:
    assert detect_csv(tmp_path / "does_not_exist.csv") == CsvDetection()
    empty = tmp_path / "empty.csv"
    empty.write_bytes(b"")
    assert detect_csv(empty) == CsvDetection()
