"""Verse reference detection.

A book name plus chapter:verse is a citation. A long tail after a citation is
treated as a scripture reading and is not shown to listeners. Uncertain text
is left alone.
"""

from __future__ import annotations

from dataclasses import dataclass
import re


BOOKS: list[tuple[tuple[str, ...], str, str, bool]] = [
    (("Genesis", "Kejadian"), "Genesis", "Kejadian", False),
    (("Exodus", "Keluaran"), "Exodus", "Keluaran", False),
    (("Leviticus", "Imamat"), "Leviticus", "Imamat", False),
    (("Numbers", "Bilangan"), "Numbers", "Bilangan", False),
    (("Deuteronomy", "Ulangan"), "Deuteronomy", "Ulangan", False),
    (("Joshua", "Yosua"), "Joshua", "Yosua", False),
    (("Judges", "Hakim-hakim"), "Judges", "Hakim-hakim", False),
    (("Ruth", "Rut"), "Ruth", "Rut", False),
    (("Samuel",), "Samuel", "Samuel", True),
    (("Kings", "Raja-raja"), "Kings", "Raja-raja", True),
    (("Chronicles", "Tawarikh"), "Chronicles", "Tawarikh", True),
    (("Ezra",), "Ezra", "Ezra", False),
    (("Nehemiah", "Nehemia"), "Nehemiah", "Nehemia", False),
    (("Esther", "Ester"), "Esther", "Ester", False),
    (("Job", "Ayub"), "Job", "Ayub", False),
    (("Psalms", "Psalm", "Mazmur"), "Psalms", "Mazmur", False),
    (("Proverbs", "Amsal"), "Proverbs", "Amsal", False),
    (("Ecclesiastes", "Pengkhotbah"), "Ecclesiastes", "Pengkhotbah", False),
    (("Song of Solomon", "Song of Songs", "Kidung Agung"), "Song of Songs", "Kidung Agung", False),
    (("Isaiah", "Yesaya"), "Isaiah", "Yesaya", False),
    (("Jeremiah", "Yeremia"), "Jeremiah", "Yeremia", False),
    (("Lamentations", "Ratapan"), "Lamentations", "Ratapan", False),
    (("Ezekiel", "Yehezkiel"), "Ezekiel", "Yehezkiel", False),
    (("Daniel",), "Daniel", "Daniel", False),
    (("Hosea",), "Hosea", "Hosea", False),
    (("Joel", "Yoel"), "Joel", "Yoel", False),
    (("Amos",), "Amos", "Amos", False),
    (("Obadiah", "Obaja"), "Obadiah", "Obaja", False),
    (("Jonah", "Yunus"), "Jonah", "Yunus", False),
    (("Micah", "Mikha"), "Micah", "Mikha", False),
    (("Nahum",), "Nahum", "Nahum", False),
    (("Habakkuk", "Habakuk"), "Habakkuk", "Habakuk", False),
    (("Zephaniah", "Zefanya"), "Zephaniah", "Zefanya", False),
    (("Haggai", "Hagai"), "Haggai", "Hagai", False),
    (("Zechariah", "Zakharia"), "Zechariah", "Zakharia", False),
    (("Malachi", "Maleakhi"), "Malachi", "Maleakhi", False),
    (("Matthew", "Matius"), "Matthew", "Matius", False),
    (("Mark", "Markus"), "Mark", "Markus", False),
    (("Luke", "Lukas"), "Luke", "Lukas", False),
    (("John", "Yohanes"), "John", "Yohanes", True),
    (("Acts", "Kisah Para Rasul"), "Acts", "Kisah Para Rasul", False),
    (("Romans", "Roma"), "Romans", "Roma", False),
    (("Corinthians", "Korintus"), "Corinthians", "Korintus", True),
    (("Galatians", "Galatia"), "Galatians", "Galatia", False),
    (("Ephesians", "Efesus"), "Ephesians", "Efesus", False),
    (("Philippians", "Filipi"), "Philippians", "Filipi", False),
    (("Colossians", "Kolose"), "Colossians", "Kolose", False),
    (("Thessalonians", "Tesalonika"), "Thessalonians", "Tesalonika", True),
    (("Timothy", "Timotius"), "Timothy", "Timotius", True),
    (("Titus",), "Titus", "Titus", False),
    (("Philemon", "Filemon"), "Philemon", "Filemon", False),
    (("Hebrews", "Ibrani"), "Hebrews", "Ibrani", False),
    (("James", "Yakobus"), "James", "Yakobus", False),
    (("Peter", "Petrus"), "Peter", "Petrus", True),
    (("Jude", "Yudas"), "Jude", "Yudas", False),
    (("Revelation", "Wahyu"), "Revelation", "Wahyu", False),
]

# USFM book codes, as bible.com and other Bible sites use them. A numbered book
# maps its number to a code; plain John is JHN, "1 John" is 1JN.
USFM = {
    "Genesis": "GEN", "Exodus": "EXO", "Leviticus": "LEV", "Numbers": "NUM", "Deuteronomy": "DEU",
    "Joshua": "JOS", "Judges": "JDG", "Ruth": "RUT", "Ezra": "EZR", "Nehemiah": "NEH", "Esther": "EST",
    "Job": "JOB", "Psalms": "PSA", "Proverbs": "PRO", "Ecclesiastes": "ECC", "Song of Songs": "SNG",
    "Isaiah": "ISA", "Jeremiah": "JER", "Lamentations": "LAM", "Ezekiel": "EZK", "Daniel": "DAN",
    "Hosea": "HOS", "Joel": "JOL", "Amos": "AMO", "Obadiah": "OBA", "Jonah": "JON", "Micah": "MIC",
    "Nahum": "NAM", "Habakkuk": "HAB", "Zephaniah": "ZEP", "Haggai": "HAG", "Zechariah": "ZEC",
    "Malachi": "MAL", "Matthew": "MAT", "Mark": "MRK", "Luke": "LUK", "John": "JHN", "Acts": "ACT",
    "Romans": "ROM", "Galatians": "GAL", "Ephesians": "EPH", "Philippians": "PHP", "Colossians": "COL",
    "Titus": "TIT", "Philemon": "PHM", "Hebrews": "HEB", "James": "JAS", "Jude": "JUD", "Revelation": "REV",
}
NUMBERED_USFM = {
    "Samuel": {1: "1SA", 2: "2SA"}, "Kings": {1: "1KI", 2: "2KI"}, "Chronicles": {1: "1CH", 2: "2CH"},
    "John": {1: "1JN", 2: "2JN", 3: "3JN"}, "Corinthians": {1: "1CO", 2: "2CO"},
    "Thessalonians": {1: "1TH", 2: "2TH"}, "Timothy": {1: "1TI", 2: "2TI"}, "Peter": {1: "1PE", 2: "2PE"},
}
NEW_TESTAMENT_FROM = "Matthew"

PREFIX_WORDS = {
    "first": 1,
    "second": 2,
    "third": 3,
    "pertama": 1,
    "kedua": 2,
    "ketiga": 3,
}

COMMENTARY_RE = re.compile(
    r"\b(saudara(?:-saudara)?|jemaat|hari ini|mari kita|let us|i want to|today we|brothers and sisters)\b",
    re.IGNORECASE,
)

LONG_READING_WORDS = 20


def _aliases() -> list[tuple[str, str, str, bool]]:
    rows: list[tuple[str, str, str, bool]] = []
    for names, display_en, display_id, numbered in BOOKS:
        for name in names:
            rows.append((name, display_en, display_id, numbered))
    rows.sort(key=lambda row: len(row[0]), reverse=True)
    return rows


_ALIAS_ROWS = _aliases()
_BOOK_PATTERN = "|".join(re.escape(name) for name, *_rest in _ALIAS_ROWS)
_BOOK_INDEX = {name.casefold(): (display_en, display_id, numbered) for name, display_en, display_id, numbered in _ALIAS_ROWS}
_NEW_TESTAMENT = {display_en for _names, display_en, _id, _n in BOOKS[[row[1] for row in BOOKS].index(NEW_TESTAMENT_FROM):]}
# Written "John 3:16" or "Yohanes 3.16", and spoken "John chapter 3 verse 16" or
# "Yohanes pasal 3 ayat 16". A range is "16-18", "16 sampai 18", or "16 to 18".
_CITATION_RE = re.compile(
    rf"(?<![\w])(?:(?P<prefix>[1-3]|[Ii]{{1,3}}|{'|'.join(PREFIX_WORDS)})\s+)?(?P<book>{_BOOK_PATTERN})\s+"
    r"(?:(?:pasal|bab|chapter)\s+)?(?P<chapter>\d{1,3})"
    r"(?:\s*[:：]\s*|\.(?=\d)|,?\s+(?:ayat|verses?|ay\.)\s+)"
    r"(?P<verse>\d{1,3})"
    r"(?:(?:\s*[-–—]\s*|\s+(?:sampai dengan|sampai|hingga|to|through|thru)\s+)(?P<verse_end>\d{1,3}))?",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Citation:
    display_en: str
    display_id: str
    start: int
    end: int
    usfm: str | None = None
    chapter: int = 0
    verse: int = 0
    verse_end: int | None = None
    new_testament: bool = False

    def bible(self) -> dict | None:
        """Where a Bible page can open this passage. None when the book is unclear."""
        if not self.usfm:
            return None
        return {
            "usfm": self.usfm,
            "chapter": self.chapter,
            "verse": self.verse,
            "verse_end": self.verse_end,
            "nt": self.new_testament,
            "en": self.display_en,
            "id": self.display_id,
        }

    def format(self, language: str) -> str:
        return self.display_en if language == "en" else self.display_id


def find_citations(text: str) -> list[Citation]:
    found: list[Citation] = []
    for match in _CITATION_RE.finditer(text):
        book_name = match.group("book")
        display_en, display_id, numbered = _BOOK_INDEX[book_name.casefold()]
        book_en = display_en
        prefix = _prefix_number(match.group("prefix"))
        if prefix and not numbered:
            continue
        if prefix:
            usfm = NUMBERED_USFM.get(book_en, {}).get(prefix)
        else:
            usfm = USFM.get(book_en)
        if prefix:
            display_en = f"{prefix} {display_en}"
            display_id = f"{prefix} {display_id}"
        verse_end = int(match.group("verse_end")) if match.group("verse_end") else None
        verse = int(match.group("verse"))
        verse_text = f"{verse}-{verse_end}" if verse_end and verse_end != verse else str(verse)
        chapter = int(match.group("chapter"))
        found.append(
            Citation(
                display_en=f"{display_en} {chapter}:{verse_text}",
                display_id=f"{display_id} {chapter}:{verse_text}",
                start=match.start(),
                end=match.end(),
                usfm=usfm,
                chapter=chapter,
                verse=verse,
                verse_end=verse_end if verse_end and verse_end > verse else None,
                new_testament=book_en in _NEW_TESTAMENT,
            )
        )
    return found


def primary_citation(text: str) -> Citation | None:
    citations = find_citations(text)
    return citations[0] if citations else None


def is_long_reading(text: str, citation: Citation) -> bool:
    tail_words = re.findall(r"\w+", text[citation.end :], flags=re.UNICODE)
    return len(tail_words) >= LONG_READING_WORDS


def looks_like_commentary(text: str) -> bool:
    return COMMENTARY_RE.search(text) is not None


def reading_status(
    citation: Citation | None,
    speaker_language: str,
    caption_language: str | None = None,
) -> tuple[str, str, str | None, str | None]:
    """Listener original, listener translation, reference_en, reference_id."""
    from app.translator import target_language

    reference_en = citation.display_en if citation else None
    reference_id = citation.display_id if citation else None
    english = f"{reference_en} — Scripture is being read" if reference_en else "Scripture is being read"
    indonesian = f"{reference_id} — Firman sedang dibacakan" if reference_id else "Firman sedang dibacakan"
    if speaker_language == "en":
        return english, indonesian, reference_en, reference_id
    if speaker_language == "id":
        return indonesian, english, reference_en, reference_id
    heard = " · ".join(part for part in (english, indonesian) if part)
    translation = english if target_language(speaker_language, caption_language) == "en" else indonesian
    return heard, translation, reference_en, reference_id


def _prefix_number(raw: str | None) -> int | None:
    if not raw:
        return None
    if raw.isdigit():
        return int(raw)
    roman = {"i": 1, "ii": 2, "iii": 3}
    if raw.casefold() in roman:
        return roman[raw.casefold()]
    return PREFIX_WORDS.get(raw.casefold())
