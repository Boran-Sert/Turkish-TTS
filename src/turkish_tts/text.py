"""Rewrites Turkish text so that numbers and abbreviations are spelled the way they are spoken."""

import re
from typing import Optional

ONES = ["", "bir", "iki", "üç", "dört", "beş", "altı", "yedi", "sekiz", "dokuz"]
TENS = ["", "on", "yirmi", "otuz", "kırk", "elli", "altmış", "yetmiş", "seksen", "doksan"]
SCALES = ["", "bin", "milyon", "milyar", "trilyon"]
LONGEST_PLAIN_NUMBER = 9

MONTHS = [
    "Ocak", "Şubat", "Mart", "Nisan", "Mayıs", "Haziran",
    "Temmuz", "Ağustos", "Eylül", "Ekim", "Kasım", "Aralık",
]

CURRENCIES = {
    "TL": ("lira", "kuruş"),
    "TRY": ("lira", "kuruş"),
    "₺": ("lira", "kuruş"),
    "USD": ("dolar", "sent"),
    "$": ("dolar", "sent"),
    "EUR": ("avro", "sent"),
    "€": ("avro", "sent"),
    "GBP": ("sterlin", "peni"),
    "£": ("sterlin", "peni"),
}

ABBREVIATIONS = {
    "Prof": "Profesör",
    "Doç": "Doçent",
    "Dr": "Doktor",
    "Yrd": "Yardımcı",
    "Öğr": "Öğretim",
    "Gör": "Görevlisi",
    "Arş": "Araştırma",
    "Uzm": "Uzman",
    "Op": "Operatör",
    "Av": "Avukat",
    "Müh": "Mühendis",
    "Sn": "Sayın",
    "Mah": "Mahallesi",
    "Cad": "Caddesi",
    "Sok": "Sokak",
    "Sk": "Sokak",
    "Blv": "Bulvarı",
    "Apt": "Apartmanı",
    "No": "No",
    "Tel": "Telefon",
    "San": "Sanayi",
    "Tic": "Ticaret",
    "Ltd": "Limited",
    "Şti": "Şirketi",
    "A.Ş": "A Şe",
    "T.C": "te ce",
    "vb": "ve benzeri",
    "vs": "vesaire",
    "örn": "örneğin",
    "Örn": "Örneğin",
    "bkz": "bakınız",
    "Bkz": "Bakınız",
    "yy": "yüzyıl",
    "dk": "dakika",
    "sn": "saniye",
}

NUMBERED_NOUNS = "|".join([
    r"Kat\b", r"Yıl\b", "Yüzyıl", "Cadde", "Sokak", "Sokağ", "Blok", "Etap", "Kısım", "Levent",
    "Organize Sanayi", "Bölge Müdür", "Noter", "Asliye", "Sulh", "Ağır Ceza", "İcra",
    "(?:İş|Aile|Tüketici|İdare|Vergi) Mahkeme", "(?:Hukuk|Ceza) Daire", "Dünya Savaş", "Lig",
    "Köprü", "Ordu", "Dönem", "Cumhurbaşkan", "Ulusal", "Uluslararası", "Geleneksel", "Olağan",
])

HARMONY = {"a": "aı", "ı": "aı", "o": "au", "u": "au", "e": "ei", "i": "ei", "ö": "eü", "ü": "eü"}

LOWER = "a-zçğıöşü"
SPACE = r"[^\S\n]"
SUFFIX = rf"(?:['’]([{LOWER}]+))?"
GROUPED = r"(?<![\d.])\d{1,3}(?:\.\d{3}){1,4}(?!\.?\d)"
WHOLE = rf"(?:{GROUPED}|\d+)"

GLUED = re.compile(r"(?<=[^\W\d_])(?=\d)|(?<=\d)(?=[^\W\d_]|[₺$€£])")
ABBREVIATION = re.compile(rf"(?<!\w)({'|'.join(map(re.escape, ABBREVIATIONS))})\.{SUFFIX}(\s*)")
SYMBOL_FIRST = re.compile(
    rf"([₺$€£]){SPACE}*({WHOLE}(?:[.,]\d+)?(?:{SPACE}+(?:{'|'.join(SCALES[1:])})(?!\w))?)"
)
DATE = re.compile(r"(?<![\d.])(0?[1-9]|[12]\d|3[01])([./-])(0?[1-9]|1[0-2])\2(\d{4})(?!\d)")
MONEY = re.compile(
    rf"(?:(?<![\d.,])({WHOLE})[.,](\d{{1,2}}){SPACE}*|(?<!\w))"
    rf"({'|'.join(map(re.escape, CURRENCIES))})(?!\w){SUFFIX}"
)
PERCENT = re.compile(rf"%{SPACE}*(?=-?\d)")
TIME = re.compile(
    r"(?<![\d.,:])(?:([01]?\d|2[0-4]):|([01]\d|2[0-3]|24(?=\.00)|(?<=aat )\d)\.)([0-5]\d)(?![\d:]|[.,]\d)"
)
ORDINAL = re.compile(rf"(?<!\d)({WHOLE})\.(?:{SPACE}*(?=[{LOWER}])|{SPACE}+(?={NUMBERED_NOUNS}))")
DOT_BETWEEN_DIGITS = re.compile(rf"({GROUPED})|(?<=\d)\.(?=\d)")
NUMBER = re.compile(rf"((?<![\w.,])-)?({WHOLE})(?:,(\d+))?{SUFFIX}")


def _spell(digits: str) -> str:
    """Spells out a run of digits, reading identifiers too long to be a quantity one by one."""
    if "." not in digits and len(digits) > LONGEST_PLAIN_NUMBER:
        return " ".join(ONES[int(digit)] or "sıfır" for digit in digits)

    digits = digits.replace(".", "")
    value = digits.lstrip("0")
    words = ["sıfır"] * (len(digits) - len(value))
    for scale in reversed(range(len(SCALES))):
        group = int(value or 0) // 1000**scale % 1000
        if not group:
            continue
        if group >= 200:
            words.append(ONES[group // 100])
        if group >= 100:
            words.append("yüz")
        if (group, SCALES[scale]) != (1, "bin"):
            words += [TENS[group // 10 % 10], ONES[group % 10]]
        words.append(SCALES[scale])
    return " ".join(filter(None, words))


def _harmonize(word: str, suffix: str) -> str:
    """Re-spells the vowels of a suffix to follow the last vowel of the word."""
    vowel = [letter for letter in word if letter in HARMONY][-1]
    spelled = ""
    for letter in suffix:
        if letter in HARMONY:
            if not spelled.endswith("k"):
                open_vowel, close_vowel = HARMONY[vowel]
                letter = open_vowel if letter in "ae" else close_vowel
            vowel = letter
        spelled += letter
    return spelled


def _attach(word: str, suffix: Optional[str]) -> str:
    """Joins a suffix to a word, applying Turkish consonant changes and vowel harmony."""
    if not suffix:
        return word

    ends_in_vowel = word[-1] in HARMONY
    ordinal = re.match(r"[ıiuü]?(nc.*)", suffix)
    if ordinal:
        suffix = ordinal[1] if ends_in_vowel else "i" + ordinal[1]
    elif not ends_in_vowel:
        suffix = re.sub(r"^(?=[mn][ıiuü]z)", "i", suffix)
        suffix = re.sub(r"^(?:y|[ns](?=[aeıiuü](?!z)))", "", suffix)

    if word.endswith("dört") and suffix.startswith(tuple(HARMONY)):
        word = word[:-1] + "d"
    if suffix.startswith(("d", "t")):
        suffix = ("t" if word[-1] in "fstkçşhp" else "d") + suffix[1:]
    return word + _harmonize(word, suffix)


def _abbreviation(match: re.Match) -> str:
    """Spells out an abbreviation, keeping its dot only where it also ends the sentence."""
    short, suffix, gap = match.groups()
    rest = match.string[match.end():]
    ends_sentence = not suffix and (not rest or (short[0].islower() and rest[0].isupper()))
    if not gap and rest[:1].isalnum():
        gap = " "
    return _attach(ABBREVIATIONS[short], suffix) + ("." if ends_sentence else "") + gap


def _date(match: re.Match) -> str:
    """Names the month of a numeric date."""
    day, _, month, year = match.groups()
    return f"{int(day)} {MONTHS[int(month) - 1]} {year}"


def _money(match: re.Match) -> str:
    """Names a currency, turning a decimal fraction into its subunit."""
    whole, fraction, currency, suffix = match.groups()
    unit, subunit = CURRENCIES[currency]
    if whole is None:
        return _attach(unit, suffix)

    cents = int(fraction.ljust(2, "0"))
    parts = [f"{whole} {unit}"] if whole != "0" or not cents else []
    if cents:
        parts.append(f"{cents} {subunit}")
    return _attach(" ".join(parts), suffix)


def _time(match: re.Match) -> str:
    """Separates hour and minute, dropping a zero minute."""
    hour = (match[1] or match[2]).lstrip("0") or "00"
    return hour if match[3] == "00" else f"{hour} {match[3]}"


def _number(match: re.Match) -> str:
    """Spells out one number with its sign, fraction and suffix."""
    sign, whole, fraction, suffix = match.groups()
    words = ("eksi " if sign else "") + _spell(whole)
    if fraction:
        words += " virgül " + _spell(fraction)
    return _attach(words, suffix)


def normalize(text: str) -> str:
    """Returns the text with numbers and abbreviations spelled out."""
    text = GLUED.sub(" ", text)
    text = ABBREVIATION.sub(_abbreviation, text)
    text = SYMBOL_FIRST.sub(r"\2 \1", text)
    text = DATE.sub(_date, text)
    text = MONEY.sub(_money, text)
    text = PERCENT.sub("yüzde ", text)
    text = TIME.sub(_time, text)
    text = ORDINAL.sub(r"\1'inci ", text)
    text = DOT_BETWEEN_DIGITS.sub(lambda match: match[1] or " nokta ", text)
    return NUMBER.sub(_number, text)
