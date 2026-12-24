"""Checks that written Turkish is rewritten the way it is spoken."""

import pytest

from turkish_tts.engine import sentence_source
from turkish_tts.text import normalize


@pytest.mark.parametrize(
    "written, spoken",
    [
        ("101", "yüz bir"),
        ("1.001.000", "bir milyon bin"),
        ("12.345.678.901", "on iki milyar üç yüz kırk beş milyon altı yüz yetmiş sekiz bin dokuz yüz bir"),
    ],
)
def test_whole_numbers(written, spoken):
    """Whole numbers are spelled out, with or without thousands separators."""
    assert normalize(written) == spoken


@pytest.mark.parametrize(
    "written, spoken",
    [
        ("3,05", "üç virgül sıfır beş"),
        ("1.250,75", "bin iki yüz elli virgül yetmiş beş"),
        ("Python 3.10", "Python üç nokta on"),
        ("192.168.1.1", "yüz doksan iki nokta yüz altmış sekiz nokta bir nokta bir"),
        ("Sürüm 3.10.200", "Sürüm üç nokta on nokta iki yüz"),
    ],
)
def test_decimals(written, spoken):
    """A decimal comma is read as virgül and any other dot between digits as nokta."""
    assert normalize(written) == spoken


@pytest.mark.parametrize(
    "written, spoken",
    [
        ("Hava -5 derece.", "Hava eksi beş derece."),
        ("10-15 gün", "on-on beş gün"),
    ],
)
def test_minus_is_read_only_as_a_sign(written, spoken):
    """A leading minus is spoken, while a hyphen between two parts stays a hyphen."""
    assert normalize(written) == spoken


@pytest.mark.parametrize(
    "written, spoken",
    [
        ("0532 123 45 67", "sıfır beş yüz otuz iki yüz yirmi üç kırk beş altmış yedi"),
        ("12345678901", "bir iki üç dört beş altı yedi sekiz dokuz sıfır bir"),
    ],
)
def test_identifiers_keep_every_digit(written, spoken):
    """Leading zeros are spoken and identifiers too long to be a quantity are read digit by digit."""
    assert normalize(written) == spoken


@pytest.mark.parametrize(
    "written, spoken",
    [
        ("10kg un", "on kg un"),
        ("A4 kağıdı", "A dört kağıdı"),
    ],
)
def test_digits_are_separated_from_letters(written, spoken):
    """A number glued to a letter becomes a word of its own."""
    assert normalize(written) == spoken


@pytest.mark.parametrize(
    "written, spoken",
    [
        ("5’e", "beşe"),
        ("4'e", "dörde"),
        ("2026'dakiler", "iki bin yirmi altıdakiler"),
        ("4'üncü", "dördüncü"),
        ("2'inci", "ikinci"),
    ],
)
def test_suffixes_join_the_spoken_number(written, spoken):
    """A suffix after an apostrophe is attached to the spelled-out number."""
    assert normalize(written) == spoken


@pytest.mark.parametrize("text", ["Merhaba, nasılsınız?", "TLS ve CTL ayarları"])
def test_text_without_numbers_is_unchanged(text):
    """Text that is already spoken Turkish passes through untouched."""
    assert normalize(text) == text


@pytest.mark.parametrize(
    "written, spoken",
    [
        ("-₺250,00", "eksi iki yüz elli lira"),
        ("0,75 TL", "yetmiş beş kuruş"),
        ("0,00 TL", "sıfır lira"),
        ("1250.50 TL", "bin iki yüz elli lira elli kuruş"),
        ("42,1567 TL", "kırk iki virgül bin beş yüz altmış yedi lira"),
        ("$1,5 milyar", "bir virgül beş milyar dolar"),
    ],
)
def test_amounts(written, spoken):
    """Money is read as whole units followed by their subunit."""
    assert normalize(written) == spoken


@pytest.mark.parametrize(
    "written, spoken",
    [
        ("100 TL'dekiler", "yüz liradakiler"),
        ("1,50 TL'dir", "bir lira elli kuruştur"),
        ("1,50 TL'nin", "bir lira elli kuruşun"),
        ("1,50 TL'niz", "bir lira elli kuruşunuz"),
    ],
)
def test_currency_suffixes_follow_the_spoken_name(written, spoken):
    """A suffix written for the short form is re-spelled for the currency's spoken name."""
    assert normalize(written) == spoken


@pytest.mark.parametrize(
    "written, spoken",
    [
        ("% 20", "yüzde yirmi"),
        ("%-2", "yüzde eksi iki"),
    ],
)
def test_percentages(written, spoken):
    """The percent sign is spoken before its number."""
    assert normalize(written) == spoken


@pytest.mark.parametrize(
    "written, spoken",
    [
        ("01/05/2026", "bir Mayıs iki bin yirmi altı"),
        ("24.12.2026'dır", "yirmi dört Aralık iki bin yirmi altıdır"),
    ],
)
def test_dates(written, spoken):
    """A valid day, month and year is read with the month's name."""
    assert normalize(written) == spoken


@pytest.mark.parametrize(
    "written, spoken",
    [
        ("09:05", "dokuz sıfır beş"),
        ("14:00'da", "on dörtte"),
        ("saat 9.30", "saat dokuz otuz"),
        ("10.00-24.00 arası", "on-yirmi dört arası"),
    ],
)
def test_times(written, spoken):
    """Clock times are read as hour and minute, with either separator."""
    assert normalize(written) == spoken


@pytest.mark.parametrize(
    "written, spoken",
    [
        ("40. yıl", "kırkıncı yıl"),
        ("1.250. müşterimiz", "bin iki yüz ellinci müşterimiz"),
        ("Kadıköy 3. Noterliği", "Kadıköy üçüncü Noterliği"),
        ("2. Dünya Savaşı", "ikinci Dünya Savaşı"),
    ],
)
def test_ordinals(written, spoken):
    """A number with a dot is an ordinal before a lowercase word or a noun that is usually numbered."""
    assert normalize(written) == spoken


@pytest.mark.parametrize(
    "written, spoken",
    [
        ("Masa numaranız 12. Afiyet olsun.", "Masa numaranız on iki. Afiyet olsun."),
    ],
)
def test_number_ending_a_sentence_is_not_an_ordinal(written, spoken):
    """A dot that closes a sentence keeps the number cardinal."""
    assert normalize(written) == spoken


@pytest.mark.parametrize(
    "written, spoken",
    [
        ("Prof.Dr.Ahmet Yılmaz", "Profesör Doktor Ahmet Yılmaz"),
        ("30 sn. bekleyin", "otuz saniye bekleyin"),
        ("Kuzey A.Ş.'nin", "Kuzey A Şenin"),
    ],
)
def test_abbreviations(written, spoken):
    """Common short forms are spelled out and lose their dot."""
    assert normalize(written) == spoken


@pytest.mark.parametrize(
    "written, spoken",
    [
        ("Kalem, defter vb.", "Kalem, defter ve benzeri."),
        ("Kalem vb. Ayrıca defter.", "Kalem ve benzeri. Ayrıca defter."),
    ],
)
def test_sentence_ending_dots_survive(written, spoken):
    """A dot that also closes the sentence is kept."""
    assert normalize(written) == spoken


@pytest.mark.parametrize(
    "text, sentences",
    [
        (
            "Siparişiniz bu sabah yola çıktı, kurye yarın kapınızda olacak, lütfen evde olun.",
            ["Siparişiniz bu sabah yola çıktı, kurye yarın kapınızda olacak, lütfen evde olun."],
        ),
        (
            "Yarınki toplantıya bölüm başkanı Prof. Dr. Ahmet Yılmaz da katılacak.",
            ["Yarınki toplantıya bölüm başkanı Profesör Doktor Ahmet Yılmaz da katılacak."],
        ),
        (
            "Randevunuz yarın sabah Kadıköy şubemizde 3. katta olacak.",
            ["Randevunuz yarın sabah Kadıköy şubemizde üçüncü katta olacak."],
        ),
        (
            "Pencere kenarındaki masa numaranız 12. Afiyet olsun, iyi eğlenceler dileriz.",
            ["Pencere kenarındaki masa numaranız on iki.", "Afiyet olsun, iyi eğlenceler dileriz."],
        ),
    ],
)
def test_sentences_are_split_only_where_they_end(text, sentences):
    """The model receives whole sentences with their numbers already spelled out."""
    assert list(sentence_source(text)) == sentences
