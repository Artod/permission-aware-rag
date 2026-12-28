"""Custom Presidio recognizers for the formats that the built-in recognizers miss.

Decision: each recognizer is anchored on a shape or a label (`SIN`, `Date of birth`,
`Direct deposit:`), so policy amounts, ticket ids and ordinary dates are never flagged.
Known gaps: lower-case or type-free street names in prose, UK-style and 7-digit phone numbers,
passport and licence numbers.
"""

from __future__ import annotations

import re

from presidio_analyzer import EntityRecognizer, Pattern, PatternRecognizer

EMAIL_ADDRESS = "EMAIL_ADDRESS"
PHONE_NUMBER = "PHONE_NUMBER"
STREET_ADDRESS = "STREET_ADDRESS"
GOVERNMENT_ID = "GOVERNMENT_ID"
BANK_DETAILS = "BANK_DETAILS"
DATE_OF_BIRTH = "DATE_OF_BIRTH"

# Case-sensitive, because street and place names are capitalised; no DOTALL, so a match crosses
# a line break only where a pattern says `\n`.
FLAGS = re.MULTILINE

# North American shape only. The phone library rejects the made-up numbers people test with
# (555-123-4567, 123-456-7890), so the shape alone counts here.
NANP_PHONE = r"(?<![\w+-])(?:\+?1[ .-]?)?(?:\(\d{3}\)|\d{3})[ .-]?\d{3}[ .-]\d{4}(?![\w-])"

# Street lines: English "number name type", French "number type name", Spanish "type name number".
UPPER = r"[A-ZÀ-Þ]"
NAME_WORD = rf"(?:(?:de|du|des|la|le|les) |[dl]')*(?:{UPPER}[\w'.-]*|\d+(?:st|nd|rd|th))"
STREET_NAME = rf"{NAME_WORD}(?: {NAME_WORD}){{0,4}}"
ENGLISH_TYPE = (
    r"(?:Street|St\.?|Avenue|Ave\.?|Road|Rd\.?|Boulevard|Blvd\.?|Drive|Lane|Way|Crescent"
    r"|Court|Ct\.?|Place|Pl\.?|Terrace|Ter\.?|Circle|Cir\.?|Highway|Hwy\.?|Parkway|Pkwy\.?"
    r"|Square|Sq\.?|Trail)"
)
DIRECTION = r"(?: (?:N|S|E|W|NE|NW|SE|SW|North|South|East|West|Ouest|Est)(?!\w)\.?)?"
HOUSE_NUMBER = r"\b\d{1,6}[A-Za-z]?"
FRENCH_TYPE = r"(?i:rue|avenue|boulevard|boul\.|chemin|place|route|rang|côte|allée)"
ENGLISH_STREET = rf"{HOUSE_NUMBER} {STREET_NAME} {ENGLISH_TYPE}(?!\w){DIRECTION}"
FRENCH_STREET = rf"{HOUSE_NUMBER},? {FRENCH_TYPE} {STREET_NAME}"
SPANISH_STREET = rf"\b(?:Calle|Avenida|Carrera) {STREET_NAME} \d{{1,6}}\b"
PO_BOX = r"\b(?:P\.? ?O\.?|Post Office) Box \d{1,6}\b(?:, (?:Station|Stn\.?|Succursale) \w+)?"

UNIT = r"(?:,? (?i:apt|apartment|suite|unit|app|appartement|bureau|#)\.? ?[\w-]+)"
PLACE = rf"{UPPER}[\w'.-]*(?: {UPPER}[\w'.-]*)*"
POSTAL_CODE = r"(?:[A-Z]\d[A-Z] ?\d[A-Z]\d|\d{5}(?:-\d{4})?)"
LOCALITY = rf"(?:(?:, *|\n){PLACE}(?:, {PLACE})?,? (?:\({PLACE}\) +)?{POSTAL_CODE})"
STREET = rf"(?:{ENGLISH_STREET}|{FRENCH_STREET}|{SPANISH_STREET}|{PO_BOX}){UNIT}?{LOCALITY}?"

# Labels: a line label needs its colon, so prose such as "send your home address to HR" is kept.
# A bare "Address:" counts too, but not "Email address:" or "IP address:".
ADDRESS_LABEL = (
    r"(?i:\b(?:home|mailing|residential|personal|postal) address|(?<!mail |\bIP )\baddress"
    r"|\badresse) *:"
)
DEPOSIT_LABEL = r"(?i:\bdirect deposit|\bbank(?:ing)? details|\bbank account|\bdépôt direct) *:"
BANK_KEYWORD = r"(?i:\b(?:routing|transit|institution|account|acct)(?: number| no\.?| #)?)"
SIN_LABEL = (
    r"(?:\bS\.?I\.?N\b\.?(?: ?#| number| no\.?)?|\bNAS\b|(?i:\bsocial insurance (?:number|no\.?)))"
)
SSN_LABEL = r"(?:\bSSN\b|(?i:\bsocial security (?:number|no\.?)))"
BIRTH_LABEL = (
    r"(?i:\bdate of birth|\bbirth ?date|\bbirthday|\bD\.?O\.?B\b\.?|\bborn(?: on)?(?: the)?"
    r"|\bdate de naissance|\bnée? le)"
)
REST_OF_LINE = r"[^\s:](?:[^\n]*\S)?"

MONTH = (
    r"(?i:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?"
    r"|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?|janvier|février|mars|avril"
    r"|mai|juin|juillet|août|septembre|octobre|novembre|décembre)\.?"
)
DAY = r"\d{1,2}(?:st|nd|rd|th)?"
DATE = (
    rf"(?:\d{{4}}-\d{{2}}-\d{{2}}|\d{{1,2}}[/.-]\d{{1,2}}[/.-]\d{{2,4}}"
    rf"|{MONTH} {DAY},? \d{{4}}|{DAY} (?:of )?{MONTH},? \d{{4}})"
)


def custom_recognizers() -> list[EntityRecognizer]:
    """Emails, phone shapes, street addresses, labelled ids, bank details and dates of birth."""
    return [
        _recognizer(EMAIL_ADDRESS, r"\b[\w.%+-]+@[\w-]+(?:\.[\w-]+)+\b"),
        _recognizer(PHONE_NUMBER, NANP_PHONE),
        _recognizer(STREET_ADDRESS, STREET, _after(ADDRESS_LABEL, REST_OF_LINE)),
        _recognizer(
            GOVERNMENT_ID,
            _after(SIN_LABEL, r"\d{3}[- .]?[\dXx*]{3}[- .]?[\dXx*]{3}\b"),
            _after(SSN_LABEL, r"\d{3}[- .]?\d{2}[- .]?\d{4}\b"),
        ),
        _recognizer(
            BANK_DETAILS,
            _after(DEPOSIT_LABEL, REST_OF_LINE),
            _after(BANK_KEYWORD, r"\**\d[\d -]{1,20}\d\b"),
        ),
        _recognizer(DATE_OF_BIRTH, _after(BIRTH_LABEL, DATE)),
    ]


def _after(label: str, value: str) -> str:
    """Match only the value; the label stays readable, so the reader knows what was hidden.

    Between label and value: a colon, or "is", "was", "est", and at most one line break.
    Presidio compiles patterns with the `regex` package, which allows this variable-width
    look-behind (the standard `re` module does not).
    """
    return rf"(?<={label}(?: *:| (?:is|was|est))? *\n? *){value}"


def _recognizer(entity: str, *regexes: str) -> PatternRecognizer:
    """Every pattern is anchored on a shape or a label, so a match is trusted without context."""
    patterns = [
        Pattern(f"{entity.lower()}_{number}", regex, score=0.85)
        for number, regex in enumerate(regexes, start=1)
    ]
    return PatternRecognizer(
        supported_entity=entity, name=entity.lower(), patterns=patterns, global_regex_flags=FLAGS
    )
