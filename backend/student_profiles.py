"""Safe parsing of student identity metadata from labelled PDF filenames."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass


_REGISTRATION_PATTERN = re.compile(
    r"^(?P<name>.+?)(?:\s+-\s+|\s+|_+)"
    r"(?P<registration>[A-Za-z0-9][A-Za-z0-9-]{0,39})$"
)
_CONTROL_CHARACTER_PATTERN = re.compile(r"[\x00-\x1f\x7f]")


class StudentFilenameError(ValueError):
    """Raised when a filename cannot be mapped to one unambiguous student."""


@dataclass(frozen=True, slots=True)
class StudentIdentity:
    student_name: str
    registration_number: str
    source_filename: str

    @property
    def normalized_registration_number(self) -> str:
        return self.registration_number.upper()


def parse_student_filename(filename: str) -> StudentIdentity:
    """Extract ``Student Name`` and the final registration token from a PDF name.

    Accepted examples include ``Aisha Student 10001.pdf`` and
    ``Bilal Student - REG-2048.pdf``. Directory components, control characters,
    non-PDF extensions, and registration tokens without a digit are rejected.
    """

    if not isinstance(filename, str):
        raise StudentFilenameError("Each student upload must have a filename.")
    normalized = unicodedata.normalize("NFKC", filename).strip()
    if (
        not normalized
        or "/" in normalized
        or "\\" in normalized
        or _CONTROL_CHARACTER_PATTERN.search(normalized)
    ):
        raise StudentFilenameError("Student PDF filenames must not contain paths or controls.")
    if not normalized.lower().endswith(".pdf"):
        raise StudentFilenameError("Each student filename must end in .pdf.")

    stem = normalized[:-4].strip()
    match = _REGISTRATION_PATTERN.fullmatch(stem)
    if match is None:
        raise StudentFilenameError(
            "Use the format 'Student Name REGISTRATION.pdf'; the registration must contain a digit."
        )

    student_name = re.sub(r"\s+", " ", match.group("name")).strip(" _-")
    registration = match.group("registration").upper()
    if (
        len(student_name) < 2
        or len(student_name) > 160
        or not any(character.isalpha() for character in student_name)
        or not any(character.isdigit() for character in registration)
    ):
        raise StudentFilenameError(
            "The filename must contain a student name followed by a registration number."
        )

    return StudentIdentity(
        student_name=student_name,
        registration_number=registration,
        source_filename=normalized,
    )
