import pymupdf
import re
from pathlib import Path
from collections import Counter


def clean_text(text):
    lines = text.splitlines()

    # Remove extra spaces from each line
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in lines]

    # Remove empty lines and common resume headings
    lines = [
        line for line in lines
        if line
        and line.lower() not in ("resume", "curriculum vitae")
    ]

    # Remove page numbers
    lines = [
        line for line in lines
        if not re.fullmatch(
            r"(page\s*)?\d+(\s*of\s*\d+)?",
            line,
            flags=re.IGNORECASE
        )
    ]

    # Detect and remove repeated short header/footer lines
    line_counts = Counter(lines)

    lines = [
        line for line in lines
        if not (line_counts[line] > 1 and len(line) < 80)
    ]

    return "\n".join(lines).strip()


def read_resume(path):
    file_path = Path(path)

    if not file_path.exists():
        return None, "Error - file not found"

    try:
        if file_path.suffix.lower() == ".pdf":
            with pymupdf.open(file_path) as pdf:
                text = "\n".join(page.get_text() for page in pdf)

            if not text.strip():
                return None, "Error - no text found (scanned file)"

        elif file_path.suffix.lower() == ".txt":
            text = file_path.read_text(
                encoding="utf-8",
                errors="ignore"
            )

            if not text.strip():
                return None, "Error - empty text file"

        else:
            return None, "Error - unsupported file format"

        text = clean_text(text)

        if not text:
            return None, "Error - no readable text found"

        return text, None

    except Exception:
        return None, "Error - unable to read file"


def count_characters(text):
    return len(text)


def count_tokens(text):
    return len(text.split())


resume_folder = Path("resumes")

for file_path in sorted(resume_folder.iterdir()):
    if file_path.suffix.lower() not in (".pdf", ".txt"):
        continue

    resume_text, error = read_resume(file_path)

    if error:
        print(f"{file_path.name}: {error}")
    else:
        characters = count_characters(resume_text)
        tokens = count_tokens(resume_text)

        print(
            f"{file_path.name}: "
            f"{characters} characters, {tokens} tokens"
        )