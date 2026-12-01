import json
import urllib.request
import pymupdf as fitz
from pathlib import Path
from jsonschema import validate

BASE_DIR = Path(__file__).parent
RESUME_DIR = BASE_DIR.parent / "Task 1" / "resumes"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)

MODEL = "llama3.2:latest"  # ollama list-la irukkura model name replace pannunga

schema = json.loads(
    (BASE_DIR / "resume_schema.json").read_text(encoding="utf-8")
)

system_prompt = (
    BASE_DIR / "prompt_v1.txt"
).read_text(encoding="utf-8")


def extract_text(pdf_path):
    document = fitz.open(pdf_path)
    text = ""

    for page in document:
        text += page.get_text() + "\n"

    document.close()
    return text.strip()


def extract_resume(resume_text):
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": resume_text}
        ],
        "format": schema,
        "stream": False,
        "options": {
            "temperature": 0
        }
    }

    request = urllib.request.Request(
        "http://localhost:11434/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}
    )

    with urllib.request.urlopen(request) as response:
        result = json.loads(response.read().decode("utf-8"))

    return json.loads(result["message"]["content"])


resume_files = sorted(RESUME_DIR.glob("*.pdf"))

for resume_path in resume_files:
    resume_text = extract_text(resume_path)
    result = extract_resume(resume_text)

    validate(instance=result, schema=schema)

    output_path = OUTPUT_DIR / f"{resume_path.stem}.json"

    output_path.write_text(
        json.dumps(result, indent=4),
        encoding="utf-8"
    )

    print(f"Processed: {resume_path.name}")