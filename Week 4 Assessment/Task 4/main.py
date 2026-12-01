
import os
import json
import re
import requests
from pydantic import BaseModel, ValidationError

MODEL = "llama3.2:latest"
URL = "http://localhost:11434/api/generate"

def ask(prompt, temperature=0, top_p=0.95, json_mode=False):
    payload = {
        "model": MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": temperature, "top_p": top_p}
    }
    if json_mode:
        payload["format"] = "json"

    response = requests.post(URL, json=payload, timeout=300)
    response.raise_for_status()
    return response.json()["response"].strip()


def extract_json(text):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass
    return None


# --------------------------------------------------
# 1. Golden set: 15 tickets
# --------------------------------------------------
tickets = [
    ("I was charged twice for my subscription.", "Billing", "High"),
    ("My invoice has the wrong amount.", "Billing", "Medium"),
    ("Please refund my recent payment.", "Billing", "Medium"),
    ("My card payment keeps failing.", "Billing", "High"),
    ("I need a copy of my monthly bill.", "Billing", "Low"),
    ("The application crashes when I open it.", "Technical", "High"),
    ("The website shows a server error.", "Technical", "High"),
    ("I cannot upload my document.", "Technical", "Medium"),
    ("The app is very slow today.", "Technical", "Medium"),
    ("The download button is not working.", "Technical", "Low"),
    ("I want to change my account email.", "Account", "Medium"),
    ("Please reset my account password.", "Account", "High"),
    ("I need to update my profile name.", "Account", "Low"),
    ("My account has been locked.", "Account", "High"),
    ("How can I delete my account?", "Account", "Medium"),
]

# --------------------------------------------------
# 2. Prompt versions (saved as text files)
# --------------------------------------------------

v1 = """Classify the customer ticket.
Return category and priority.
Categories: Billing, Technical, Account.
Priorities: High, Medium, Low.
Ticket: {ticket}
Return JSON with category and priority only."""

v2 = """Role: You are a customer support ticket classifier.
Task: Classify the ticket category and priority.
Constraints:
- Category must be Billing, Technical, or Account.
- Priority must be High, Medium, or Low.
- Do not invent information.
Output format: JSON only, with keys category and priority.
Ticket: {ticket}"""

v3 = """Role: You are a customer support ticket classifier.
Task: Classify the category and priority.
Valid categories: Billing, Technical, Account.
Valid priorities: High, Medium, Low.
Return JSON only with keys category and priority.

Examples:
Ticket: I was charged twice.
{"category":"Billing","priority":"High"}

Ticket: The app crashes when opened.
{"category":"Technical","priority":"High"}

Ticket: I want to change my email.
{"category":"Account","priority":"Medium"}

Ticket: {ticket}"""

prompt_versions = {"v1": v1, "v2": v2, "v3": v3}

# Save prompt files inside Task 4 folder
base_dir = os.path.dirname(os.path.abspath(__file__))
prompt_dir = os.path.join(base_dir, "prompts")

os.makedirs(prompt_dir, exist_ok=True)

for name, prompt_text in prompt_versions.items():
    file_path = os.path.join(prompt_dir, f"{name}.txt")
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(prompt_text)

# Classification comparison
print("\n=== CLASSIFICATION ACCURACY ===")
for name, prompt_text in prompt_versions.items():
    correct = 0
    for ticket, expected_category, expected_priority in tickets:
        prompt = prompt_text.replace("{ticket}", ticket)
        result = extract_json(ask(prompt, temperature=0, json_mode=True))
        if result:
            category = result.get("category", "")
            priority = result.get("priority", "")
            if (category.strip().lower() == expected_category.lower()
                    and priority.strip().lower() == expected_priority.lower()):
                correct += 1
    print(f"{name}: {correct}/15 ({correct/15*100:.1f}%)")

# --------------------------------------------------
# 3. Chain-of-thought prompt comparison
# --------------------------------------------------
problems = [
    ("A shop has 20 apples and sells 7. How many remain?", "13"),
    ("A pen costs $3. How much do 8 pens cost?", "24"),
    ("There are 5 boxes with 6 items each. How many items?", "30"),
    ("A train travels 60 km per hour for 2 hours. Distance?", "120"),
    ("Tom has $50 and spends $18. How much is left?", "32"),
]

print("\n=== REASONING PROMPT TEST ===")
for problem, answer in problems:
    print("\nProblem:", problem)
    plain = ask("Solve this problem. Return the answer and a short explanation.\n" + problem)
    step_prompt = ask("Think step by step, then give the answer with a short explanation.\n" + problem)
    print("Without step-by-step:", plain)
    print("With step-by-step:", step_prompt)
    print("Correct answer:", answer)

# --------------------------------------------------
# 4. Creative prompt: temperature and top-p
# --------------------------------------------------
creative_prompt = "Write a short, creative 3-sentence story about a robot discovering a garden."

print("\n=== TEMPERATURE COMPARISON (5 RUNS EACH) ===")
for temp in [0, 0.7, 1.2]:
    print(f"\nTemperature: {temp}")
    for run in range(1, 6):
        print(f"Run {run}:")
        print(ask(creative_prompt, temperature=temp))

print("\n=== TOP-P COMPARISON (5 RUNS EACH) ===")
for top_p in [0.3, 0.95]:
    print(f"\nTop-p: {top_p}")
    for run in range(1, 6):
        print(f"Run {run}:")
        print(ask(creative_prompt, temperature=0.7, top_p=top_p))

# --------------------------------------------------
# 5. Resume extraction with Pydantic
# --------------------------------------------------
class ResumeInfo(BaseModel):
    name: str
    skills: list[str]
    years_experience: int

resumes = [
    "Ravi Kumar is a Python developer with 3 years of experience in Python, SQL and Flask.",
    "Anita works as a frontend developer for 2 years and knows HTML, CSS and JavaScript.",
    "John is a data analyst with 5 years of experience in Excel, SQL and Power BI.",
    "Meena has 1 year of experience in Java development and knows Java, Spring and Git.",
    "David is a machine learning engineer with 4 years of experience in Python, TensorFlow and ML.",
]

extraction_prompt = """Extract name, skills and years_experience from the resume.
Return JSON only with these keys:
name (string), skills (array of strings), years_experience (integer).
Resume: {resume}"""

print("\n=== RESUME EXTRACTION ===")
plain_invalid = 0
json_invalid = 0

for resume in resumes:
    print("\nResume:", resume)

    # Plain text extraction
    plain_result = ask(extraction_prompt.format(resume=resume), json_mode=False)
    try:
        parsed = extract_json(plain_result)
        ResumeInfo.model_validate(parsed)
        print("Plain valid:", parsed)
    except (ValidationError, TypeError, ValueError):
        plain_invalid += 1
        print("Plain invalid:", plain_result)

    # JSON mode extraction
    json_result = ask(extraction_prompt.format(resume=resume), json_mode=True)
    try:
        parsed = extract_json(json_result)
        ResumeInfo.model_validate(parsed)
        print("JSON mode valid:", parsed)
    except (ValidationError, TypeError, ValueError):
        json_invalid += 1
        print("JSON mode invalid:", json_result)

print("\nPlain invalid JSON:", plain_invalid, "/5")
print("JSON mode invalid:", json_invalid, "/5")

# --------------------------------------------------
# 6. Rewrite 3 bad prompts
# --------------------------------------------------
print("\n=== BAD PROMPT IMPROVEMENTS ===")
bad_prompts = [
    ("Bad: Tell me about this ticket.",
     "Improved: Classify this ticket as Billing, Technical or Account. "
     "Choose High, Medium or Low priority. Return JSON only."),
    ("Bad: Extract details from resume.",
     "Improved: Extract name, skills and years_experience from the resume. "
     "Return JSON with name (string), skills (string array), years_experience (integer)."),
    ("Bad: Write something about the customer.",
     "Improved: Summarize the customer issue in one sentence. "
     "Use only the information provided and do not assume missing details.")
]

for bad, improved in bad_prompts:
    print("\n" + bad)
    print(improved)