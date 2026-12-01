import json
import requests
from pydantic import BaseModel, ValidationError

MODEL = "llama3.2"
URL = "http://localhost:11434/api/chat"


resumes = [
    "Rahim R has 2 years of experience in machine learning. He knows Python, SQL and TensorFlow.",
    "Aarthi works as a web developer with 3 years experience. Her skills include HTML, CSS, JavaScript and React.",
    "Hema is a data analyst with 1 year of experience. He uses Excel, SQL and Power BI.",
    "Raja has 5 years of software engineering experience. She works with Java, Python and AWS.",
    "John is a fresher with 0 years of experience and skills in Python, Git and Machine Learning."
]


class ResumeInfo(BaseModel):
    name: str
    skills: list[str]
    years_experience: int


def get_response(prompt, json_mode=False):
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False
    }

    if json_mode:
        payload["format"] = "json"

    response = requests.post(URL, json=payload)
    response.raise_for_status()

    return response.json()["message"]["content"]


def validate_output(output):
    try:
        data = json.loads(output)
        ResumeInfo.model_validate(data)
        return True
    except (json.JSONDecodeError, ValidationError, TypeError):
        return False


base_prompt = """
Extract candidate details from the resume.

Return only JSON with these fields:
- name: string
- skills: list of strings
- years_experience: integer

Do not add explanations.

Resume:
"""


# Plain prompting vs JSON mode

plain_outputs = [
    get_response(base_prompt + resume)
    for resume in resumes
]

json_outputs = [
    get_response(base_prompt + resume, json_mode=True)
    for resume in resumes
]

plain_invalid = sum(not validate_output(o) for o in plain_outputs)
json_invalid = sum(not validate_output(o) for o in json_outputs)

print(f"Plain prompting: {plain_invalid}/5 invalid JSON")
print(f"JSON mode: {json_invalid}/5 invalid JSON")


# Display and validate JSON mode outputs

for output in json_outputs:
    data = json.loads(output)
    result = ResumeInfo.model_validate(data)
    print(result.model_dump())


# Four bad prompts

bad_prompts = [
    "Read this resume and find useful information.",
    "Tell me about this candidate.",
    "Extract the details from this resume.",
    "Return JSON but also explain the candidate in a paragraph."
]


# Rewritten prompts

improved_prompts = [
    "Extract name, skills, and years_experience. Return only valid JSON with name as a string, skills as a list of strings, and years_experience as an integer. No extra text.",

    "Extract the candidate's name, skills, and experience. Return only JSON with exactly these keys: name, skills, years_experience. Use correct data types. No explanation.",

    'Extract resume details and return only this JSON structure: {"name":"candidate name","skills":["skill1","skill2"],"years_experience":0}. Use actual resume values.',

    "Extract name, skills, and years_experience. Return only one valid JSON object. Do not include paragraphs, explanations, markdown, or any text outside JSON."
]


# Test bad and improved prompts

test_resume = resumes[0]

bad_outputs = [
    get_response(prompt + "\n\nResume:\n" + test_resume)
    for prompt in bad_prompts
]

improved_outputs = [
    get_response(prompt + "\n\nResume:\n" + test_resume)
    for prompt in improved_prompts
]

bad_invalid = sum(not validate_output(o) for o in bad_outputs)
improved_invalid = sum(not validate_output(o) for o in improved_outputs)

print(f"Bad prompts: {bad_invalid}/4 invalid JSON")
print(f"Improved prompts: {improved_invalid}/4 invalid JSON")