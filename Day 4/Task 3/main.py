
import json
import urllib.request
import urllib.error

from pydantic import BaseModel, Field, ValidationError


# 1. Pydantic validation model
class ResumeData(BaseModel):
    candidate_name: str | None = None
    skills: list[str] = Field(min_length=1)
    years_of_experience: int | None = Field(default=None, ge=0, le=50)
    education: list[str] = Field(default_factory=list)
    strengths: list[str] = Field(default_factory=list)
    gaps: list[str] = Field(default_factory=list)


MODEL = "llama3.2:latest"
OLLAMA_URL = "http://localhost:11434/api/chat"
MAX_RETRIES = 3


# 2. Ollama API call
def call_llm(resume_text, feedback=None):

    prompt = f"""
Extract resume information and return JSON only.

Rules:
- Use only facts present in the resume.
- Do not invent any information.
- Extract years of experience as stated.
- Experience must be between 0 and 50.
- Skills must contain at least one skill if mentioned.
- Use null for missing single values.
- Use empty arrays for missing list values.
- Correct the previous validation error if provided.
- If experience exceeds 50 years, do not change it to 0 or 50. Return null.
- Never modify a resume value just to pass validation.

Resume:
{resume_text}

Validation feedback from previous attempt:
{feedback or "None"}
"""

    payload = {
        "model": MODEL,
        "messages": [
            {
                "role": "system",
                "content": "Extract resume information accurately. Return JSON only."
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        "format": ResumeData.model_json_schema(),
        "stream": False,
        "options": {"temperature": 0}
    }

    request = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}
    )

    with urllib.request.urlopen(request, timeout=180) as response:
        return json.loads(response.read().decode("utf-8"))


# 3. Validation with retry and feedback
def validate_resume(resume_text, retry_demo=False):

    # Empty input guard
    if not resume_text.strip():
        return {
            "status": "failure",
            "message": "Resume is empty. No extraction was performed.",
            "data": None
        }

    feedback = None

    for attempt in range(1, MAX_RETRIES + 1):

        print(f"\nAttempt {attempt}: Processing...", flush=True)

        try:
            # Controlled demo: force first attempt to fail validation
            if retry_demo and attempt == 1:
                raw_output = json.dumps({
                    "candidate_name": "Arun Kumar",
                    "skills": ["Python", "SQL", "Excel"],
                    "years_of_experience": 65,
                    "education": ["BSc Computer Science"],
                    "strengths": [],
                    "gaps": []
                })

                # This is simulated output, so token counts are unavailable.
                prompt_tokens = 0
                completion_tokens = 0

                print("Mode: Simulated first-attempt response")

            else:
                print("Mode: Ollama real response")
                result = call_llm(resume_text, feedback)
                raw_output = result["message"]["content"]

                prompt_tokens = result.get("prompt_eval_count", 0)
                completion_tokens = result.get("eval_count", 0)

            total_tokens = prompt_tokens + completion_tokens

            # 4. Log usage for each attempt
            print(f"Attempt {attempt}")
            print(f"Prompt tokens: {prompt_tokens}")
            print(f"Completion tokens: {completion_tokens}")
            print(f"Total tokens: {total_tokens}")

            # 5. Validate LLM JSON
            resume = ResumeData.model_validate_json(raw_output)

            print("Validation: SUCCESS")

            return {
                "status": "success",
                "data": resume.model_dump()
            }

        except ValidationError as error:

            feedback = str(error)

            print(f"Attempt {attempt}")
            print("Validation: FAILED")
            print(feedback)

        except (urllib.error.URLError, TimeoutError, KeyError,
                json.JSONDecodeError) as error:

            feedback = str(error)

            print(f"Attempt {attempt}")
            print("Request/response error:", feedback)

        # Retry with validation error feedback
        if attempt < MAX_RETRIES:
            print("Retrying... Sending error feedback to model.")

    # 6. Return failure after 3 unsuccessful attempts
    return {
        "status": "failure",
        "message": "Validation failed after 3 attempts.",
        "errors": feedback
    }


# 7. Messy resume test
messy_resume = """
Name: Arun Kumar
Skills: Python, SQL, Excel
Experience: 65 years of experience in data analysis.
Education: BSc Computer Science
"""

# 8. Empty resume test
empty_resume = ""


print("===== MESSY RESUME TEST =====")
print("Retry demonstration enabled (first attempt simulated).")

messy_result = validate_resume(messy_resume, retry_demo=True)

print("\nFinal Result:")
print(json.dumps(messy_result, indent=2))


print("\n===== EMPTY RESUME TEST =====")
empty_result = validate_resume(empty_resume)

print("\nFinal Result:")
print(json.dumps(empty_result, indent=2))
