import json
import uuid
import logging
import time
import requests
import pymupdf as fitz

from fastapi import FastAPI, UploadFile, File, Form, Request
from fastapi.responses import JSONResponse

app = FastAPI()

# Logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("resume_analyzer")

# Ollama settings
OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "llama3.2"

# Limits
MAX_FILE_SIZE = 5 * 1024 * 1024  # 5 MB
MAX_RESUME_TOKENS = 8000
TIMEOUT = 60
MAX_RETRIES = 1  # One retry (2 attempts total)


# Request ID middleware
@app.middleware("http")
async def request_id_middleware(request: Request, call_next):
    request_id = str(uuid.uuid4())
    request.state.request_id = request_id

    logger.info("Request started | ID: %s | Path: %s",
                request_id, request.url.path)

    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id

    logger.info("Request completed | ID: %s | Status: %s",
                request_id, response.status_code)

    return response


# Friendly error response
def error_response(request_id, status_code, message):
    return JSONResponse(
        status_code=status_code,
        content={
            "request_id": request_id,
            "detail": message
        }
    )


# Health check
@app.get("/health")
def health_check():
    return {"status": "healthy"}


# Resume analyzer
@app.post("/analyze")
async def analyze_resume(
    request: Request,
    job_description: str = Form(""),
    resume_text: str = Form(""),
    file: UploadFile = File(None)
):
    request_id = request.state.request_id

    logger.info("Analysis started | ID: %s", request_id)

    # Validate job description
    if not job_description.strip():
        return error_response(
            request_id, 400, "Job description cannot be empty."
        )

    # Extract resume text from uploaded PDF
    if file is not None:
        if file.content_type != "application/pdf":
            return error_response(
                request_id, 415, "Only PDF resumes are accepted."
            )

        pdf_bytes = await file.read()

        if len(pdf_bytes) > MAX_FILE_SIZE:
            return error_response(
                request_id, 413, "Resume file exceeds the 5 MB limit."
            )

        try:
            with fitz.open(stream=pdf_bytes, filetype="pdf") as pdf:
                resume_text = "\n".join(
                    page.get_text() for page in pdf
                )
        except Exception:
            return error_response(
                request_id, 400, "Unable to read the uploaded PDF."
            )

    # Validate resume text
    if not resume_text.strip():
        return error_response(
            request_id, 400, "Resume text is empty."
        )

    # Approximate token count (roughly 1 token per 4 characters)
    estimated_tokens = len(resume_text) // 4

    if estimated_tokens > MAX_RESUME_TOKENS:
        return error_response(
            request_id,
            413,
            f"Resume is too long. Limit is approximately "
            f"{MAX_RESUME_TOKENS} tokens."
        )

    # Prompt for local LLM
    prompt = f"""
Analyze the resume against the job description.

Return ONLY valid JSON using this structure:
{{
    "candidate_name": "name or Unknown",
    "score": 0,
    "matched_skills": [],
    "missing_skills": [],
    "reasoning": "short explanation"
}}

Job Description:
{job_description}

Resume:
{resume_text}
"""

    payload = {
        "model": MODEL,
        "prompt": prompt,
        "stream": False,
        "format": "json"
    }

    # LLM call with retry handling
    for attempt in range(MAX_RETRIES + 1):
        try:
            response = requests.post(
                OLLAMA_URL,
                json=payload,
                timeout=TIMEOUT
            )

            # Rate limit
            if response.status_code == 429:
                if attempt < MAX_RETRIES:
                    logger.warning(
                        "Rate limited; retrying | ID: %s", request_id
                    )
                    time.sleep(1)
                    continue

                return error_response(
                    request_id, 503,
                    "LLM is busy. Please try again later."
                )

            # Other server-side errors
            if response.status_code >= 500:
                if attempt < MAX_RETRIES:
                    logger.warning(
                        "LLM server error; retrying | ID: %s", request_id
                    )
                    time.sleep(1)
                    continue

                return error_response(
                    request_id, 503,
                    "LLM service is currently unavailable."
                )

            # Other HTTP errors
            if response.status_code >= 400:
                return error_response(
                    request_id, 502,
                    "LLM request failed."
                )

            # Parse Ollama response
            ollama_result = response.json()
            result_text = ollama_result.get("response", "")
            result = json.loads(result_text)

            # Basic result validation
            required_fields = [
                "candidate_name",
                "score",
                "matched_skills",
                "missing_skills",
                "reasoning"
            ]

            if not all(field in result for field in required_fields):
                raise ValueError("Required JSON fields missing")

            logger.info("Analysis successful | ID: %s", request_id)

            # Token usage
            prompt_tokens = ollama_result.get("prompt_eval_count", 0)
            completion_tokens = ollama_result.get("eval_count", 0)

            return {
                "request_id": request_id,
                "candidate_name": result["candidate_name"],
                "score": result["score"],
                "matched_skills": result["matched_skills"],
                "missing_skills": result["missing_skills"],
                "reasoning": result["reasoning"],
                "token_usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens
                },
                "estimated_cost_usd": 0.0
            }

        # Timeout
        except requests.exceptions.Timeout:
            if attempt < MAX_RETRIES:
                logger.warning(
                    "LLM timeout; retrying | ID: %s", request_id
                )
                continue

            return error_response(
                request_id, 502,
                "LLM request timed out. Please try again."
            )

        # Ollama unavailable / connection failure
        except requests.exceptions.ConnectionError:
            if attempt < MAX_RETRIES:
                logger.warning(
                    "LLM connection failed; retrying | ID: %s", request_id
                )
                time.sleep(1)
                continue

            return error_response(
                request_id, 503,
                "Cannot connect to Ollama. Make sure Ollama is running."
            )

        # Invalid JSON / malformed response
        except (json.JSONDecodeError, ValueError, KeyError, TypeError):
            if attempt < MAX_RETRIES:
                logger.warning(
                    "Invalid LLM output; retrying | ID: %s", request_id
                )
                time.sleep(1)
                continue

            return error_response(
                request_id, 502,
                "LLM returned an invalid response. Please try again."
            )

    return error_response(
        request_id, 502, "Analysis failed."
    )