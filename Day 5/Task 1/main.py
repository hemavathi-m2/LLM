
import json
import requests
import pymupdf as fitz

from fastapi import FastAPI, UploadFile, File, Form, HTTPException

app = FastAPI()

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "llama3.2"

MAX_FILE_SIZE = 5 * 1024 * 1024  # 5 MB


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/analyze")
async def analyze(
    job_description: str = Form(...),
    resume_text: str = Form(None),
    file: UploadFile = File(None)
):
    # Validate job description
    if not job_description.strip():
        raise HTTPException(
            status_code=400,
            detail="Job description is required"
        )

    text = resume_text

    # Read resume PDF if uploaded
    if file:
        if file.content_type != "application/pdf":
            raise HTTPException(
                status_code=415,
                detail="Only PDF files are allowed"
            )

        content = await file.read()

        if len(content) > MAX_FILE_SIZE:
            raise HTTPException(
                status_code=413,
                detail="File size must be below 5 MB"
            )

        try:
            pdf = fitz.open(stream=content, filetype="pdf")
            text = "\n".join(page.get_text() for page in pdf)
            pdf.close()
        except Exception:
            raise HTTPException(
                status_code=400,
                detail="Unable to read the PDF file"
            )

    # Validate resume text
    if not text or not text.strip():
        raise HTTPException(
            status_code=400,
            detail="Resume file or resume text is required"
        )

    # Prepare prompt
    prompt = f"""
Analyze the resume against the job description.

Resume:
{text}

Job Description:
{job_description}

Return only valid JSON with these fields:
candidate_name: string
score: integer from 0 to 100
matched_skills: list of strings
missing_skills: list of strings
reasoning: string

Evaluate the candidate based on the job requirements.
"""

    # Call Ollama
    try:
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": MODEL,
                "prompt": prompt,
                "format": "json",
                "stream": False
            },
            timeout=300
        )

        response.raise_for_status()
        data = response.json()

        result = json.loads(data["response"])

        input_tokens = data.get("prompt_eval_count", 0)
        output_tokens = data.get("eval_count", 0)

        return {
            "candidate_name": result.get("candidate_name", "Unknown"),
            "score": result.get("score", 0),
            "matched_skills": result.get("matched_skills", []),
            "missing_skills": result.get("missing_skills", []),
            "reasoning": result.get("reasoning", ""),
            "token_usage": {
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": input_tokens + output_tokens
            },
            "estimated_cost_usd": 0.0
        }

    except requests.exceptions.ConnectionError:
        raise HTTPException(
            status_code=503,
            detail="Ollama is not running"
        )

    except requests.exceptions.Timeout:
        raise HTTPException(
            status_code=504,
            detail="Ollama request timed out"
        )

    except requests.exceptions.RequestException:
        raise HTTPException(
            status_code=502,
            detail="Ollama request failed"
        )

    except (ValueError, KeyError, TypeError):
        raise HTTPException(
            status_code=502,
            detail="Invalid response from Ollama"
        )