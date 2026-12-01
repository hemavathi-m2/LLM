
import json
from fastapi.testclient import TestClient
from unittest.mock import patch

from main import app

client = TestClient(app)


# Test 1: Successful skill extraction
@patch("main.extract_with_llm")
def test_successful_extraction(mock_llm):
    mock_llm.return_value = {
        "candidate_name": "Rahim",
        "skills": ["Python", "SQL"],
        "reasoning": "Python and SQL found in resume."
    }

    response = client.post(
        "/analyze",
        data={
            "job_description": "Python SQL developer",
            "resume_text": "Rahim has Python and SQL experience."
        }
    )

    assert response.status_code == 200
    assert response.json()["candidate_name"] == "Rahim"
    assert response.json()["skills"] == ["Python", "SQL"]


# Test 2: Invalid JSON first, valid JSON on retry
@patch("main.requests.post")
def test_invalid_json_then_success(mock_post):
    invalid_response = type("MockResponse", (), {
        "raise_for_status": lambda self: None,
        "json": lambda self: {"response": "invalid json"}
    })()

    valid_response = type("MockResponse", (), {
        "raise_for_status": lambda self: None,
        "json": lambda self: {
            "response": json.dumps({
                "candidate_name": "Rahim",
                "skills": ["Python"],
                "reasoning": "Python found"
            })
        }
    })()

    mock_post.side_effect = [invalid_response, valid_response]

    response = client.post(
        "/analyze",
        data={
            "job_description": "Python developer",
            "resume_text": "Rahim knows Python."
        }
    )

    assert response.status_code == 200
    assert response.json()["skills"] == ["Python"]
    assert mock_post.call_count == 2


# Test 3: Empty uploaded file
def test_empty_file():
    response = client.post(
        "/analyze",
        data={"job_description": "Python"},
        files={
            "file": ("empty.pdf", b"", "application/pdf")
        }
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Uploaded file is empty."


# Test 4: Wrong file type
def test_wrong_file_type():
    response = client.post(
        "/analyze",
        data={"job_description": "Python"},
        files={
            "file": ("resume.txt", b"Some resume text", "text/plain")
        }
    )

    assert response.status_code == 415
    assert response.json()["detail"] == "Only PDF resumes are accepted."