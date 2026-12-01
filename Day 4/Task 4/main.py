
import json
import csv
import urllib.request
from pathlib import Path


# Folder paths
BASE_DIR = Path(__file__).parent
RESUME_DIR = BASE_DIR.parent / "Task 2" / "outputs"

MODEL = "llama3.2:latest"
OLLAMA_URL = "http://localhost:11434/api/chat"


# 1. Two job descriptions
jobs = {
    "Python Developer": {
        "description": (
            "Develop and maintain Python applications, build APIs, "
            "work with databases, debug code and write clean backend code."
        ),
        "required_skills": [
            "Python",
            "SQL",
            "API development",
            "Backend development",
            "Git"
        ],
        "preferred_skills": [
            "Flask",
            "Django",
            "Testing",
            "Debugging"
        ]
    },

    "Data Analyst": {
        "description": (
            "Analyze datasets, prepare reports, create dashboards, "
            "identify trends and support business decisions."
        ),
        "required_skills": [
            "SQL",
            "Excel",
            "Data analysis",
            "Data visualization",
            "Reporting"
        ],
        "preferred_skills": [
            "Python",
            "Power BI",
            "Statistics",
            "Dashboard creation"
        ]
    }
}


# 2. Structured output schema
match_schema = {
    "type": "object",
    "properties": {
        "score": {
            "type": "integer",
            "minimum": 0,
            "maximum": 100
        },
        "matched_skills": {
            "type": "array",
            "items": {"type": "string"}
        },
        "missing_skills": {
            "type": "array",
            "items": {"type": "string"}
        },
        "reasoning": {
            "type": "string"
        }
    },
    "required": [
        "score",
        "matched_skills",
        "missing_skills",
        "reasoning"
    ],
    "additionalProperties": False
}


# 3. Matching prompt and LLM call
def match_resume(resume_data, job, run_number):

    prompt = f"""
Compare the resume data with the job description.

Job Description:
{job["description"]}

Required Skills:
{job["required_skills"]}

Preferred Skills:
{job["preferred_skills"]}

Resume Data:
{json.dumps(resume_data, indent=2)}

Scoring rules:
- Give a score from 0 to 100.
- Consider required skills, relevant experience, education,
  and evidence of relevant work.
- Give more importance to required skills than preferred skills.
- Matched skills must be supported by the resume.
- Missing skills should include required skills not evidenced
  in the resume.
- Do not assume skills or experience that are not stated.
- Do not use candidate name, age, gender, location or other
  personal characteristics for scoring.
- Keep reasoning short and evidence-based.
- Return JSON only.
"""

    payload = {
        "model": MODEL,
        "messages": [
            {
                "role": "system",
                "content": "You are a job-resume matching assistant. Evaluate only job-related evidence."
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        "format": match_schema,
        "stream": False,
        "options": {
            "temperature": 0
        }
    }

    request = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}
    )

    with urllib.request.urlopen(request, timeout=180) as response:
        result = json.loads(response.read().decode("utf-8"))

    match = json.loads(result["message"]["content"])

    # Check score range
    if not 0 <= match["score"] <= 100:
        raise ValueError("Score must be between 0 and 100")

    print(f"Run {run_number}: Score = {match['score']}")

    return match


# 4. Load all 8 resume JSON files
resume_files = sorted(RESUME_DIR.glob("*.json"))

if len(resume_files) != 8:
    raise ValueError(
        f"Expected 8 resumes, but found {len(resume_files)} "
        f"in {RESUME_DIR}"
    )

resumes = []

for file in resume_files:
    with open(file, "r", encoding="utf-8") as f:
        data = json.load(f)

    resumes.append({
        "file": file.name,
        "candidate_name": data.get("candidate_name") or file.stem,
        "data": data
    })

print(f"Loaded {len(resumes)} resumes.")


# 5. Run each resume against both jobs twice
all_results = {}

for job_name, job in jobs.items():

    print(f"\n===== {job_name} =====")

    job_results = []

    for candidate in resumes:

        print(f"\nCandidate: {candidate['candidate_name']}")

        # First run
        result_1 = match_resume(candidate["data"], job, 1)

        # Second run for consistency
        result_2 = match_resume(candidate["data"], job, 2)

        average_score = round(
            (result_1["score"] + result_2["score"]) / 2,
            2
        )

        score_difference = abs(
            result_1["score"] - result_2["score"]
        )

        job_results.append({
            "candidate_name": candidate["candidate_name"],
            "resume_file": candidate["file"],
            "score_run1": result_1["score"],
            "score_run2": result_2["score"],
            "average_score": average_score,
            "score_difference": score_difference,
            "matched_skills": result_1["matched_skills"],
            "missing_skills": result_1["missing_skills"],
            "reasoning": result_1["reasoning"]
        })

    # 6. Rank candidates by average score
    job_results.sort(
        key=lambda item: item["average_score"],
        reverse=True
    )

    for rank, result in enumerate(job_results, start=1):
        result["rank"] = rank

    all_results[job_name] = job_results


# 7. Print ranking tables
for job_name, results in all_results.items():

    print(f"\n===== RANKING: {job_name} =====")
    print(
        f"{'Rank':<6}{'Candidate':<22}"
        f"{'Run1':<8}{'Run2':<8}{'Average':<10}"
    )

    for result in results:
        print(
            f"{result['rank']:<6}"
            f"{result['candidate_name']:<22}"
            f"{result['score_run1']:<8}"
            f"{result['score_run2']:<8}"
            f"{result['average_score']:<10}"
        )


# 8. Save full matching results as JSON
json_path = BASE_DIR / "matching_results.json"

with open(json_path, "w", encoding="utf-8") as f:
    json.dump(all_results, f, indent=2, ensure_ascii=False)

print(f"\nSaved detailed results: {json_path.name}")


# 9. Save ranking table as CSV
csv_path = BASE_DIR / "ranking_table.csv"

with open(csv_path, "w", newline="", encoding="utf-8") as f:

    fieldnames = [
        "job",
        "rank",
        "candidate_name",
        "score_run1",
        "score_run2",
        "average_score",
        "score_difference",
        "matched_skills",
        "missing_skills",
        "reasoning"
    ]

    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()

    for job_name, results in all_results.items():

        for result in results:

            writer.writerow({
                "job": job_name,
                "rank": result["rank"],
                "candidate_name": result["candidate_name"],
                "score_run1": result["score_run1"],
                "score_run2": result["score_run2"],
                "average_score": result["average_score"],
                "score_difference": result["score_difference"],
                "matched_skills": ", ".join(result["matched_skills"]),
                "missing_skills": ", ".join(result["missing_skills"]),
                "reasoning": result["reasoning"]
            })

print(f"Saved ranking table: {csv_path.name}")


# 10. Four-line fairness note
fairness_note = """Automated resume scoring may reproduce bias from historical hiring data.
Candidates may be unfairly scored due to gaps, language, formatting or nontraditional career paths.
Scores should not use protected characteristics or unrelated personal information.
A human reviewer must check resume evidence, context, consistency and possible bias before making hiring decisions.
"""

fairness_path = BASE_DIR / "fairness_note.txt"

with open(fairness_path, "w", encoding="utf-8") as f:
    f.write(fairness_note)

print("\n===== FAIRNESS NOTE =====")
print(fairness_note)

print("Job matching completed.")