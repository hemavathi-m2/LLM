import json
from pathlib import Path

from main import extract_with_llm, BASELINE_PROMPT, IMPROVED_PROMPT


# Golden set: 8 resumes with expected skills
golden_set = [
    {
        "name": "Alex",
        "text": "Alex is a Python developer with SQL and FastAPI experience.",
        "skills": ["Python", "SQL", "FastAPI"]
    },
    {
        "name": "Jamie",
        "text": "Jamie works with Java, HTML, CSS and JavaScript.",
        "skills": ["Java", "HTML", "CSS", "JavaScript"]
    },
    {
        "name": "Taylor",
        "text": "Taylor uses Python, Machine Learning and Data Analysis.",
        "skills": ["Python", "Machine Learning", "Data Analysis"]
    },
    {
        "name": "Morgan",
        "text": "Morgan has experience with React, JavaScript and CSS.",
        "skills": ["React", "JavaScript", "CSS"]
    },
    {
        "name": "Jordan",
        "text": "Jordan works with Docker, AWS and Git.",
        "skills": ["Docker", "AWS", "Git"]
    },
    {
        "name": "Casey",
        "text": "Casey is skilled in SQL, Python and Data Analysis.",
        "skills": ["SQL", "Python", "Data Analysis"]
    },
    {
        "name": "Riley",
        "text": "Riley builds web applications using FastAPI, Python and React.",
        "skills": ["FastAPI", "Python", "React"]
    },
    {
        "name": "Sam",
        "text": "Sam develops websites using HTML, CSS, JavaScript and Git.",
        "skills": ["HTML", "CSS", "JavaScript", "Git"]
    }
]


# Convert skills into a standard format
def normalize(skills):
    return {skill.lower().strip() for skill in skills}


# Calculate precision, recall and exact extraction accuracy
def calculate_metrics(results):

    true_positive = 0
    false_positive = 0
    false_negative = 0
    exact_matches = 0

    for expected, extracted in results:

        expected_set = normalize(expected)
        extracted_set = normalize(extracted)

        true_positive += len(expected_set & extracted_set)
        false_positive += len(extracted_set - expected_set)
        false_negative += len(expected_set - extracted_set)

        if expected_set == extracted_set:
            exact_matches += 1

    precision = true_positive / (true_positive + false_positive) if (true_positive + false_positive) else 0
    recall = true_positive / (true_positive + false_negative) if (true_positive + false_negative) else 0

    accuracy = exact_matches / len(results) if results else 0

    return {
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "exact_accuracy": round(accuracy, 3)
    }


# Run a prompt on all 8 resumes
def evaluate_prompt(prompt):

    results = []

    for resume in golden_set:

        try:
            response = extract_with_llm(resume["text"], prompt)
            extracted_skills = response["skills"]

        except Exception as error:
            print(f'{resume["name"]}: Extraction failed - {error}')
            extracted_skills = []

        results.append((resume["skills"], extracted_skills))

        print(f'{resume["name"]}: {extracted_skills}')

    return results


# Baseline evaluation
print("\n===== BASELINE PROMPT =====")
baseline_results = evaluate_prompt(BASELINE_PROMPT)
baseline_metrics = calculate_metrics(baseline_results)


# Improved prompt evaluation
print("\n===== IMPROVED PROMPT =====")
improved_results = evaluate_prompt(IMPROVED_PROMPT)
improved_metrics = calculate_metrics(improved_results)


# Run improved prompt a second time to measure consistency
print("\n===== IMPROVED PROMPT - SECOND RUN =====")
second_results = evaluate_prompt(IMPROVED_PROMPT)
second_metrics = calculate_metrics(second_results)


# Calculate score for each resume
def resume_score(expected, extracted):
    expected_set = normalize(expected)
    extracted_set = normalize(extracted)

    if not expected_set:
        return 0

    return len(expected_set & extracted_set) / len(expected_set) * 100


score_differences = []

for first, second in zip(improved_results, second_results):

    first_score = resume_score(first[0], first[1])
    second_score = resume_score(second[0], second[1])

    score_differences.append(abs(first_score - second_score))

average_score_difference = sum(score_differences) / len(score_differences)


# Print comparison
print("\n===== EVALUATION SUMMARY =====")
print(f"{'Metric':<25}{'Baseline':<15}{'Improved':<15}")

print(f"{'Precision':<25}{baseline_metrics['precision']:<15}{improved_metrics['precision']:<15}")
print(f"{'Recall':<25}{baseline_metrics['recall']:<15}{improved_metrics['recall']:<15}")
print(f"{'Exact Accuracy':<25}{baseline_metrics['exact_accuracy']:<15}{improved_metrics['exact_accuracy']:<15}")

print(f"\nAverage score difference between 2 runs: {average_score_difference:.2f}%")


# Save results to JSON
output = {
    "baseline": baseline_metrics,
    "improved": improved_metrics,
    "second_run": second_metrics,
    "average_score_difference": round(average_score_difference, 2)
}

Path("evaluation_results").mkdir(exist_ok=True)

with open("evaluation_results/metrics.json", "w") as file:
    json.dump(output, file, indent=4)

print("\nResults saved in evaluation_results/metrics.json")