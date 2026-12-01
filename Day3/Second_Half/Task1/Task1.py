
import json
import re
import urllib.request

url = "http://localhost:11434/api/chat"

# API function

def get_response(prompt, temperature=0, top_p=0.95):

    payload = {
        "model": "llama3.2",
        "messages": [
            {"role": "user", "content": prompt}
        ],
        "stream": False,
        "options": {
            "temperature": temperature,
            "top_p": top_p
        }
    }

    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}
    )

    response = urllib.request.urlopen(request, timeout=120)
    result = json.loads(response.read().decode("utf-8"))

    return result["message"]["content"]


# Requirement 1: Word problems with and without CoT

problems = [
    {
        "question": "A shop sells 5 pens for Rs. 50. What is the cost of 8 pens?",
        "answer": "80"
    },
    {
        "question": "A train travels 120 km in 2 hours. What is its average speed per hour?",
        "answer": "60"
    },
    {
        "question": "Ravi has 200 rupees. He spends 75 rupees on food and 45 rupees on travel. How much money is left?",
        "answer": "80"
    },
    {
        "question": "A class has 40 students. 25% are absent. How many students are present?",
        "answer": "30"
    },
    {
        "question": "A product costs Rs. 500. It has a 10% discount. What is the final price?",
        "answer": "450"
    }
]

for method in ["Normal", "Think step by step"]:

    correct = 0

    print("\n==========", method, "==========")

    for index, item in enumerate(problems, start=1):

        prompt = item["question"]

        if method == "Think step by step":
            prompt += "\nThink step by step."

        prompt += "\nWrite the final answer as: Final answer: <number>"

        response_text = get_response(prompt)

        match = re.search(
            r"Final answer\s*:\s*(?:Rs\.?\s*)?([\d,]+)",
            response_text,
            re.IGNORECASE
        )

        predicted = match.group(1).replace(",", "") if match else "Not identified"

        if predicted == item["answer"]:
            correct += 1
            status = "Correct"
        else:
            status = "Incorrect"

        print("\nProblem:", index)
        print("Expected:", item["answer"])
        print("Predicted:", predicted)
        print("Result:", status)

    accuracy = (correct / len(problems)) * 100

    print("\nCorrect:", correct, "/", len(problems))
    print("Accuracy:", accuracy, "%")


# Requirement 2: Temperature experiment

creative_prompt = (
    "Write a short creative story about a robot "
    "that discovers a tiny garden on Mars. Keep it around 80 words."
)

for temperature in [0, 0.7, 1.2]:

    print("\n========== Temperature:", temperature, "==========")

    for run in range(1, 6):

        response = get_response(
            creative_prompt,
            temperature=temperature,
            top_p=0.95
        )

        print("\nRun:", run)
        print(response)


# Requirement 3: Top-p experiment

for top_p in [0.3, 0.95]:

    print("\n========== Top-p:", top_p, "==========")

    for run in range(1, 6):

        response = get_response(
            creative_prompt,
            temperature=0.7,
            top_p=top_p
        )

        print("\nRun:", run)
        print(response)
