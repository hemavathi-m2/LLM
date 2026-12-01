
import json
import os
import urllib.request

# 1. Test tickets

tickets = [
    {"ticket": "My payment was deducted twice.", "category": "Payment", "priority": "High"},
    {"ticket": "I cannot log into my account.", "category": "Account", "priority": "Medium"},
    {"ticket": "My order has not arrived yet.", "category": "Delivery", "priority": "Medium"},
    {"ticket": "The application crashes whenever I open it.", "category": "Technical", "priority": "High"},
    {"ticket": "I want to request a refund for my order.", "category": "Refund", "priority": "Medium"},
    {"ticket": "I forgot my password.", "category": "Account", "priority": "Low"},
    {"ticket": "My card was charged but my order failed.", "category": "Payment", "priority": "High"},
    {"ticket": "The tracking status has not updated for two days.", "category": "Delivery", "priority": "Medium"},
    {"ticket": "The app shows a blank screen and I cannot use any feature.", "category": "Technical", "priority": "High"},
    {"ticket": "I want to know the refund policy.", "category": "Refund", "priority": "Low"}
]

# 2. Load examples

base_path = os.path.dirname(os.path.abspath(__file__))
example_path = os.path.join(base_path, "examples.txt")

with open(example_path, "r", encoding="utf-8") as file:
    example_text = file.read()

blocks = example_text.strip().split("\n\n")

examples = []

for block in blocks:
    lines = block.strip().splitlines()

    examples.append({
        "ticket": lines[0].replace("Ticket:", "").strip(),
        "category": lines[1].replace("Category:", "").strip(),
        "priority": lines[2].replace("Priority:", "").strip()
    })

# 3. Ollama API

url = "http://localhost:11434/api/chat"

# 4. Classification function

def classify_ticket(system_prompt, ticket):

    payload = {
        "model": "llama3.2",
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": ticket}
        ],
        "stream": False,
        "format": "json",
        "options": {"temperature": 0}
    }

    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}
    )

    response = urllib.request.urlopen(request, timeout=120)
    result = json.loads(response.read().decode("utf-8"))

    prediction = json.loads(result["message"]["content"])

    category = prediction["category"]
    priority = prediction["priority"]

    tokens = result.get("prompt_eval_count", 0)

    return category, priority, tokens


# 5. Run experiments

experiments = [
    ("2 Examples", examples[:2]),
    ("3 Examples", examples[:3]),
    ("5 Examples", examples[:5]),
    ("5 Examples - Reversed Order", list(reversed(examples[:5])))
]

# Wrong example experiment: change one example's label

wrong_examples = [example.copy() for example in examples[:5]]
wrong_examples[0]["category"] = "Delivery"

experiments.append(("5 Examples - One Wrong Label", wrong_examples))

for experiment_name, selected_examples in experiments:

    print("\n==========", experiment_name, "==========")

    example_prompt = ""

    for number, example in enumerate(selected_examples, start=1):
        example_prompt += (
            f"\nExample {number}:\n"
            f"Ticket: {example['ticket']}\n"
            f"Category: {example['category']}\n"
            f"Priority: {example['priority']}\n"
        )

    system_prompt = (
        "You are a customer support ticket classifier.\n"
        "Classify each ticket into one category and one priority.\n"
        "Categories: Technical, Payment, Account, Delivery, Refund.\n"
        "Priorities: High, Medium, Low.\n"
        "Return only JSON with category and priority keys.\n"
        "\nHere are examples:\n"
        + example_prompt
    )

    correct = 0
    total_tokens = 0

    for index, item in enumerate(tickets, start=1):

        try:
            category, priority, tokens = classify_ticket(
                system_prompt, item["ticket"]
            )

            total_tokens += tokens

            if (
                category.lower() == item["category"].lower()
                and priority.lower() == item["priority"].lower()
            ):
                correct += 1
                status = "Correct"
            else:
                status = "Incorrect"

            print("\nTicket:", index)
            print("Expected:", item["category"], "-", item["priority"])
            print("Predicted:", category, "-", priority)
            print("Result:", status)

        except (ValueError, KeyError, urllib.error.URLError, TimeoutError) as error:
            print("\nTicket:", index, "Error:", error)

    accuracy = (correct / len(tickets)) * 100
    average_tokens = total_tokens / len(tickets)

    print("\nCorrect predictions:", correct, "/", len(tickets))
    print("Accuracy:", accuracy, "%")
    print("Average tokens per call:", average_tokens)
