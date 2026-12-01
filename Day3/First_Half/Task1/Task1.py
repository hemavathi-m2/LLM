
import json
import os
import re
import urllib.request
import urllib.error

# 1. Create 10 support tickets with expected labels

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

print("Total tickets:", len(tickets))

# 2. Set project path

base_path = os.path.dirname(os.path.abspath(__file__))

# 3. Connect to Ollama

url = "http://localhost:11434/api/chat"

# 4. Test all three prompt versions

for version in ["v1", "v2", "v3"]:

    prompt_path = os.path.join(base_path, "Prompt", version + ".txt")

    with open(prompt_path, "r", encoding="utf-8") as file:
        system_prompt = file.read()

    correct = 0

    print("\n==========", version.upper(), "==========")

    # 5. Classify all 10 tickets

    for index, item in enumerate(tickets, start=1):

        payload = {
            "model": "llama3.2",
            "messages": [
                {
                    "role": "system",
                    "content": system_prompt
                },
                {
                    "role": "user",
                    "content": item["ticket"]
                }
            ],
            "stream": False,
            "options": {
                "temperature": 0
            }
        }

        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"}
        )

        try:
            response = urllib.request.urlopen(request, timeout=120)
            result = json.loads(response.read().decode("utf-8"))
            response_text = result["message"]["content"]

        except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as error:
            print("\nTicket:", index)
            print("Ollama error:", error)
            category = "Not identified"
            priority = "Not identified"

        else:
            # Read JSON response or normal text response

            category = "Not identified"
            priority = "Not identified"

            try:
                prediction = json.loads(response_text)

                if isinstance(prediction, dict):
                    category = prediction.get("category", "Not identified")
                    priority = prediction.get("priority", "Not identified")

            except json.JSONDecodeError:
                pass

            # Extract labels if the response is normal text

            categories = ["Technical", "Payment", "Account", "Delivery", "Refund"]
            priorities = ["High", "Medium", "Low"]

            if category == "Not identified":
                match = re.search(
                    r"\b(Technical|Payment|Account|Delivery|Refund)\b",
                    response_text,
                    re.IGNORECASE
                )
                if match:
                    category = next(
                        word for word in categories
                        if word.lower() == match.group().lower()
                    )

            if priority == "Not identified":
                match = re.search(
                    r"\b(High|Medium|Low)\b",
                    response_text,
                    re.IGNORECASE
                )
                if match:
                    priority = next(
                        word for word in priorities
                        if word.lower() == match.group().lower()
                    )

        # 6. Compare prediction with actual labels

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

    # 7. Calculate accuracy

    accuracy = (correct / len(tickets)) * 100

    print("\nCorrect predictions:", correct, "/", len(tickets))
    print("Accuracy:", accuracy, "%")
