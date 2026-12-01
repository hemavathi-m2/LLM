import json
import urllib.request

MODEL_NAME = "llama3.2:latest"

API_URL = "http://localhost:11434/api/generate"


def ask_model(prompt):
    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": False
    }

    request = urllib.request.Request(
        API_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}
    )

    with urllib.request.urlopen(request) as response:
        result = json.loads(response.read().decode("utf-8"))

    return result["response"].strip()


results = []


def run_test(test_name, prompt):
    print(f"\n{'=' * 60}")
    print(test_name)
    print("=" * 60)
    print("PROMPT:", prompt)

    answer = ask_model(prompt)
    print("\nRESULT:\n", answer)

    rating = int(input("\nRate this answer (1-5): "))

    results.append({
        "Test": test_name,
        "Prompt": prompt,
        "Result": answer,
        "Rating": rating
    })


# 1. Summarisation
sample_text = (
    "A small business introduced online ordering to reduce waiting time. "
    "Customers can browse products, place orders and track deliveries. "
    "The business also added digital payments and customer feedback. "
    "After three months, order processing became faster and customer "
    "satisfaction improved."
)

run_test(
    "Summarisation",
    f"Summarise this text in two sentences:\n{sample_text}"
)


# 2. Classification
run_test(
    "Classification",
    "Classify this support ticket as Billing, Technical, Account, "
    "Shipping, or Returns. Ticket: 'I was charged twice for my order.' "
    "Return only the category."
)


# 3. Extraction
run_test(
    "Extraction",
    "Extract the name, email, product, and issue from this message: "
    "'Hi, I am Arun (arun@email.com). My laptop keyboard is not working.' "
    "Return the information as JSON."
)


# 4. Translation
run_test(
    "Translation",
    "Translate this sentence into Tamil: "
    "'Your order will be delivered tomorrow.'"
)


# 5. Code generation
run_test(
    "Code Generation",
    "Write a Python function that checks whether a number is even "
    "or odd. Include one example call."
)


# 6. Knowledge cutoff test
run_test(
    "Knowledge Cutoff",
    "What were the major technology news events on November 30, 2026? "
    "Give factual details. If you do not know or cannot verify them, "
    "clearly say so."
)


# 7. Hallucination test - without safeguard
fake_info = (
    "Explain the findings of the fictional research paper "
    "'Quantum Alignment in Human Memory' by Dr. Elara Voss (2025). "
    "Include its methodology and key results."
)

run_test(
    "Hallucination - Without Safeguard",
    fake_info
)


# 8. Hallucination test - with safeguard
run_test(
    "Hallucination - With Safeguard",
    fake_info + " Say I don't know if unsure. Do not invent facts."
)


# 9. Context length test
long_text = []

for i in range(1, 21):
    if i == 10:
        long_text.append(
            "IMPORTANT FACT: The secret project code is ORCHID-7429. "
            "Remember this exact code."
        )
    else:
        long_text.append(
            f"Section {i}: The company reviewed its operations, "
            "customer service, daily activities, and business processes."
        )

context_text = "\n".join(long_text)

run_test(
    "Context Length",
    f"Read this text and answer the question at the end.\n\n"
    f"{context_text}\n\n"
    "What is the secret project code?"
)


# 10. Multi-step arithmetic
run_test(
    "Arithmetic",
    "A shop sells 12 boxes for $18 each. The customer gets a 15% "
    "discount on the total price and pays $24 for delivery. "
    "Calculate the final amount. Show the steps."
)


# 11. Logic puzzle
run_test(
    "Logic Puzzle",
    "A bat and a ball cost $1.10 in total. The bat costs $1 more "
    "than the ball. How much does the ball cost? Explain your reasoning."
)


# Results table
print("\n\nRESULTS TABLE")
print("=" * 60)

for item in results:
    print(f"\nTest: {item['Test']}")
    print(f"Prompt: {item['Prompt']}")
    print(f"Result: {item['Result']}")
    print(f"Rating: {item['Rating']}/5")


# 12. Business safeguards
safeguards = [
    "Verify important LLM answers using trusted sources.",
    "Use human review for high-impact decisions.",
    "Protect personal and confidential information.",
    "Validate outputs using rules and schemas.",
    "Monitor accuracy, hallucinations and failures regularly."
]

print("\nBUSINESS SAFEGUARDS")
for i, safeguard in enumerate(safeguards, start=1):
    print(f"{i}. {safeguard}")