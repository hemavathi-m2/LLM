import tiktoken

# 1. Model comparison
models = [
    {
        "Family": "GPT",
        "Owner": "OpenAI",
        "Weights": "Closed",
        "Context": "1M (GPT-4.1)",
        "Strength": "Coding, instruction following",
        "Source": "https://developers.openai.com/api/docs/models/gpt-4.1"
    },
    {
    "Family": "Claude",
    "Owner": "Anthropic",
    "Weights": "Closed",
    "Context": "1M (Claude Sonnet 4.6)",
    "Strength": "Writing, analysis, long documents",
    "Source": "https://platform.claude.com/docs/en/build-with-claude/context-windows"
    },
    {
        "Family": "Llama",
        "Owner": "Meta",
        "Weights": "Open weights",
        "Context": "128K (Llama 3.1)",
        "Strength": "Local deployment, customization",
        "Source": "https://www.llama.com/docs/models/llama-3/"
    },
    {
        "Family": "Gemini",
        "Owner": "Google",
        "Weights": "Closed",
        "Context": "1M (Gemini 2.5 Flash)",
        "Strength": "Multimodal, long context",
        "Source": "https://ai.google.dev/gemini-api/docs/models"
    }
]

print("MODEL COMPARISON")

headers = ["Family", "Owner", "Weights", "Context", "Strength"]
print(f"{'Family':<10} {'Owner':<12} {'Weights':<15} {'Context':<25} {'Strength'}")
print("-" * 100)

for model in models:
    print(
        f"{model['Family']:<10} "
        f"{model['Owner']:<12} "
        f"{model['Weights']:<15} "
        f"{model['Context']:<25} "
        f"{model['Strength']}"
    )

print("\nOFFICIAL SOURCES")
for model in models:
    print(f"{model['Family']}: {model['Source']}")


# 2. Token counting for five text types
texts = {
    "Sentence": "Large language models can understand and generate text.",
    "Paragraph": "Large language models are trained on large datasets. They can answer questions, summarize text, and assist with different tasks.",
    "Page": "Artificial intelligence is transforming technology. Language models process text using tokens. They can generate responses, summarize information, translate languages, and assist in coding. However, their answers may sometimes be inaccurate. Therefore, model outputs should be verified before using them in important applications.",
    "JSON": '{"name": "Rahim", "task": "sentiment analysis", "score": 0.95, "status": "completed"}',
    "Tamil": "வணக்கம், செயற்கை நுண்ணறிவு பல வேலைகளை எளிதாக்குகிறது."
}

encoder = tiktoken.get_encoding("cl100k_base")
print("\nTOKEN COUNT")
print(f"{'Text Type':<12} {'Words':<8} {'Tokens':<8} {'Words/Token'}")

token_counts = {}

for text_type, text in texts.items():
    tokens = encoder.encode(text)
    words = len(text.split())
    token_count = len(tokens)

    token_counts[text_type] = token_count
    words_per_token = words / token_count if token_count else 0

    print(
        f"{text_type:<12} {words:<8} {token_count:<8} "
        f"{words_per_token:.2f}"
    )


# 3. Cost estimation function
def estimate_cost(input_tokens, output_tokens, price_in, price_out):
    input_cost = (input_tokens / 1_000_000) * price_in
    output_cost = (output_tokens / 1_000_000) * price_out
    return input_cost + output_cost


# Monthly cost for 1000 chats per day
chats_per_day = 1000
input_tokens_per_chat = 1500
output_tokens_per_chat = 400
days_per_month = 30

monthly_input_tokens = (
    chats_per_day * input_tokens_per_chat * days_per_month
)
monthly_output_tokens = (
    chats_per_day * output_tokens_per_chat * days_per_month
)

# Example prices per 1M tokens
price_in = 0.40
price_out = 1.60

monthly_cost = estimate_cost(
    monthly_input_tokens,
    monthly_output_tokens,
    price_in,
    price_out
)

print("\nCOST ESTIMATION")
print(f"Monthly input tokens: {monthly_input_tokens:,}")
print(f"Monthly output tokens: {monthly_output_tokens:,}")
print(f"Monthly estimated cost: ${monthly_cost:.2f}")


# 4. Context window comparison
print("\nCONTEXT WINDOW CHECK")

for text_type, tokens in token_counts.items():
    fits_8k = tokens <= 8000
    fits_128k = tokens <= 128000

    print(
        f"{text_type}: {tokens} tokens | "
        f"8K: {'Fits' if fits_8k else 'Does not fit'} | "
        f"128K: {'Fits' if fits_128k else 'Does not fit'}"
    )


# 5. Model recommendations
print("\nMODEL RECOMMENDATIONS")
print("Public customer support bot: Gemini")
print("Private on-premise tool: Llama")
print("1. Gemini is suitable for scalable customer support.")
print("2. It can handle user queries and summarization.")
print("3. Llama supports local deployment with open weights.")
print("4. Local deployment helps keep sensitive data inside.")
print("5. The model choice depends on cost, quality and privacy.")
