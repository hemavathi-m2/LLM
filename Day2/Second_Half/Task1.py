import numpy as np
import matplotlib.pyplot as plt

# Positional encoding settings
positions = 10
dimensions = 8

# Create positional encoding matrix
pos_encoding = np.zeros((positions, dimensions))

pos = np.arange(positions)[:, np.newaxis]
dim = np.arange(dimensions)[np.newaxis, :]

angle_rates = 1 / np.power(10000, (2 * (dim // 2)) / dimensions)
angles = pos * angle_rates

# Apply sine to even dimensions and cosine to odd dimensions
pos_encoding[:, 0::2] = np.sin(angles[:, 0::2])
pos_encoding[:, 1::2] = np.cos(angles[:, 1::2])

# Plot heatmap
plt.figure(figsize=(8, 5))
plt.imshow(pos_encoding, cmap="coolwarm", aspect="auto")
plt.colorbar(label="Encoding Value")
plt.xlabel("Dimension")
plt.ylabel("Position")
plt.title("Sinusoidal Positional Encoding (10 × 8)")
plt.xticks(range(dimensions))
plt.yticks(range(positions))
plt.tight_layout()
plt.savefig(r"C:\Users\Admin\Desktop\LLM\Day 2\Task3.png", dpi=300)
plt.show()


# Using Hugging Face to visualize positional encoding

from transformers import pipeline

# BERT fill-mask example
fill_mask = pipeline("fill-mask", model="bert-base-uncased")

masked_sentence = "The capital of France is [MASK]."
bert_result = fill_mask(masked_sentence, top_k=1)

print("BERT Fill-Mask:")
print(bert_result[0]["sequence"])
print("Predicted word:", bert_result[0]["token_str"])


# GPT-2 text-generation example
text_generator = pipeline("text-generation", model="gpt2")

prompt = "Artificial intelligence is"

gpt_result = text_generator(
    prompt,
    max_new_tokens=20,
    do_sample=False,
    pad_token_id=50256
)

print("\nGPT-2 Text Generation:")
print(gpt_result[0]["generated_text"])



# Why word order would be lost without positional encoding ?

# 1.Self-attention processes tokens by comparing their relationships, but it does not inherently understand their order.
# 2.Without positional encoding, sentences with the same words in different orders may have similar representations.
# 3.Positional encoding adds information about each token's position in the sentence.
# 4.It helps the Transformer understand word order and capture the correct meaning of a sentence.