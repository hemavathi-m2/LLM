import numpy as np
import matplotlib.pyplot as plt
from transformers import pipeline

# 1. Single-head self-attention
X = np.array([
    [1, 0, 1, 0],
    [0, 1, 0, 1],
    [1, 1, 0, 0],
    [0, 0, 1, 1]
], dtype=float)

Q, K, V = X, X, X
scores = Q @ K.T / np.sqrt(Q.shape[1])

scores -= scores.max(axis=1, keepdims=True)
weights = np.exp(scores) / np.exp(scores).sum(axis=1, keepdims=True)

output = weights @ V

print("Attention weights (4x4):")
print(np.round(weights, 3))
print("Row sums:", np.round(weights.sum(axis=1), 3))


# 2. Multi-head attention (2 heads)
np.random.seed(42)
Wq, Wk, Wv, Wo = [np.random.rand(4, 4) for _ in range(4)]

Q, K, V = X @ Wq, X @ Wk, X @ Wv

heads = []
for i in range(2):
    q, k, v = Q[:, i*2:(i+1)*2], K[:, i*2:(i+1)*2], V[:, i*2:(i+1)*2]
    s = q @ k.T / np.sqrt(2)
    s -= s.max(axis=1, keepdims=True)
    a = np.exp(s) / np.exp(s).sum(axis=1, keepdims=True)
    heads.append(a @ v)

multi_head = np.concatenate(heads, axis=1)
projected = multi_head @ Wo

print("\n2-Head Output Shape:", projected.shape)


# 3. Sinusoidal positional encoding (10 positions, 8 dimensions)
pos = np.arange(10)[:, None]
dim = np.arange(8)[None, :]

angle = pos / (10000 ** (2 * (dim // 2) / 8))
encoding = np.where(dim % 2 == 0, np.sin(angle), np.cos(angle))

plt.imshow(encoding, cmap="viridis", aspect="auto")
plt.xlabel("Embedding Dimension")
plt.ylabel("Position")
plt.title("Sinusoidal Positional Encoding")
plt.colorbar()
plt.savefig("Week 4 Assessment\\Task 3\\task3_graph.png")
plt.show()


# 4. Hugging Face BERT Fill-Mask
bert = pipeline("fill-mask", model="bert-base-uncased")
print("\nBERT Fill-Mask:")
print(bert("AI is [MASK] for the future.", top_k=3))


# 5. Hugging Face GPT-2 Text Generation
gpt = pipeline("text-generation", model="gpt2")
print("\nGPT-2 Text Generation:")
print(gpt("Transformers are", max_new_tokens=30, do_sample=False))


# 6. Transformer Concepts
print("\nTransformer Concepts:")
print("1. Encoder-only models understand input text and are used for classification.")
print("2. Decoder-only models generate text one token at a time.")
print("3. Encoders use bidirectional attention to understand context.")
print("4. Decoders use causal attention to predict the next token.")
print("5. Transformers process tokens in parallel during training.")
print("6. Transformers handle long-range dependencies better and train faster than RNNs.")