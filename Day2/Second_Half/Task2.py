
import random
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

# 1. Create toy sequence dataset
def create_data(total=2000, seq_len=6):
    sequences = []
    labels = []

    for _ in range(total // 2):
        digits = random.sample(range(10), seq_len)
        sorted_digits = sorted(digits)

        sequences.append(sorted_digits)
        labels.append(1)

        unsorted_digits = sorted_digits.copy()
        random.shuffle(unsorted_digits)

        while unsorted_digits == sorted_digits:
            random.shuffle(unsorted_digits)

        sequences.append(unsorted_digits)
        labels.append(0)

    return torch.tensor(sequences, dtype=torch.long), torch.tensor(labels)

X, y = create_data()

# Train/test split
X_train, X_test = X[:1600], X[1600:]
y_train, y_test = y[:1600], y[1600:]

train_loader = DataLoader(
    TensorDataset(X_train, y_train),
    batch_size=32,
    shuffle=True
)

test_loader = DataLoader(
    TensorDataset(X_test, y_test),
    batch_size=32
)

# 2. Tiny LSTM model
class TinyLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(10, 16)
        self.lstm = nn.LSTM(16, 32, batch_first=True)
        self.fc = nn.Linear(32, 2)

    def forward(self, x):
        x = self.embedding(x)
        _, (hidden, _) = self.lstm(x)
        return self.fc(hidden[-1])


# 3. Tiny Transformer Encoder (2 layers)
class TinyTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(10, 32)
        self.position = nn.Embedding(6, 32)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=32,
            nhead=4,
            batch_first=True
        )

        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=2
        )

        self.fc = nn.Linear(32, 2)

    def forward(self, x):
        positions = torch.arange(6, device=x.device)
        x = self.embedding(x) + self.position(positions)
        x = self.encoder(x)
        x = x.mean(dim=1)
        return self.fc(x)


# 4. Train and evaluate
def train_model(model, name, epochs=8):
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)

    start = time.time()

    for epoch in range(epochs):
        model.train()

        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()
            predictions = model(batch_x)
            loss = criterion(predictions, batch_y)
            loss.backward()
            optimizer.step()

    training_time = time.time() - start

    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            predictions = model(batch_x).argmax(dim=1)
            correct += (predictions == batch_y).sum().item()
            total += batch_y.size(0)

    accuracy = correct / total

    return accuracy, training_time


# 5. Compare both models
lstm_accuracy, lstm_time = train_model(TinyLSTM(), "LSTM")
transformer_accuracy, transformer_time = train_model(
    TinyTransformer(), "Transformer"
)

print("\nModel Comparison")
print("-" * 48)
print(f"{'Model':<20}{'Accuracy':<12}{'Time (sec)'}")
print("-" * 48)
print(f"{'LSTM':<20}{lstm_accuracy:<12.4f}{lstm_time:.2f}")
print(f"{'Transformer':<20}{transformer_accuracy:<12.4f}{transformer_time:.2f}")
print("-" * 48)

# 6. Four reasons Transformers replaced RNNs
print("\nWhy Transformers replaced RNNs:")
print("1. Parallelism: Process tokens simultaneously during training.")
print("2. Long-range attention: Connect distant tokens directly.")
print("3. Scaling: Train efficiently on large datasets and models.")
print("4. Transfer learning: Pre-trained models adapt to many tasks.")

# 7. Vanishing gradient explanation (4 lines)
print("\nVanishing Gradient Problem:")
print("1. During backpropagation, gradients pass through many layers or steps.")
print("2. Repeated multiplication by small values makes gradients shrink.")
print("3. Earlier layers or time steps learn very slowly.")
print("4. LSTM gates help preserve information over longer sequences.")

# 8. ChatGPT-style text generation for a non-technical manager
manager_explanation = """
ChatGPT-style models write text by repeatedly predicting the next small piece
of text, called a token. First, your prompt is broken into tokens and converted
into numbers the model can understand. The model examines the tokens and their
relationships to learn what context matters. Based on this context, it calculates
probabilities for many possible next tokens. For example, after “The weather is,”
it may assign a high probability to “sunny” and lower probabilities to other words.
It chooses a next token using a selection method, then adds that token to the text
already written. The updated text is sent through the model again to predict
another token. This loop continues until it reaches a stopping condition, such as
a stop token or length limit. The model does not plan and type an entire paragraph
at once; it builds the response piece by piece. Its learned patterns help produce
relevant, fluent responses, but it can still make mistakes.
"""

print("\nChatGPT Text Generation Explanation:")
print(manager_explanation)