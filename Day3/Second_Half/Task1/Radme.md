# Task 1: Chain-of-Thought and Sampling

## 1. Chain-of-Thought vs Normal Prompting

**Objective:** Compare the accuracy of five word problems using normal prompting and "Think step by step" prompting.

### Experiment Results

| Prompting Method | Correct Answers | Accuracy |
|---|---:|---:|
| Normal | 5/5 | 100% |
| Think step by step | 5/5 | 100% |

**Observation:**
- Both methods achieved 100% accuracy.
- Normal prompting generated shorter answers.
- Think step by step generated more detailed explanations.
- Chain-of-Thought did not improve accuracy for these simple problems.

## 2. Temperature Experiment

**Objective:** Run the same creative prompt five times at different temperature settings.

**Creative Prompt:**

"Write a short creative story about a robot that discovers a tiny garden on Mars. Keep it around 80 words."

### Experiment Results

| Temperature | Number of Runs | Observed Variation |
|---|---:|---|
| 0 | 5 | Very low variation. Most outputs were nearly identical. |
| 0.7 | 5 | Moderate variation in wording, character descriptions and story details. |
| 1.2 | 5 | Higher variation in character names, storytelling style and creative details. |

**Observation:**
- Temperature 0 produced consistent and repetitive responses.
- Temperature 0.7 generated moderately creative variations.
- Temperature 1.2 produced more diverse and less predictable stories.

## 3. Top-p Experiment

**Objective:** Compare top-p values of 0.3 and 0.95 using the same creative prompt.

**Temperature:** 0.7 (fixed)

### Experiment Results

| Top-p | Number of Runs | Observed Variation |
|---|---:|---|
| 0.3 | 5 | Outputs were similar, with repeated story structures and small changes. |
| 0.95 | 5 | More variation in story details, garden descriptions, character names and events. |

**Observation:**
- Top-p 0.3 produced more focused and similar outputs.
- Top-p 0.95 allowed more creative variation in the generated stories.

## 4. Recommended Settings

The following are suggested starting settings for different tasks.

| Task | Temperature | Top-p |
|---|---:|---:|
| Extraction | 0–0.2 | 0.3–0.5 |
| Summarisation | 0.2–0.4 | 0.8–0.95 |
| Brainstorming | 0.7–1.0 | 0.9–0.95 |

## 5. When is Chain-of-Thought a Waste of Tokens?

Chain-of-Thought can be unnecessary for:

- Simple factual questions.
- Basic data extraction.
- Simple classification tasks.
- Straightforward calculations.
- Tasks that require only short answers.

**Reason:** It can increase response length, token usage and processing time without improving accuracy for simple tasks.

## 6. Conclusion

Both Normal and Chain-of-Thought prompting achieved 100% accuracy in the five word problems. Increasing the temperature produced more creative variations in the generated stories. Similarly, top-p 0.95 produced more variation than top-p 0.3 in this experiment. Lower sampling settings are useful starting points for focused tasks, while higher settings can help generate creative ideas.