# Task 2 – Few-Shot Prompting

## Objective
To understand Few-Shot Prompting by providing examples to an LLM and evaluating its classification accuracy.

## Model Used
- Model: Llama 3.2
- Tool: Ollama
- Language: Python
- Test Samples: 10 Customer Support Tickets

## Experiments

The following experiments were performed:

1. Few-Shot Prompting with 2 examples.
2. Few-Shot Prompting with 3 examples.
3. Few-Shot Prompting with 5 examples.
4. Changed the order of 5 examples.
5. Introduced one incorrect example among 5 examples.

The examples included ambiguous customer support tickets to test the model's classification ability.

## Results

| Examples | Accuracy | Tokens per call |
|---|---:|---:|
| 2 Examples | 60% | 143.3 |
| 3 Examples | 60% | 167.3 |
| 5 Examples | 90% | 225.3 |
| 5 Examples – Reversed Order | 70% | 225.3 |
| 5 Examples – One Wrong Label | 70% | 225.3 |

## Observations

- 2 examples achieved 60% accuracy.
- 3 examples also achieved 60% accuracy.
- 5 examples achieved the highest accuracy of 90%.
- Changing the example order reduced accuracy to 70%.
- Introducing one incorrect example reduced accuracy to 70%.

## Best Number of Examples

Five examples provided the best result with 90% accuracy and an average of 225.3 tokens per call.

Although it required more tokens, the improvement in accuracy made five examples the best choice in this experiment.

## When Few-Shot Prompting Is Better Than Zero-Shot

1. Few-shot prompting is better when the task requires specific examples to guide the model.
2. It helps improve accuracy in ambiguous or complex classification tasks.
3. It is useful when the model needs to follow a particular output format or pattern.
4. It provides better task-specific guidance when relevant examples are available.

## Conclusion

Few-Shot Prompting helps a language model understand a task through examples. In this experiment, five examples achieved the highest accuracy. The experiment also showed that example order and incorrect examples can influence model predictions. However, increasing the number of examples also increases token usage.