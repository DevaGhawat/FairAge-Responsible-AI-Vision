# Model Card — FairAge EfficientNet-B2

## Model Details

- Architecture: EfficientNet-B2
- Task: Age-bucket classification
- Classes: 9
- Framework: PyTorch
- Best epoch: 15

## Performance

| Metric | Result |
|---|---:|
| Validation accuracy | 56.24% |
| Macro F1 | 0.5536 |
| Weighted F1 | 0.5611 |
| Adjacent age-bin accuracy ±1 | 93.87% |

## Fairness

- Race accuracy gap: 5.24 percentage points
- Gender accuracy gap: 1.90 percentage points
- Intersectional accuracy gap: 9.98 percentage points
- Lowest intersectional group: Black Female, 49.14% accuracy

## Intended Use

Academic Responsible AI experimentation, fairness auditing, explainability, and safe AI product-design demonstration.

## Prohibited Use

Autonomous legal age verification, surveillance, identity recognition, access control, or high-stakes automated decision-making.
