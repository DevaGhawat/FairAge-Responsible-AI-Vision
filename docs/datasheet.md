# Dataset Datasheet

The project uses FairFace-style age, race, and gender annotations.

## Target

The model predicts one of nine age buckets:

0-2, 3-9, 10-19, 20-29, 30-39, 40-49, 50-59, 60-69, more than 70.

## Sensitive Attributes

Race and gender are used only for fairness auditing, not as prediction targets.

## Limitations

- Age is visually ambiguous.
- Age buckets are ordinal, not exact ages.
- Facial data is sensitive.
- Race and gender labels are simplified categories.
- Image quality, pose, lighting, and demographic variation affect performance.

## Responsible Handling

The portfolio repository excludes raw face images and model checkpoints.
