# FairAge — Responsible AI Computer Vision Pipeline

FairAge is a Responsible AI computer vision project for age-bucket classification from face images.

The project demonstrates:
- Transfer learning with EfficientNet-B2
- Fairness auditing across race, gender, and intersectional groups
- Grad-CAM explainability
- Safety-first manual fallback policy
- Responsible AI documentation
- Streamlit dashboard for result exploration

This is an academic prototype. It is not intended for autonomous legal age verification, surveillance, identity recognition, or access-control decisions.

## Final Model Performance

| Metric | Result |
|---|---:|
| Model | EfficientNet-B2 |
| Best epoch | 15 |
| Validation samples | 10,954 |
| Validation accuracy | 56.24% |
| Macro F1 | 0.5536 |
| Weighted F1 | 0.5611 |
| Mean absolute age-bin distance | 0.5110 |
| Adjacent age-bin accuracy ±1 | 93.87% |

## Fairness Audit

| Audit | Result |
|---|---:|
| Best race group | East Asian — 58.13% |
| Worst race group | Black — 52.89% |
| Race accuracy gap | 5.24 percentage points |
| Gender accuracy gap | 1.90 percentage points |
| Best intersectional group | East Asian Female — 59.12% |
| Worst intersectional group | Black Female — 49.14% |
| Intersectional gap | 9.98 percentage points |

## Safety Policy

| Policy Metric | Result |
|---|---:|
| Manual fallback rate | 98.97% |
| Assistive adult bucket rate | 1.03% |
| False adult risk count | 1 / 10,954 |
| False adult risk rate | 0.0091% |

## Repository Structure

FairAge_Portfolio/
- app/
- docs/
- notebooks/
- outputs/
- src/
- tests/
- requirements.txt
- README.md

## Tech Stack

Python, PyTorch, Torchvision, EfficientNet-B2, Pandas, NumPy, Scikit-learn, Grad-CAM, Streamlit, pytest.

## How to Run

Install requirements:

pip install -r requirements.txt

Run dashboard:

streamlit run app/streamlit_app.py

## Responsible Use

FairAge must not be used for autonomous legal age verification, identity recognition, surveillance, access control, or high-stakes decisions.
