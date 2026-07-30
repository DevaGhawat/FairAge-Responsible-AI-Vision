# Responsible AI Risk Assessment

## Key Risks and Mitigations

| Risk | Description | Mitigation |
|---|---|---|
| Misclassification | Wrong age bucket prediction | Adjacent-bin evaluation and manual fallback |
| False adult risk | Young person routed to adult path | Conservative confidence policy |
| Bias | Unequal subgroup performance | Race, gender, and intersectional audits |
| Privacy | Facial data is sensitive | No raw images in portfolio repo |
| Explainability gap | Model decisions may be opaque | Grad-CAM visual explanations |
| Over-automation | Treating prediction as final decision | Human review and prohibited-use statement |

## Safety Policy Result

- Manual fallback rate: 98.97%
- Assistive adult bucket rate: 1.03%
- False adult risk: 1 out of 10,954
- False adult risk rate: 0.0091%

## Conclusion

The system is intentionally conservative. It is suitable as a Responsible AI prototype, not as a production legal age-verification system.
