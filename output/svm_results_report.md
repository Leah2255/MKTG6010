# SVM Fan Loyalty Classification — Results Report

## MKTG6010 Term Project 1: AFL Sports Fans' Love of Their Team and Its Impact

---

## 1. Research Background & Objective

The sports industry occupies a substantial and growing part of global economic activity, with fans forming deeply emotional bonds with their teams. For the Sydney Swans, understanding which fans are "die-hard" versus "fair-weather" is critical for membership retention strategy and brand management.

**Research Question:** Can we accurately identify "core die-hard" fans — those who would continue supporting the Sydney Swans even if the team finished last on the AFL ladder — using their emotional investment (Feelings) and trust in club management (Trust)?

This question is strategically important because it enables the Swans to:
- Identify fans whose loyalty is **unconditional** (not tied to on-field performance)
- Understand which **emotional dimensions** drive this unconditional loyalty
- Design targeted engagement strategies for different fan segments

---

## 2. Data & Methodology

### 2.1 Dataset
- **Source:** Sydney Swans fan survey (cleaned in Part 1 — `Sports_Fans_CLEAN.csv`)
- **Analysis sample:** 554 respondents (after removing incomplete responses)

### 2.2 Target Variable
- **Q15.3:** "I would continue to be a member if the Swans came last on the ladder for one or more seasons" (7-point Likert scale)
- **Binarisation:** Score ≥ 6 = **Die-hard** (1), Score < 6 = **Fair-weather** (0)
- **Distribution:** Approximately 59.2% Die-hard, 40.8% Fair-weather

### 2.3 Predictor Variables (26 features)

| Feature Group | Questions | Items | Description |
|---|---|---|---|
| Q10: Positive Feelings | q10a–q10f | 6 | Liking, Respect, Admiration, Esteem, Appreciation, Confidence |
| Q11: Extended Feelings | q11a–q11g | 7 | Acceptance, Trust, Pride, Gratitude, Satisfaction, Security, Faith |
| Q12: Negative Feelings | q12a–q12d | 4 | Indifference, Suspicion, Distrust, Dislike |
| Q13: Trust in Management | q131–q139 | 9 | Information accuracy, Fairness, Trustworthy manner, Cares about members, etc. |

> **Note:** Q13.5 (`q135_inv`) is reverse-coded. Original Q13.5 measures "Swans management is only concerned with promoting their own interests" — a negative item. The reverse-coded version aligns with other trust items so that higher scores = higher trust.

### 2.4 SVM Methodology
Three SVM kernel variants were trained using `sklearn.pipeline.Pipeline` with `StandardScaler` (mandatory for SVM):

1. **Linear SVM** (`LinearSVC`, C=1.0) — provides interpretable coefficients
2. **Polynomial Kernel SVM** (`SVC`, kernel="poly", degree=3) — captures non-linear interactions
3. **RBF Kernel SVM** (`SVC`, kernel="rbf", gamma="scale") — most flexible boundary

**Train/Test Split:** 75/25, `random_state=0` → Training: 415 rows, Test: 139 rows

---

## 3. Results & Interpretation

### 3.1 Model Performance Comparison

| Model | Error Rate | Precision | Sensitivity | Specificity | AUC |
|---|---|---|---|---|---|
| Linear SVM | 0.4317 | 0.5755 | **0.8026** | 0.2857 | 0.6241 |
| Poly SVM | **0.3525** | **0.6484** | 0.7763 | **0.4921** | 0.7112 |
| RBF SVM | 0.3597 | 0.6413 | 0.7763 | 0.4762 | **0.7299** |

**Key observations:**

1. **Best overall classifier: Polynomial SVM** — achieves the lowest error rate (35.25%) and highest precision (64.84%), with a good balance between sensitivity and specificity.

2. **Best AUC: RBF SVM (0.7299)** — indicates the strongest overall discriminative ability when considering all possible classification thresholds. The ROC curve confirms RBF SVM dominates the other variants across most thresholds.

3. **Linear SVM has high sensitivity (80.26%)** but very low specificity (28.57%) — it correctly identifies most die-hard fans but frequently misclassifies fair-weather fans as die-hard. This high false positive rate limits its practical utility.

4. **Non-linear kernels substantially outperform linear** — the ~7 percentage point improvement in error rate from Linear to Poly/RBF suggests the relationship between emotional factors and loyalty is **not purely linear**. Complex interactions between feelings/trust dimensions exist.

### 3.2 Feature Importance Analysis (Linear SVM Coefficients)

The Linear SVM coefficients reveal the **direction and magnitude** of each emotional dimension's influence on the loyalty classification:

#### Top 10 Most Influential Features

| Rank | Feature | Coefficient | Direction |
|---|---|---|---|
| 1 | **Early information** (Q13.3) | −0.7794 | → Fair-weather |
| 2 | **Trustworthy manner** (Q13.4) | +0.5634 | → Die-hard |
| 3 | **Esteem** (Q10d) | +0.3537 | → Die-hard |
| 4 | **Pride** (Q11c) | +0.3343 | → Die-hard |
| 5 | **Respect** (Q10b) | −0.3114 | → Fair-weather |
| 6 | **Acceptance** (Q11a) | +0.2960 | → Die-hard |
| 7 | **Security** (Q11f) | −0.2787 | → Fair-weather |
| 8 | **Not self-interested** (Q13.5 inv) | −0.2657 | → Fair-weather |
| 9 | **Management effort** (Q13.9) | +0.2570 | → Die-hard |
| 10 | **Indifference** (Q12a) | −0.2496 | → Fair-weather |

#### Interpretation of Key Findings

**Trust in Management is the strongest discriminator.** The two largest coefficients belong to Q13 (Trust) items:
- **Early information** (Q13.3: "I can always rely on being informed early enough"): Surprisingly, a *negative* coefficient. Fans who highly value early information disclosure tend to be more "conditional" — their loyalty depends on management transparency. When this expectation is unmet, they are more likely to fall into the fair-weather group.
- **Trustworthy manner** (Q13.4: "Swans management behaves in a trustworthy manner"): Strong *positive* effect. Fans who perceive management as trustworthy are significantly more likely to be die-hard supporters.

**Emotional dimensions that strengthen unconditional loyalty:**
- **Esteem** (Q10d) and **Pride** (Q11c): These deep emotional bonds — feeling elevated and proud of the team — are strong predictors of die-hard status. These are *intrinsic* emotional attachments that transcend on-field performance.
- **Acceptance** (Q11a): The feeling of being accepted by the team/community increases die-hard probability.

**Emotional dimensions associated with conditional (fair-weather) support:**
- **Indifference** (Q12a): As expected, higher indifference scores predict fair-weather status.
- **Security** (Q11f): Interestingly, fans who seek emotional security from the team may be more performance-dependent.

### 3.3 Group Mean Comparison

Die-hard fans consistently score higher on positive feelings (Liking: 5.88 vs 5.38, Pride: 5.67 vs 4.93) and trust items, but notably the *differences* are most pronounced in the features identified as most important by the SVM:
- **Esteem**: Die-hard 5.41 vs Fair-weather 4.74 (gap: +0.67)
- **Pride**: Die-hard 5.67 vs Fair-weather 4.93 (gap: +0.74)
- **Indifference**: Die-hard 1.94 vs Fair-weather 2.62 (gap: −0.68)

---

## 4. Managerial Recommendations

Based on the SVM analysis results, the following actionable recommendations are proposed for Sydney Swans brand management:

### 4.1 Strengthen Trust-Based Engagement
The strongest discriminator is **trust in management**. The Swans should:
- **Maintain transparent and trustworthy communications** — the positive coefficient on "trustworthy manner" means fans who perceive genuine, honest management are more resilient to poor on-field results.
- **Re-evaluate information timing strategies** — the negative coefficient on "early information" suggests that fans with high expectations for information disclosure may become disappointed when expectations are unmet. Rather than promising "early" information, focus on *reliable and accurate* communication.

### 4.2 Cultivate Deep Emotional Bonds
**Esteem and Pride** are key drivers of unconditional loyalty:
- **Create pride-building experiences** — highlight the team's community contributions, historical legacy, and cultural significance beyond just match results.
- **Develop "member esteem" programmes** — exclusive events, recognition ceremonies, and personalised communications that make fans feel valued and part of something bigger than the match day result.

### 4.3 Segment-Based Retention Strategy
The SVM classification enables a two-tier approach:
- **Die-hard segment (~59%):** These fans are your anchor. Focus on deepening engagement (premium membership tiers, early-access experiences, community ambassadorship roles). They are unlikely to churn based on performance alone.
- **Fair-weather segment (~41%):** These fans are at risk during losing seasons. Deploy proactive retention campaigns during poor performance periods — emphasise non-performance value propositions (family entertainment, social events, community belonging).

### 4.4 Address Indifference as an Early Warning Signal
**Indifference** (Q12a) is a significant predictor of fair-weather status. The Swans should:
- **Monitor indifference indicators** through periodic sentiment surveys.
- **Design re-engagement campaigns** targeting fans showing increasing indifference — personalised outreach, surprise-and-delight initiatives, and exclusive behind-the-scenes content.

---

## 5. Limitations & Future Research

### 5.1 Limitations

1. **Cross-sectional data:** The survey captures fan attitudes at a single point in time. We cannot establish **causal relationships** between emotional factors and loyalty — the results show associations, not causation.

2. **Self-reported measures:** All variables rely on self-reported Likert scales, which are subject to social desirability bias (fans may over-report positive feelings) and common method variance.

3. **Binary classification threshold:** Setting the die-hard threshold at q153 ≥ 6 is somewhat arbitrary. Different thresholds would produce different class distributions and potentially different feature importances.

4. **Moderate model performance:** The best AUC of 0.7299 (RBF SVM) indicates a reasonable but not exceptional ability to distinguish the two groups. The 26 emotional/trust features explain a meaningful portion of loyalty variation but cannot fully capture all the factors that determine a fan's commitment (e.g., geographic proximity, family tradition, social networks).

5. **Sample representativeness:** The survey was administered to existing Swans members/fans, so results may not generalise to lapsed members or the broader sporting public.

### 5.2 Future Research Directions

1. **Longitudinal tracking:** Conducting the same survey across multiple seasons — including seasons with varying team performance — would enable causal analysis and allow measurement of actual loyalty behaviour (did they really renew?).

2. **Additional predictors:** Including demographic variables (age, income, household status), behavioural data (game attendance frequency, merchandise spending), and social media engagement could substantially improve model performance.

3. **Ensemble methods:** Combining SVM with other ML techniques (Random Forest, Gradient Boosting) in an ensemble framework may yield higher prediction accuracy.

4. **Qualitative insights:** Complementing the quantitative SVM analysis with in-depth interviews of die-hard and fair-weather fans would provide richer understanding of the emotional mechanisms driving unconditional loyalty.

---

## Appendix: Model Output Files

| File | Description |
|---|---|
| `svm_fan_loyalty.ipynb` | Full Python code with all models and visualisations |
| `svm_model_comparison.csv` | Performance metrics for all three SVM variants |
| `svm_feature_importance.csv` | Linear SVM coefficients for all 26 features |
| `fig_target_distribution.png` | Target variable distribution chart |
| `fig_correlation_heatmap.png` | Feature correlation heatmap |
| `fig_linear_svm_coefficients.png` | Feature coefficient bar chart |
| `fig_linear_svm_confusion.png` | Linear SVM confusion matrix |
| `fig_model_comparison.png` | Model comparison bar chart |
| `fig_confusion_comparison.png` | Side-by-side confusion matrices |
| `fig_roc_curves.png` | ROC curve comparison |
| `fig_group_mean_comparison.png` | Group mean score comparison |
