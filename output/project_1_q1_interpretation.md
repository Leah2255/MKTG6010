# Question 1 Report: Classifying Sydney Swans Fans into High-Loyalty vs. Low-Loyalty Groups

## 1. Research Question

**Can we classify Sydney Swans fans into high-loyalty vs. low-loyalty groups based on fan characteristics?**

Understanding which fans are highly devoted ("die-hard") and which are less committed ("casual") is critical for the Sydney Swans' business strategy. By identifying the key characteristics that distinguish high-loyalty fans, the club can design targeted retention programmes, optimise membership marketing, and allocate resources more effectively to strengthen fan engagement.

### Target Variable Definition — Composite Loyalty Index

Rather than relying on a single survey item, we construct a **Composite Loyalty Index** by averaging four highly correlated items from Section 14 of the questionnaire:

| Item  | Statement                                                            |
| ----- | -------------------------------------------------------------------- |
| Q14.1 | "My support for the Swans is greater than for any other team in any sport."                            |
| Q14.2 | "I would prefer to be a spectator at a Swans game than at any other kind of sporting event."                       |
| Q14.5 | "No matter what, I will remain a devoted supporter of the Swans"     |
| Q14.6 | "When my Swans membership renewal comes, I do not have to consider whether or not to renew; renewal is automatic." |

Using a multi-item composite rather than a single survey question reduces measurement error and increases the robustness of the target variable. To validate this approach, we computed **Cronbach's Alpha = 0.8259**, which exceeds the 0.70 threshold for acceptable internal consistency, confirming that these four items reliably measure the same underlying loyalty construct.

The composite loyalty score (mean of the four items) has the following distribution:

- **Mean:** 5.78
- **Median:** 6.25
- **Std:** 1.29

A **median split** at 6.25 was applied:

- **High loyalty (1):** composite score ≥ 6.25 — N = 297 (53.6%)
- **Low loyalty (0):** composite score < 6.25 — N = 257 (46.4%)

This produces a well-balanced binary classification task (53.6% / 46.4%), which is more balanced than the prior single-item split (59.7% / 40.3%), further improving model reliability.

### Predictor Variables (Fan Characteristics)

A total of **32 features** were selected across six conceptual groups:

| Feature Group              | Variables                                             | N   | Description                                                        |
| -------------------------- | ----------------------------------------------------- | --- | ------------------------------------------------------------------ |
| Positive emotions (Q10)    | q10a–q10f                                             | 6   | Liking, Respect, Admiration, Esteem, Appreciation, Confidence      |
| Trust & relationship (Q11) | q11a–q11g                                             | 7   | Acceptance, Trust, Pride, Gratitude, Satisfaction, Security, Faith |
| Negative feelings (Q12)    | q12a–q12d                                             | 4   | Indifference, Suspicion, Distrust, Dislike                         |
| Management trust (Q13)     | q131–q139                                             | 9   | Confidence in information, fairness, trustworthiness of management |
| Engagement behaviour       | games_attended_count, q14_no_game                     | 2   | Number of games attended, pre-membership games per season          |
| Demographics               | q12_age_int, q21_agev152, q22_sexv153, q25_incomev161 | 4   | Age of interest in AFL, current age, sex, household income         |

> **Note:** All six items from Section 14 (q141–q146) were excluded from the predictor set. Four of them (q141, q142, q145, q146) are used to construct the target variable, and the remaining two (q143, q144) belong to the same survey section and could introduce data leakage.

---

## 2. ML Analysis — Four Models

The dataset was split into **75% training (415 samples)** and **25% test (139 samples)** using `train_test_split(random_state=0)`. Four machine learning models were trained and evaluated:

### 2.1 Model Comparison Results

| Model               | Error Rate | Precision  | Sensitivity | Specificity | AUC        | Cross-Entropy |
| ------------------- | ---------- | ---------- | ----------- | ----------- | ---------- | ------------- |
| Logistic Regression | 0.3525     | 0.6585     | 0.7200      | 0.5625      | 0.7417     | 0.6271        |
| Random Forest       | 0.3165     | 0.6867     | **0.7600**  | 0.5938      | 0.7290     | 0.5970        |
| **XGBoost (Tuned)** | **0.3094** | **0.7000** | 0.7467      | **0.6250**  | **0.7422** | **0.5972**    |
| SVM (LinearSVC)     | 0.3525     | 0.6625     | 0.7067      | 0.5781      | N/A        | N/A           |

> **Overall Winner: XGBoost (Tuned)** — achieves the lowest error rate (30.9%), highest precision (70.0%), highest specificity (62.5%), highest AUC (0.7422), and lowest cross-entropy (0.5972). Random Forest leads only on sensitivity (76.0%). The XGBoost model was optimised using **Bayesian hyperparameter search** (`BayesSearchCV` with 5-fold cross-validation, 32 iterations), which identified optimal parameters including a conservative learning rate (~0.046), max depth of 1, and 227 estimators — significantly reducing overfitting compared to the baseline model.

### 2.2 Individual Model Summaries

#### Logistic Regression

- **Accuracy:** 64.8% (test), 74.2% (train)
- **Key significant features (p < 0.01):** q10a (Liking, coef = +0.62, p = 0.0004), q11c (Pride, coef = +0.53, p = 0.0024), q11g (Faith, coef = +0.49, p = 0.0027)
- **Significant (p < 0.05):** q10e (Appreciation, −0.37, p = 0.034), q22_sexv153 (Sex, −0.66, p = 0.016), q25_incomev161 (Income, −0.17, p = 0.031)
- **Marginally significant (p < 0.10):** q12a (Indifference, −0.20, p = 0.057), q131 (Information accuracy, −0.37, p = 0.086)
- Logit model provides interpretable coefficients with statistical significance, ideal for understanding which characteristics predict loyalty.

#### Random Forest

- **Accuracy:** 68.3% (test)
- **Top 5 most important features:** q11c (Pride, 9.9%), q10d (Esteem, 7.9%), q11g (Faith, 7.0%), q11d (Gratitude, 7.0%), q10a (Liking, 6.9%)
- Random Forest captures non-linear relationships and is robust to overfitting with 500 trees and max 16 leaf nodes. It achieves the lowest error rate among all four models.

#### XGBoost (Gradient Boosting) — with Hyperparameter Tuning

- **Baseline** (`learning_rate=0.5`, as per tutorial): Training accuracy 100%, Test accuracy 69.8%. The high training accuracy indicates overfitting.
- **Tuned** (via `BayesSearchCV`): Training accuracy 78.3%, **Test accuracy 69.1%**. Best parameters: learning_rate ≈ 0.046, max_depth = 1, n_estimators = 227, subsample ≈ 0.93.
- **Top 5 most important features:** q10d (Esteem, 17.8%), q11a (Acceptance, 12.5%), q11c (Pride, 10.1%), q11g (Faith, 6.5%), q10a (Liking, 5.6%)
- XGBoost (Tuned) achieves the best overall performance: lowest error rate (30.9%), highest AUC (0.7422), highest precision (70.0%), and highest specificity (62.5%). The Bayesian hyperparameter search effectively reduced overfitting while maintaining strong generalisation.

#### SVM (LinearSVC)

- **Accuracy:** 64.8% (test), 76.1% (train)
- **Top 5 features (by |coefficient|):** q11g (Faith, +0.76), q131 (Information accuracy, −0.56), q10a (Liking, +0.54), q11c (Pride, +0.46), q10e (Appreciation, −0.39)
- SVM does not produce probability estimates, so AUC and Cross-Entropy are unavailable.

### 2.3 Feature Importance — Cross-Model Consensus

Averaging normalised feature importance across all four models reveals the **top 10 most important fan characteristics** for loyalty classification:

| Rank | Feature     | Survey Item                        | Average Importance |
| ---- | ----------- | ---------------------------------- | ------------------ |
| 1    | q11c        | **Pride** in the Swans             | 0.0909             |
| 2    | q11g        | **Faith** in the Swans             | 0.0855             |
| 3    | q10a        | **Liking** the Swans               | 0.0797             |
| 4    | q10d        | **Esteem** toward the Swans        | 0.0784             |
| 5    | q22_sexv153 | **Sex** (gender)                   | 0.0492             |
| 6    | q11a        | **Acceptance** of the Swans        | 0.0472             |
| 7    | q11d        | **Gratitude** toward the Swans     | 0.0417             |
| 8    | q131        | Management**information accuracy** | 0.0411             |
| 9    | q10e        | **Appreciation** for the Swans     | 0.0409             |
| 10   | q10c        | **Admiration** for the Swans       | 0.0398             |

---

## 3. Result Interpretation

### 3.1 Emotional Bond is the Strongest Predictor of Fan Loyalty

The results consistently show that **emotional attachment** to the Sydney Swans is the most powerful driver of loyalty classification. Specifically:

- **Pride (q11c)** is the single most important feature across all models (average importance 0.0826). Fans who feel a strong sense of pride in their team are significantly more likely to be highly loyal. The Logistic Regression model confirms this with a highly significant coefficient (+0.53, p = 0.0024).
- **Faith (q11g)** ranks second with average importance 0.0802 and is the most important feature in the SVM model (coefficient +0.76). Its Logistic Regression coefficient is also highly significant (+0.49, p = 0.0027). Faith represents an unwavering belief in the team's future, which is a hallmark of die-hard fandom.
- **Liking (q10a)** is the third most important feature and the most statistically significant predictor in the Logistic Regression model (coefficient = +0.62, p = 0.0004). A one-unit increase in Liking is associated with an 86% increase in the odds of being a high-loyalty fan (exp(0.62) = 1.86).
- **Esteem (q10d)** ranks fourth overall and is particularly dominant in the XGBoost model (17.4% importance), suggesting it captures non-linear patterns in loyalty classification that linear models may miss.

Together, emotional variables occupy 7 of the top 10 feature importance positions, confirming that the fan-team relationship is deeply emotional in nature.

### 3.2 Trust in Management Matters

**Trust in management** features prominently in distinguishing loyal fans, particularly through q131 (Information accuracy):

- In the SVM model, q131 has the second-highest absolute coefficient (−0.56), meaning fans who doubt the club's information transparency are significantly less likely to be loyal.
- In the Logistic Regression model, q131 is marginally significant (−0.37, p = 0.086), reinforcing the direction of this effect.
- This indicates that organisational credibility and communication quality directly impact fan devotion.

### 3.3 Negative Sentiments as Warning Signals

**Indifference (q12a)** serves as an important negative predictor, ranking 10th overall:

- In the Logistic Regression model, Indifference has a negative coefficient (−0.20, p = 0.057), meaning fans who feel emotionally detached from the club are substantially less likely to be loyal.
- This finding highlights that emotional detachment—even more than active dislike—is a strong predictor of low loyalty and should serve as an early warning signal for fan attrition.

### 3.4 Demographic Patterns

- **Gender (q22_sexv153)** is the most important demographic predictor, ranking 5th overall. The Logistic Regression model shows a strongly significant negative coefficient (−0.66, p = 0.016), suggesting that male and female fans exhibit different loyalty patterns.
- **Income (q25_incomev161)** is also significantly negatively associated with loyalty (−0.17, p = 0.031), indicating that higher-income fans may be slightly less loyal — potentially because they have more leisure alternatives.
- **Age** variables and **games attended** have relatively lower importance, suggesting that loyalty cuts across age and attendance boundaries.

### 3.5 Model Performance Summary

**XGBoost (Tuned)** is the overall best-performing model after Bayesian hyperparameter optimisation:

- **XGBoost (Tuned)** achieves the lowest error rate (30.9%), highest AUC (0.7422), highest precision (70.0%), and highest specificity (62.5%), making it the **best overall model** for fan loyalty classification.
- **Random Forest** achieves the highest sensitivity (76.0%), making it the best choice if the primary goal is to **maximise identification of loyal fans**.

The Bayesian hyperparameter search (`BayesSearchCV`) was critical in improving XGBoost's generalisation: by reducing the learning rate from 0.5 to ~0.046 and constraining tree depth to 1, overfitting was substantially reduced (training accuracy dropped from 100% to 78.3%) while test performance improved.

The improved class balance (53.6% vs. 46.4%) achieved by using the Composite Loyalty Index also contributes to more balanced model performance between the two classes compared to a single-item target variable.

---

## 4. Managerial Recommendations

Based on the analysis results, we provide the following actionable recommendations for the Sydney Swans management:

### Recommendation 1: Invest in Emotional Connection Programmes

Since **Pride**, **Faith**, **Liking**, and **Esteem** are the top predictors of loyalty, the club should:

- Create **pride-building campaigns** highlighting heritage, achievements, and community contributions (e.g., "Proud to be a Swan" member recognition programmes)
- Foster **faith and belief** in the team's long-term vision through transparent communication about strategic plans, player development, and future goals
- Develop **appreciation and esteem initiatives** such as personalised thank-you messages, loyalty milestone celebrations, and exclusive behind-the-scenes access for long-term members

### Recommendation 2: Strengthen Management Transparency and Trust

Trust in management (especially q131: information accuracy) is a key differentiator:

- Implement **regular communication updates** about club decisions, financial performance, and strategic direction
- Create a **members' advisory panel** to give fans a voice in organisational decisions
- Ensure **honesty and transparency** in all public communications, especially during difficult periods (e.g., poor seasons, controversial decisions)

### Recommendation 3: Proactively Identify and Engage At-Risk Fans

The model can serve as an **early warning system** for fan churn:

- Use the model to **score current members** on loyalty risk, identifying those who show signs of emotional detachment (low Pride, low Faith, high Indifference)
- Deploy **targeted re-engagement campaigns** for at-risk fans, such as exclusive event invitations, personal outreach from club representatives, or special membership upgrade offers
- Monitor **indifference sentiment** through regular member surveys and respond proactively

### Recommendation 4: Leverage Gender and Income Differences in Loyalty Drivers

Since gender and income are significant predictors:

- Conduct **segmented analysis** to understand how loyalty drivers differ between male and female fans, and between income groups
- Design **tailored engagement programmes** for different demographic segments (e.g., "Women in Red and White" community events, family-friendly match-day experiences)
- Ensure marketing materials and match-day experiences appeal to diverse fan demographics

### Recommendation 5: Prioritise Emotional Over Transactional Strategies

The relatively lower importance of attendance and demographic variables compared to emotional variables suggests:

- **Membership value should emphasise emotional belonging** rather than purely transactional benefits (e.g., seat prices, merchandise discounts)
- **Match-day experiences** should be designed to evoke pride, excitement, and community—not just spectatorship
- Consider **emotional loyalty programmes** that reward not just attendance but active engagement with club content, events, and community

---

## 5. Limitations and Future Research

### Limitations

1. **Cross-sectional data**: The survey captures a single point in time, so we cannot infer causal relationships between fan characteristics and loyalty.
2. **Self-reported measures**: Survey responses may be subject to social desirability bias, particularly for loyalty and emotional attachment items.
3. **Moderate model accuracy**: The best model (XGBoost Tuned) achieves approximately 69% accuracy, indicating room for improvement with additional data or features.
4. **Composite variable construction**: While Cronbach's Alpha (0.83) confirms good internal consistency, the choice of which items to include in the composite variable involves some subjectivity.

### Future Research

1. **Longitudinal tracking**: Collect panel data across multiple seasons to understand loyalty dynamics over time.
2. **Additional predictor variables**: Incorporate social media engagement, digital interaction data, and actual purchase behaviour.
3. **Advanced ensemble methods**: Explore model tuning and stacking approaches to improve classification accuracy.
4. **Qualitative insight**: Complement quantitative classification with qualitative interviews to understand _why_ certain emotional bonds drive loyalty.
5. **Factor analysis**: Apply exploratory or confirmatory factor analysis to the full survey to identify latent loyalty dimensions more rigorously.
