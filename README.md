# liquidity-stress-research
# Predicting Short-Horizon Liquidity Stress

## The best thing I've built

The best thing I've built is a machine-learning based early-warning system for predicting liquidity stress in banks one quarter before it happens.

I built this project with a friend because we were interested in a practical question: **can we identify when a bank is becoming vulnerable before the problem actually shows up as a crisis?**

We worked with quarterly FFIEC Call Report data from 2001–2009 and developed a measure of liquidity stress using three signals: deterioration in liquidity buffers, an increase in the loan-to-deposit ratio, and deposit outflows. A bank was classified as stressed when at least two of these conditions occurred in the following quarter.

My main contribution was building the empirical pipeline. I worked on collecting and curating the raw data, feature engineering, implementing the multi-signal stress definition, and designing the preprocessing so that information from the future could not leak into the training data.

I then implemented and compared four models:

- Baseline Logistic Regression
- Extended Logistic Regression with nonlinear and interaction terms
- Random Forest
- Gradient Boosting

What I found most interesting was comparing these models as a progression rather than simply picking the most complicated one. I wanted to see whether allowing the models to capture nonlinear relationships actually added useful information over a traditional financial model.

On the main out-of-sample evaluation covering the 2007–2009 financial crisis, gradient boosting achieved an **AUC of 0.755**, compared with **0.677 for the baseline logistic model**. At a supervisory alert threshold of 0.05, it identified **49.3% of stressed institutions**, compared with **28.1% for the baseline model**.

The most interesting finding was that the improvement wasn't just about model complexity. The analysis suggested that interactions between funding leverage and liquidity buffers were important for identifying vulnerable banks.

I also worked on the model evaluation and robustness analysis, including temporal splits, probability calibration, permutation feature importance, bootstrap confidence intervals, and statistical comparison of model AUCs.

The biggest thing I learned from this project is that building a useful ML system is about much more than training a model. The problem definition, data construction, prevention of leakage, evaluation strategy, and interpretation of the results all matter.

That's why this is the project I'd choose as the single best thing I've built.

## My Contribution

I worked primarily on the implementation and empirical side of the project.

My contributions included:

- Designing and implementing the multi-signal liquidity-stress definition
- Implementing all four model specifications
- Preventing look-ahead bias in preprocessing and threshold construction
- Conducting statistical testing and permutation-importance analysis
- Co-writing the methodology and results sections

## Dataset

The final analysis contains **278,572 bank-quarter observations** from FFIEC Call Reports covering 2001–2009.

Primary temporal split:

- Training: 2001–2006
- Testing: 2007–2009

Second robustness split:

- Training: 2001–2005
- Testing: 2006–2009

## Results

| Model | AUC | Recall |
|---|---:|---:|
| Baseline Logistic Regression | 0.6772 | 0.281 |
| Extended Logistic Regression | 0.7169 | 0.358 |
| Random Forest | 0.7520 | 0.491 |
| Gradient Boosting | **0.7545** | **0.493** |

## Key Finding

The main finding was that short-horizon liquidity stress is better captured by **nonlinear interactions within a bank's balance sheet** than by treating individual financial ratios as independent additive predictors.

In particular, the interaction between funding leverage and liquidity buffers contained useful predictive information.

The project is predictive rather than causal: the results do not claim that leverage causes liquidity stress. Instead, they show that balance-sheet interactions can provide useful information for predicting future stress.

## What I Learned

This project changed how I approach ML problems.

The hardest part was deciding what the prediction problem should actually look like, making sure the model only had access to information available at the time of prediction, and figuring out whether the patterns it learned made sense.

It made me much more interested in building ML systems around real-world problems rather than treating model accuracy as the end goal.



`paper.pdf`**Nonlinear Balance Sheet Fragility and the Prediction of Short-Horizon Liquidity Stress**
