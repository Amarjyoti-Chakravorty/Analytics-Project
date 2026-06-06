[README.md](https://github.com/user-attachments/files/28658864/README.md)
# Unlocking Behavioral Intelligence in Airline Loyalty Programs

A complete data science project for an airline loyalty program: predicting which members are about to stop flying, grouping members into meaningful segments, exposing a blind spot in how the airline measures customer value, and turning all of it into an interactive dashboard a manager can actually use.

This README walks through the whole project end to end — every major decision, why it was made, and what was found.

---

## Table of Contents

1. [The Business Problem](#1-the-business-problem)
2. [The Data](#2-the-data)
3. [Cleaning the Data](#3-cleaning-the-data)
4. [Defining Churn](#4-defining-churn)
5. [Avoiding Data Leakage](#5-avoiding-data-leakage)
6. [Feature Engineering](#6-feature-engineering)
7. [Building the Churn Model](#7-building-the-churn-model)
8. [Customer Segmentation](#8-customer-segmentation)
9. [The CLV Blind Spot](#9-the-clv-blind-spot)
10. [Value × Risk: Who to Save First](#10-value--risk-who-to-save-first)
11. [Retention Strategy](#11-retention-strategy)
12. [The Dashboard](#12-the-dashboard)
13. [How to Run](#13-how-to-run)
14. [Tech Stack](#14-tech-stack)
15. [Limitations](#15-limitations)

---

## 1. The Business Problem

Airlines run loyalty programs to keep customers flying with them. But these programs have a quiet weakness: members often stop flying without ever cancelling their membership. They simply drift away. Because nothing formally happens, the airline does not notice until much later, by which point the customer is gone.

The airline already tracks Customer Lifetime Value (CLV) — a number representing how much a member has spent over time. The problem is that CLV only looks backward. It tells the airline who has been valuable in the past, but says nothing about who is quietly disengaging right now and is about to leave.

The goal of this project is to build a forward-looking system that:

- Identifies members who are likely to stop flying soon, early enough to act.
- Groups members into clear segments so they can be treated differently.
- Checks whether the existing CLV metric is telling the full story.
- Recommends specific retention actions, and delivers everything in a dashboard a non-technical manager can use.

---

## 2. The Data

The project uses four files:

- **Customer Loyalty History** — one row per member, containing demographics (country, province, city, gender, education, salary, marital status), loyalty card tier, CLV, enrollment date, and cancellation date if the member cancelled.
- **Customer Flight Activity** — a monthly log of each member's activity (flights taken, distance flown, points earned, points redeemed). This is the behavioral data, and it covers the years 2017 and 2018.
- **Calendar** — a simple date lookup table.
- **Data Dictionary** — definitions of every field.

The two important files are the loyalty history (static information about each member) and the flight activity (how each member behaved over time). Linking them by the loyalty number is what makes the analysis possible.

---

## 3. Cleaning the Data

Real data is messy, and this dataset had two issues that needed careful handling before any modeling.

### Duplicate flight records

The flight activity file contained duplicate rows. The first step was removing exact duplicates — rows that were identical copies. After that, about 130 members still had multiple rows for the same month, but with different values. Looking closely, these were a mix of two things: genuine partial records (one month's activity split across two rows) and spurious rows full of zeros.

The fix was to combine all rows for the same member and month by adding their values together. This approach is safe because adding is lossless — it correctly merges split records, and adding zeros changes nothing. Dropping rows or averaging them could have thrown away or distorted real activity, so summing was the right choice.

### Missing salaries

About a quarter of all salary values were missing. On inspection, the missingness was not random at all — every single College-educated member was missing a salary, and only College members were. This is clearly a pattern in how the data was collected, not random loss.

Because of this, a flag was added to mark which members originally had a missing salary (this flag itself carries information). The education levels that did have salaries were filled in using the median salary for that education group, which respects the natural ordering of salary by education. College, having no salary data at all, was filled by drawing values from a range centered between its neighboring education levels — rather than giving every College member the exact same number, which would have created a fake spike in the data.

---

## 4. Defining Churn

Before predicting churn, churn itself had to be defined — and this was the single most important decision in the project.

The obvious definition is "a member who formally cancelled." But this is a poor choice for two reasons. First, only about 12% of members ever formally cancel, so this definition would miss the large number of members who quietly stop flying while staying enrolled. Second, by the time someone formally cancels, they have already been gone for a long time, which is far too late to act.

So churn was defined behaviorally instead: a member who goes silent — takes no flights — for a sustained period, whether or not they ever formally cancelled.

Two findings from the data support this choice.

First, members who formally cancelled flew far less on average than members who never cancelled — roughly three times less per month. This confirms that flying behavior genuinely reflects whether someone is churning.

![Cancellers vs non-cancellers](readme_imgs/cancellers.png)

Second, the length of a member's final stretch of silence cleanly separates the two groups. Members who eventually cancelled tend to have long unbroken runs of zero-flight months at the end of their history, while active members almost never do. The two groups start to clearly diverge around the three-month mark, which is where a stretch of silence stops looking like a normal gap between trips and starts looking like real disengagement.

![Terminal silence run](readme_imgs/terminal_run.png)

---

## 5. Avoiding Data Leakage

This is a subtle but critical part of the project, and the kind of thing that separates a real model from one that only looks good on paper.

Churn is defined by silence at the end of a member's history. The danger is that if the model is allowed to see those final months when building its features, it is effectively peeking at the answer. It would look extremely accurate during testing but would be useless in real life, because in real life those future months have not happened yet.

To prevent this, a fixed cutoff (a "wall") was placed at July 2018. Everything before the wall is used to build the model's input features. Everything after the wall is used only to decide whether the member churned. The two never mix.

This mirrors exactly how the model would be used in practice: standing at a point in time, looking only at a member's past behavior, and predicting what they will do next. Members who had no activity at all before the wall were set aside, because they were already dormant and offered no behavior pattern to learn from.

The behavioral churn definition was then checked against the actual cancellation records as a sanity test. It independently flagged about 72% of the members who formally cancelled, while also catching many silent quitters that the cancellation records completely miss. This confirms the definition captures real churn without simply copying the cancellation field.

---

## 6. Feature Engineering

The features given to the model were designed to capture not just how much a member flew, but how their behavior was changing over time. This matters because churn is fundamentally about decline, and simple totals hide decline. A member who flew twenty times early and then stopped looks identical, by total, to one who flew steadily throughout — but they are completely different stories.

The features fall into a few groups:

- **Volume** — total flights, total distance, total points, number of active months.
- **Recency** — how many months since the member last flew, measured at the wall. A member who flew last month is very different from one who last flew a year ago.
- **Redemption** — whether and how recently the member used their points, which reflects engagement with the program.
- **Trajectory** — features that capture change: recent activity versus earlier activity (momentum), the slope of activity over time, the longest silent gap, and the length of any silence right before the wall.

Every feature uses only data from before the wall, keeping the whole process leakage-safe.

A correlation check confirmed that the behavioral signals matter most. Recency and the length of recent silence are by far the strongest indicators of churn, while demographic fields like salary, education, and gender carry almost no signal. In other words, churn is driven by how a member behaves, not by who they are.

![Feature correlation](readme_imgs/feature_corr.png)

---

## 7. Building the Churn Model

A simple logistic regression was built first as a baseline. This is good practice — a more complex model is only worth using if it beats the simple one.

Then three stronger models were compared: Random Forest, XGBoost, and LightGBM. All of them were set up to account for the fact that churn is rare (only about 6% of the modeled members churn), so the models were told to pay extra attention to the rare churning members. Without this, a model could score high simply by predicting "no churn" for everyone, which would be useless.

After tuning focused on catching as many churners as possible, XGBoost performed best. On data it had never seen, its results were:

- **Recall: 0.80** — it catches about 80% of members who actually churn.
- **Precision: 0.54** — when it flags a member, it is right about half the time.
- **F1 score: 0.64** and **ROC-AUC: 0.93** — strong overall performance.

![Model performance](readme_imgs/confusion_roc.png)

Recall was deliberately favored over precision. For a retention problem, missing a customer who is about to leave is much more costly than sending a retention offer to someone who would have stayed anyway. So the model is tuned to catch more churners, even at the cost of some false alarms.

Finally, a leakage check was run by removing the single feature most closely tied to the outcome and retraining. Performance stayed almost exactly the same, which confirms the model relies on a broad set of genuine behavioral signals rather than secretly leaning on one suspicious feature.

---

## 8. Customer Segmentation

The next goal was to group members into meaningful segments. This used the RFM framework — Recency (how recently they flew), Frequency (how often), and Monetary value (their CLV) — combined with K-means clustering.

Unlike the churn model, segmentation is descriptive rather than predictive, so it has no leakage concern and uses the full two years of data. The monetary value was log-transformed before clustering because a small number of very high-value members would otherwise dominate the result; frequency and recency were left as they were.

The number of clusters was guided by two standard methods (the elbow method and the silhouette score). The silhouette score technically pointed to just two clusters, but that split only separated active members from dormant ones — too coarse to be useful. Four clusters was chosen instead, because it produces clearly distinct, marketable groups while still being statistically sound. This was a deliberate choice to favor business usefulness over a marginally better number.

The four segments are:

- **Champions** (~5,070 members) — fly often, flew recently, high value. The elite members.
- **Loyal Regulars** (~6,340 members) — fly often and recently, but lower value. The dependable volume base.
- **At-Risk / Cooling** (~3,270 members) — activity is dropping. Notably, these are the newest members.
- **Dormant / Lost** (~2,050 members) — inactive for a long time, but valuable in the past.

![Segment profiles](readme_imgs/segment_profiles.png)

Looking at the segments by demographics revealed two findings that directly shaped the retention strategy. First, the At-Risk members have about half the tenure of the other segments, meaning members tend to cool off early in their lifecycle, before loyalty habits form. Second, point redemption falls steadily from Champions down to Dormant, which makes redemption a reliable signal of engagement — and a natural lever to pull when trying to re-engage someone. Salary, on the other hand, was flat across all segments, confirming again that engagement, not income, drives churn.

![Segment demographics](readme_imgs/demographics.png)

---

## 9. The CLV Blind Spot

This section answers the project's second core question: does the airline's CLV metric tell the full story?

CLV is defined as the total value of all flights a member has ever booked. The key limitation is that it is entirely historical. It measures who has been valuable, not who still is. A member who flew heavily for years but has since gone completely silent still carries a high CLV — and would be treated as a top customer — even though they have effectively left.

Plotting CLV against recency makes this blind spot visible. A large group of high-CLV members sits in the disengaged zone, having not flown in a long time. A report ranked purely by CLV would treat these members as VIPs to reward, when in reality many of them need urgent win-back or are already lost.

![CLV blind spot](readme_imgs/clv_blindspot.png)

The conclusion is that CLV alone is not enough. To know who actually deserves attention, value must be paired with a forward-looking measure of churn risk.

---

## 10. Value × Risk: Who to Save First

Combining each member's historical CLV with their predicted churn risk turns a static value ranking into a clear action plan. The members who matter most are the ones who are both high-value and high-risk — valuable customers the model predicts are about to leave.

![Value times Risk](readme_imgs/value_risk.png)

This "save-first" group contains about 400 members, representing roughly $4.7 million of customer value. These are mostly high-value At-Risk members, plus a few Champions whose risk has started to climb. Dormant members are deliberately excluded, because they are already gone and belong to a separate reactivation effort rather than urgent rescue.

This is the single most actionable output of the project: a prioritized list, ranked by value, telling the business exactly which members to save first and roughly how much value is on the line.

---

## 11. Retention Strategy

Each segment receives interventions tailored to who its members are and what their behavior signals.

**Save-First (high-value, high-risk):**
- Remind them of their unused points and the perks they can get, within 30 days of being flagged, with help to redeem.
- Rank the group by value: the highest-value members get personal human outreach, the rest get an automated premium offer.

**At-Risk / Cooling:**
- Remind them of unused points, since these members redeem little and a nudge can re-activate engagement.
- Offer a time-limited incentive (double points or a discount) on their next flight to reset their activity.
- Reach out with a short survey asking why they stopped flying — these are new members, so the answers help fix onboarding.

**Champions:**
- Give VIP recognition and exclusive perks to cement loyalty before any risk appears.
- Reward them for referring new members, turning the best customers into an acquisition channel.
- Send personalized offers based on their travel history so they feel individually valued.

**Loyal Regulars:**
- Show entry-tier members the path to the next tier, converting their high flying frequency into higher value.
- Encourage regular point redemption to keep engagement high.

**Dormant / Lost:**
- Run a one-time aggressive win-back offer for the higher-value dormant members only, and let the rest go.
- Stop counting fully-dormant members as active in reporting, so the value picture stays honest.

---

## 12. The Dashboard

All of this comes together in an interactive Streamlit dashboard that a non-technical manager can use directly. It has four pages.

**Overview** — top-line numbers (total members, save-first count, value at risk) and a breakdown of members and value by segment.

![Overview](readme_imgs/dashboard_overview.png)

**Segment Explorer** — pick any segment to see its profile, its recommended interventions, and the full list of members in it, which can be downloaded.

![Segments](readme_imgs/dashboard_segments.png)

**Save-First Priority** — the high-value, high-risk members, with a slider to adjust the risk threshold and see how the list and the value at risk change.

![Save-First](readme_imgs/dashboard_savefirst.png)

**Member Lookup** — search any loyalty number to instantly see that member's segment, value, churn risk, and recommended action.

![Member Lookup](readme_imgs/dashboard_lookup.png)

---

## 13. How to Run

**1. Install the requirements**
```bash
pip install -r requirements.txt
```

**2. Run the notebooks in order**
- Run `MODEL.ipynb` first — it cleans the data, builds the churn model, and produces `churn_risk.csv`.
- Then run `SEGMENTATION.ipynb` — it builds the segments and produces `segments.csv`, which the dashboard needs.

**3. Launch the dashboard**
```bash
streamlit run app.py
```
It opens in the browser. The dashboard reads `segments.csv`, so the notebooks must be run first.

Note: the segmentation notebook uses `churn_risk.csv` produced by the model notebook, so always run the model notebook before the segmentation one.

---

## 14. Tech Stack

- **Python**, **pandas**, **NumPy**
- **scikit-learn** — logistic regression, Random Forest, K-means, evaluation metrics
- **XGBoost**, **LightGBM**
- **imbalanced-learn** — for testing SMOTE
- **matplotlib** — charts
- **Streamlit** — the dashboard

---

## 15. Limitations

- The flight data covers only 2017 and 2018, so behavioral history is limited to two years.
- Because segmentation uses the full window while the model uses a restricted, leakage-safe window, a small number of members are segmented but not scored. This is an intentional result of using the right data window for each task.
- The model's precision of 0.54 means about half of the flagged members would have stayed. This is an acceptable trade for a retention use case, where missing a churner costs more than a wasted offer, but it should be weighed against the cost of interventions.
- College-member salaries were imputed rather than observed, so any finding that leans heavily on that field should be treated with caution.

---

## A Note on the Data

The source dataset was provided as part of the project brief. <!-- If redistribution is not permitted, remove the CSVs from the datasets/ folder and link to the original source here instead. -->
