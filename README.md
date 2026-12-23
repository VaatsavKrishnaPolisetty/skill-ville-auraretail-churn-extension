# AuraRetail Customer Churn & High-Revenue At-Risk Extension
**Code Vipassana — Season 17 (Skill Ville Challenge) | Day 1 Extension**

This repository extends Day 1 (*Building End-to-End Churn & Revenue Models with the Gemini Data Science Agent*) on Google Cloud BigQuery & BigQuery DataFrames (`bigframes`).

## What Was Built & Extended
1. **End-to-End EDA & Data Hygiene Audit (`auraretail_ds`)**
   - Audited 5,000 customers, 29,300 orders, 2,493 support tickets, and 6 marketing campaigns.
   - Identified missing values (`age_band`: 3.88%, `csat_score`: 6.18%), 78 negative order glitches, 34 extreme outliers (> $3,000), and a 19.30% churn class imbalance.
   - Flagged undocumented semantic columns (`cust_tier_cd`, `rev_adj_flg`, `chnl_src_id`) and visualized churn by tier (~12% for Tier 1 vs. ~23% for Tier 3) and campaign channel (Paid Social lowest at ~15.5%).

2. **Zero-Copy Feature Engineering & ML with BigQuery DataFrames 2.0 (`bigframes`)**
   - Lazily loaded `v_customer_churn_features` with `allow_large_results = False`.
   - Engineered server-side ratio features (`tickets_per_order` and `cart_to_checkout_ratio`) compiled directly to BigQuery SQL.
   - Built a `bigframes.ml.pipeline.Pipeline` with `StandardScaler`, `OneHotEncoder`, and `XGBClassifier`.

3. **Real-World Debugging Fix**
   - Resolved a `TypeError: XGBClassifier.__init__() got an unexpected keyword argument 'auto_class_weights'` in `bigframes.ml.ensemble.XGBClassifier` by adapting the estimator parameters and retraining natively in BigQuery.

4. **Model Evaluation Results (20% Validation Set)**
   - **Accuracy:** 90.00%
   - **ROC-AUC:** 0.9170
   - **Precision:** 85.71%
   - **Recall:** 60.00%
   - **F1 Score:** 0.7059
   - **Log Loss:** 0.2871

5. **Custom Extension: Top 10% High-Revenue At-Risk Customers**
   - Added a dedicated Revenue-at-Risk analysis module using `bf_pipeline.predict_proba(X)` to isolate the top 10% highest-LTV customers (`net_lifetime_spend_usd >= 90th percentile`) with a predicted churn probability > 50%, enabling targeted retention prioritization.

## Files Included
- `01_day_in_the_life_dsa_walkthrough.ipynb`: Full notebook with saved EDA outputs, visualizations, BigFrames XGBClassifier pipeline, and the Top 10% High-Revenue At-Risk Customers extension.

## Credits
Built as part of **Code Vipassana Season 17 (Skill Ville)** — *Agentic Data Science on Google Cloud*.
