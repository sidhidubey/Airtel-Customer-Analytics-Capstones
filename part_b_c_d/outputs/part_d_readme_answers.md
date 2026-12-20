# Part D — README answers

## D-1. Leakage

The leakage candidates are `retention_offer_declined` and `cancellation_reason`.
`retention_offer_declined` records the subscriber's response to a retention offer, which is part of a retention intervention and is not known at the original churn-risk prediction time. `cancellation_reason` records the reason associated with cancellation; it is only supplied during or after the cancellation process. Both therefore reveal information from after the intended prediction point. The single-feature scan is:

- tenure_months: direction-free AUC 0.639; not flagged.\n- monthly_charges_inr: direction-free AUC 0.683; not flagged.\n- support_calls_30d: direction-free AUC 0.664; not flagged.\n- autopay: direction-free AUC 0.557; not flagged.\n- tickets_90d: direction-free AUC 0.706; not flagged.\n- avg_resolution_hours: direction-free AUC 0.515; not flagged.\n- high_priority_tickets: direction-free AUC 0.598; not flagged.\n- usage_change_pct: direction-free AUC 0.723; not flagged.\n- usage_3m_avg_gb: direction-free AUC 0.602; not flagged.\n- retention_offer_declined: direction-free AUC 0.923; FLAGGED.\n- cancellation_reason: direction-free AUC 1.000; FLAGGED.

A useful production check is a point-in-time feature-availability audit: for every feature, assert that its source timestamp is at or before the prediction timestamp, and reject features created later.

## D-2. Model-family trade-off

I would ship logistic regression (`lr`). Its mean cross-validated ROC-AUC is 0.878 (sample SD 0.028; mean ± 2 SD range 0.823 to 0.934), with mean cross-validated accuracy 0.898 and mean training accuracy 0.902. It has the strongest mean CV AUC in this run and is relatively interpretable and fast. Its costs are that it assumes a linear relationship in the transformed feature space and may miss complex interactions.

I would reject the unrestricted entropy decision tree: CV AUC 0.671, CV accuracy 0.842, but training accuracy 1.000, indicating severe overfitting. I would also reject the 100-tree random forest as the first deployment choice: CV AUC 0.851, CV accuracy 0.891, against training accuracy 1.000; it is more complex and much less interpretable, with a noticeable train/CV gap. The CV AUC uncertainty ranges are reported in `model_comparison.csv` as mean ± two sample standard deviations.

## D-3. Imbalance strategy

For a retention call list, I would ship `class_weight_balanced`: its test recall is 0.758, compared with 0.348 without correction and 0.742 with SMOTE. It finds more likely churners, which is useful when missed churners are costly. The cost is lower accuracy (0.791 versus 0.885) and lower precision (0.373 versus 0.657), so the team will contact more non-churners. SMOTE is a close alternative but has recall 0.742 and F1 0.497 in this run.

## D-4. Money-based threshold

The net-value threshold is 0.30, giving INR 27,160. The F1-optimal threshold is 0.25, giving INR 26,700. Choosing the F1-optimal threshold loses INR 460. This compares the two choices on the same 478 test subscribers.

If contact cost doubles to INR 1,000, the best threshold on the tested grid is 0.70, with net value INR 8,880. Since the grid stops at 0.70, this only establishes the best tested point; the true optimum could be at or above the grid boundary.

## D-5. Coefficients and business actions

The logistic-regression coefficients are measured on standardised features. For example, `usage_change_pct` has coefficient -0.940; its negative sign supports proactively checking in with subscribers whose usage is falling. `monthly_charges_inr` has coefficient 0.895; its positive sign supports reviewing plan value, billing clarity, or suitable lower-cost plans for higher-charge subscribers. The signs describe associations conditional on the other model features; they do not prove that changing usage or price will cause churn to change. These coefficients are not causal effects.
