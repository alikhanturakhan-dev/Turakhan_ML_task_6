# Task 6 report 
Student ID: 24072495
Variant: 3

Part A - Who will leave?
1. Used `city`, `plan`, `contract`, `age`, `tenure_months`, `monthly_fee_tg`, `data_used_gb`, `support_calls_90d`, `late_payments_12m`, `outages_90d`; `customer_id` is removed as a key, `days_since_last_login` is removed because the training set is based on the export date following the snapshot; `churned` - the target label.
2. Estimation at 10% precision: mean on five stratified folds 0.5783 ± 0.0393; pooled OOF precision at 10% 0.5800.
3. Estimation received only on the train: on each fold, the top 10% of the «score» are chosen; test labels weren’t used.
4. Limitation: train on snapshot is made in June, test in September; seasonal shift may change clients’ behaviour.

Part B - Customer types and records to check
1. Five numeric metrics of behaviour are chosen for clusterisation: `monthly_spend_tg`, `data_gb`, `voice_min`, `roaming_days`, `topups_per_month`; `customer_id` and `account_number` are removed as identifiers. The features have been scaled to have a zero mean and a unit standard deviation. Standardization is necessary so that features with different units of measurement are comparable.
2. 4 groups are chosen: maximum silhouette score of 0.5517 (comparing k=[2,8])
3. Group 0 (616): more spending and minute voices, median = 8225.5 KZT and 900.5 minutes.
4. Group 1 (405): more roaming, median = 9 days; average spending and voices.
5. Group 2 (668): intense data usage, median = 39.9 GB; low voice.
6. Group 3 (311): low usage, median spending = 2942 KZT, data = 4.1 GB, and 125 minutes of voice.
7. 40 suspicious records were selected based on the average rank from Isolation Forest, LOF, and the distance to the 10th nearest neighbour, calculated using standardised features.

Part C - Support message
1. macro-F1 score of 0.8285 based on stratified 5-fold OOF (out-of-fold) validation; the system reference string was removed before vectorisation.
2. The model uses TF-IDF words/bigrams and character n-grams with LinearSVC.
3. Billing: `payment`, `price`, `month`, `fee`, `balance`, `invoice` — payment, sum and score.
4. Network: `network`, `messages`, `delayed`, `website`, `reach`, `outage`, `signal` - connection and message delivery.
5. Device: `modem`, `sim`, `router`, `device`, `tablet`, `hotspot` — equipment and SIM.
6. Account: `app`, `profile`, `account`, `log`, `members`, `family` — profile and access to account.
