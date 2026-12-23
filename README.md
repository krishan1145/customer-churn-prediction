# Customer Churn Prediction

Predicts which telecom customers are likely to leave, so the company can send them an offer in time.

**Live app:** https://krishan-churn-predictor.streamlit.app/

## Results (on unseen test customers)

| | Threshold 0.5 | Threshold 0.15 |
|---|---|---|
| Leavers found (recall) | 56% | **91%** |
| Precision | 66% | 44% |
| Estimated cost | 93,400 | **59,600** |

Test AUC: 0.842. Choosing the threshold by cost reduced the estimated cost by 36%.

## Key findings

- Month-to-month customers with fiber are 30% of all customers but 62% of those who left.
- 47% of customers in their first year left, compared with 10% of those who stayed over four years.

## Approach

1. **Data:** [Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) from Kaggle (7,043 customers). To run the notebook, download the CSV and put it in the same folder.
2. **Models:** logistic regression, random forest and XGBoost had almost the same AUC (about 0.846), so I chose logistic regression because it is the simplest.
3. **Threshold:** I assumed a lost customer costs 500 and an unneeded offer costs 100. A threshold of 0.15 gave the lowest total cost.

## Limitations

- The costs are assumed, and the best threshold depends on them.
- At 0.15, about 55% of customers would get an offer.

## Run the app on your computer

    pip install -r requirements.txt
    streamlit run app.py

## Files

- `churn_analysis.ipynb`: the full analysis (also needs matplotlib, seaborn and xgboost)
- `app.py`: the Streamlit app
- `churn_model.joblib`: the trained model
- `requirements.txt`: the libraries the app needs
