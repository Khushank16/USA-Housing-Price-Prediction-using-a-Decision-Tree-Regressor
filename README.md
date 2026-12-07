# 🏠 USA Housing Price Prediction

A Streamlit web app that estimates house prices from four area-level features, using a Decision Tree Regressor tuned with Randomized Search.

**Live demo:** [usa-housing-price-prediction-using-a-decision-tree.streamlit.app](https://usa-housing-price-prediction-using-a-decision-tree.streamlit.app/)

## Features

- Predicts an estimated house price from four numeric inputs
- Restricts inputs to the range seen during training
- Shows the exact inputs sent to the model
- Downloads the inputs and result as a `.txt` report
- Checks at startup that the app's features match the trained model

## Tech Stack

| Area | Tools |
|---|---|
| Language | Python |
| Model | scikit-learn (Decision Tree Regressor, RandomizedSearchCV) |
| Data | pandas |
| UI | Streamlit |

## Model

- **Algorithm:** Decision Tree Regressor
- **Tuning:** `RandomizedSearchCV`; the best estimator (`best_estimator_`) is saved to `housing_model.pkl`
- **Target:** `Price`
- **Preprocessing:** none (no encoding, no scaling)

**Features used by the model (in this order):**

| # | Feature | Unit |
|---|---|---|
| 1 | Avg. Area Income | USD per year |
| 2 | Avg. Area House Age | years |
| 3 | Avg. Area Number of Rooms | rooms |
| 4 | Area Population | people |

The original dataset also contains `Avg. Area Number of Bedrooms` and `Address`. Neither was used for training.

## Project Structure

```
├── app.py               # Streamlit application
├── housing_model.pkl    # Trained model (tuned Decision Tree Regressor)
├── requirements.txt     # Python dependencies
└── README.md
```

## Run Locally

```bash
git clone git@github.com:Khushank16/USA-Housing-Price-Prediction-using-a-Decision-Tree-Regressor.git
cd USA-Housing-Price-Prediction-using-a-Decision-Tree-Regressor

python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Mac/Linux

pip install -r requirements.txt
streamlit run app.py
```

The app opens at `http://localhost:8501`.

> The model was pickled with a specific scikit-learn version. Use the version pinned in `requirements.txt`, otherwise loading the model may fail or show warnings.

## Limitations

- A decision tree cannot extrapolate. Inputs outside the training range would silently return the price of the nearest leaf, so the app restricts inputs to the training range.
- Predictions are step-shaped: small input changes can give the same price, then a sudden jump.
- The model works on area-level averages, not on individual property details. Treat the output as a rough estimate, not a valuation.

## Author

[Khushank16](https://github.com/Khushank16)
