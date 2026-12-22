# Indian Flight Fare Analysis and Prediction

Explores how airline, route, stops, duration, departure time and booking window relate to ticket prices in India, then predicts fares with regression models.

## Contents
| File | Purpose |
|---|---|
| `Indian_Flight_Fare.ipynb` | Exploratory analysis answering 54 questions |
| `train.py` | Trains and compares three models, saves the best |
| `predict.py` | Predicts a fare with the saved model |

## Dataset
Download `Clean_Dataset.csv` from the Kaggle *Flight Price Prediction* dataset and place it in the project folder. It is not included in this repository.

Columns: `airline`, `flight`, `source_city`, `departure_time`, `stops`, `arrival_time`, `destination_city`, `class`, `duration`, `days_left`, `price` (INR).

## Usage
```bash
pip install -r requirements.txt
jupyter notebook Indian_Flight_Fare.ipynb
python train.py
python predict.py --airline Vistara --source_city Delhi --destination_city Mumbai \
  --departure_time Morning --arrival_time Afternoon --stops zero \
  --class Economy --duration 2.25 --days_left 15
```

## Limitations
- Rows are sampled listings, not sold tickets or a full flight schedule.
- There are no calendar dates, so seasonality and holidays cannot be studied.
- Model scores come from a random split of listings, so they may be optimistic for new dates or routes.
- Findings are associations, not causes.
