from src.train import train
from src.full_data import full_data

if __name__ == "__main__":
    df, model = train("data/data.csv")
    full_data(df, model, 'Churn')