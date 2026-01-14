import pandas as pd
df = pd.DataFrame()
def full_data(df, model, target):
    X = df.drop(target, axis=1)

    all_predictions = model.predict(X)

    df['Churn (predict)'] = all_predictions

    print(df.head())
    df.to_csv('data/data_edit.csv')