import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report

from src.preprocess import create_preprocessor

def train(path):
    df = pd.read_csv(path)

    X = df.drop('Churn', axis=1) 
    y = df['Churn']

    numeric_features = X.select_dtypes(include='number').columns.tolist()
    categorical_features = X.select_dtypes(include='object').columns.tolist()

    preprocessor = create_preprocessor(numeric_features, categorical_features)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    models = [LogisticRegression, RandomForestClassifier, SVC, DecisionTreeClassifier]

    names = []
    train_scores = []
    test_scores = []
    train_scores_bool = []
    test_scores_bool = []
    diffs = []
    comments = []

    for model in models:
        baseline_pipeline = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('classifier', model())
        ])

        baseline_pipeline.fit(X_train, y_train)

        train_score = baseline_pipeline.score(X_train, y_train)
        test_score = baseline_pipeline.score(X_test, y_test)
        diff = abs(train_score - test_score)

        names.append(model.__name__)
        train_scores.append(train_score)
        test_scores.append(test_score)
        train_scores_bool.append(True if train_score >= 0.85 else False)
        test_scores_bool.append(True if test_score >= 0.8 else False)
        diffs.append(True if diff <= 0.05 else False)
        comments.append(True if train_score >= 0.85 and test_score >= 0.8 and diff <= 0.05 else False)

    report_df = pd.DataFrame({
        'Model': names,
        'Train': train_scores,
        'Test': test_scores,
        'Good train?': train_scores_bool,
        'Good test?': test_scores_bool,
        'Good difference?': diffs,
        'Comment': comments
    })

    best_model = ''
    pos = 0
    for name, comment in report_df[['Model', 'Comment']].values:
        if comment == True:
            best_model = name
            break
        pos += 1
        if pos == 5:
            pos = 0
            max_test_score = max(report_df['Test'])
            for name, test_score in report_df[['Model', 'Test']].values:
                if test_score == max_test_score:
                    best_model = name
    
    grid_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', models[pos]())
    ])

    params = {
        'LogisticRegression': {
            'classifier__penalty': ['l2'],
            'classifier__C': [0.001, 0.01, 0.1, 1.0],
            'classifier__solver': ['lbfgs', 'liblinear'],
            'classifier__class_weight': ['balanced']
        },
        'SVC': {
            'classifier__C': [0.001, 0.01, 0.1, 1.0],
            'classifier__gamma': ['scale', 'auto'],
            'classifier__max_iter': [1, 2, 5, 10],
            'classifier__probability': [True],
            'classifier__class_weight': ['balanced']
        },
        'DecisionTreeClassifier': {
            'classifier__max_depth': [3, 5, 7, 10, None],
            'classifier__min_samples_split': [1.0, 2.0, 3.0],
            'classifier__min_samples_leaf': [1.0, 2.0, 3.0],
            'classifier__class_weight': ['balanced']
        },
        'RandomForestClassifier': {
            'classifier__n_estimators': [50, 100, 150],
            'classifier__max_depth': [3, 5, 7, 10, None],
            'classifier__criterion': ['gini', 'entropy', 'log_loss'],
            'classifier__class_weight': ['balanced']
        }
    }

    grid_search = GridSearchCV(
        estimator=grid_pipeline,
        param_grid=params[best_model],
        scoring='f1_weighted',
        cv=5, 
        verbose=0,
        n_jobs=-1
    )

    grid_search.fit(X_train, y_train)

    print('Оценка на тренировочной выборке после подбора гиперпараметров:', grid_search.score(X_train, y_train))
    print('Оценка на тестовой выборке после подбора гиперпараметров:', grid_search.score(X_test, y_test))
    print('Разница:', abs(grid_search.score(X_train, y_train) - grid_search.score(X_test, y_test)))

    y_pred_best = grid_search.predict(X_test)
    y_proba_best = grid_search.predict_proba(X_test)

    accuracy_best = accuracy_score(y_test, y_pred_best)
    precision_best = precision_score(y_test, y_pred_best)
    recall_best = recall_score(y_test, y_pred_best)
    f1_best = f1_score(y_test, y_pred_best)
    roc_auc_best = roc_auc_score(y_test, y_pred_best)
    cm = confusion_matrix(y_test, y_pred_best)
    class_rep = classification_report(y_test, y_pred_best)

    print('Реальные данные:', np.array(y_test[:10]))
    print('Предсказанные данные:', y_pred_best[:10])
    print('Вероятность классов:\n', y_proba_best[:5])
    print('Точность (accuracy):', accuracy_best)
    print('Точность (precision):', precision_best)
    print('Точность (recall):', recall_best)
    print('F1-мера:', f1_best)
    print('ROC-AUC площадь:', roc_auc_best)
    print('Матрица ошибок:\n', cm)
    print('Отчёт об классификации:\n', class_rep)

    return df, grid_search