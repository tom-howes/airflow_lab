import pandas as pd
import pickle
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report

DATA_PATH = '/opt/airflow/dags/data/breast_cancer.csv'
MODEL_PATH = '/opt/airflow/dags/model/model.sav'


def load_data():
    data = load_breast_cancer(as_frame=True)
    df = data.frame
    df.to_csv(DATA_PATH, index=False)
    print(f"Data loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    return DATA_PATH


def data_preprocessing():
    df = pd.read_csv(DATA_PATH)
    X = df.drop('target', axis=1)
    y = df['target']

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y.values, test_size=0.2, random_state=42
    )

    print(f"Train size: {len(X_train)}, Test size: {len(X_test)}")

    # Save splits for next task
    with open(MODEL_PATH.replace('model.sav', 'splits.sav'), 'wb') as f:
        pickle.dump((X_train, X_test, y_train, y_test), f)

    return X_train, X_test, y_train, y_test


def build_save_model():
    splits_path = MODEL_PATH.replace('model.sav', 'splits.sav')
    with open(splits_path, 'rb') as f:
        X_train, X_test, y_train, y_test = pickle.load(f)

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    with open(MODEL_PATH, 'wb') as f:
        pickle.dump((model, X_test, y_test), f)

    print("Random Forest model trained and saved.")


def evaluate_model():
    with open(MODEL_PATH, 'rb') as f:
        model, X_test, y_test = pickle.load(f)

    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)

    print("=" * 40)
    print(f"Model Accuracy: {acc * 100:.2f}%")
    print("=" * 40)
    print("Classification Report:")
    print(classification_report(y_test, preds, target_names=['Malignant', 'Benign']))