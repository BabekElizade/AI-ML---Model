import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, r2_score

# Linear Regression --
class LinearRegression:
    def __init__(self, learning_rate, iterations):
        self.learning_rate = learning_rate
        self.iterations = iterations

    def fit(self, X, Y):
        self.m, self.n = X.shape
        self.W = np.zeros(self.n)
        self.b = 0
        self.X = X
        self.Y = Y
        for i in range(self.iterations):
            self.update_weights()
        return self

    def update_weights(self):
        Y_pred = self.predict(self.X)
        dW = - (2 * (self.X.T).dot(self.Y - Y_pred)) / self.m
        db = - 2 * np.sum(self.Y - Y_pred) / self.m
        self.W = self.W - self.learning_rate * dW
        self.b = self.b - self.learning_rate * db

    def predict(self, X):
        return X.dot(self.W) + self.b

# Logistic Regression --
class LogisticRegressionCustom:
    def __init__(self, learning_rate, iterations):
        self.learning_rate = learning_rate
        self.iterations = iterations

    def sigmoid(self, z):
        return 1 / (1 + np.exp(-z))

    def fit(self, X, Y):
        self.m, self.n = X.shape
        self.W = np.zeros(self.n)
        self.b = 0
        for _ in range(self.iterations):
            Z = X.dot(self.W) + self.b
            Y_pred = self.sigmoid(Z)
            dW = (1 / self.m) * np.dot(X.T, (Y_pred - Y))
            db = (1 / self.m) * np.sum(Y_pred - Y)
            self.W -= self.learning_rate * dW
            self.b -= self.learning_rate * db
        return self

    def predict(self, X):
        Z = X.dot(self.W) + self.b
        Y_pred = self.sigmoid(Z)
        return [1 if i >= 0.5 else 0 for i in Y_pred]

def encode_features(X_train, X_test):
    le = LabelEncoder()
    categorical_cols = ['Venue', 'Team_A', 'Team_B', 'Stage', 'Pitch_Type', 'Toss_Winner', 'Toss_Decision']
    X_train_res, X_test_res = X_train.copy(), X_test.copy()
    for col in categorical_cols:
        full_col = pd.concat([X_train[col], X_test[col]]).astype(str)
        le.fit(full_col)
        X_train_res[col] = le.transform(X_train[col].astype(str))
        X_test_res[col] = le.transform(X_test[col].astype(str))
    return X_train_res, X_test_res

def remove_duplicates(file):
    return file.drop_duplicates()

def clean_outliers(file):
    Q1 = file['Match_Total'].quantile(0.25)
    Q3 = file['Match_Total'].quantile(0.75)
    iqr_val = Q3 - Q1
    lower = Q1 - 2.5 * iqr_val
    upper = Q3 + 2.5 * iqr_val
    return file[(file['Match_Total'] >= lower) & (file['Match_Total'] <= upper)]


def encode_features(X_train, X_test):
    le = LabelEncoder()
    categorical_cols = ['Venue', 'Team_A', 'Team_B', 'Stage', 'Pitch_Type', 'Toss_Winner', 'Toss_Decision']
    X_train_res = X_train.copy()
    X_test_res = X_test.copy()
    for col in categorical_cols:
        full_col = pd.concat([X_train[col], X_test[col]]).astype(str)
        le.fit(full_col)
        X_train_res[col] = le.transform(X_train[col].astype(str))
        X_test_res[col] = le.transform(X_test[col].astype(str))
    return X_train_res, X_test_res


def add_features(file):
    file = file.sort_values(by=['Team_A', 'Date'])
    file['Team_A_Form'] = file.groupby('Team_A')['Match_Total'].transform(
        lambda x: x.rolling(window=5, min_periods=1).mean())

    file = file.sort_values(by=['Team_B', 'Date'])
    file['Team_B_Form'] = file.groupby('Team_B')['Match_Total'].transform(
        lambda x: x.rolling(window=5, min_periods=1).mean())

    file = file.fillna(method='bfill')
    return file

def main():
    file_path = "C:\\Users\\orkha\\Downloads\\Match_dataset.csv"
    try:
        df = pd.read_csv(file_path)
        df = remove_duplicates(df)
        df = clean_outliers(df)

        df['Target'] = (df['Match_Total'] >= 170).astype(int)

        X = df.drop(columns=["Match_Total", "Match_ID", "Date", "Target"])
        y_lin = df["Match_Total"]
        y_log = df["Target"]

        X_train, X_test, y_train_lin, y_test_lin, y_train_log, y_test_log = train_test_split(
            X, y_lin, y_log, test_size=0.3, random_state=0
        )

        X_train, X_test = encode_features(X_train, X_test)

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        model = LinearRegression(
            iterations=2000,
            learning_rate=0.01
        )
        model.fit(X_train_scaled, y_train_lin)
        y_pred_lin = model.predict(X_test_scaled)

        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)

        log_model = LogisticRegressionCustom(
            learning_rate=0.01,
            iterations=1000
        )
        log_model.fit(X_train_s, y_train_log)
        log_train_acc = accuracy_score(y_train_log, log_model.predict(X_train_s))
        log_test_acc = accuracy_score(y_test_log, log_model.predict(X_test_s))

        print("--- Logistic Regression Nəticələri---")
        print(f"    Train Accuracy: {log_train_acc:.2%}")
        print(f"    Test Accuracy:  {log_test_acc:.2%}")

        print("\n--- Linear Regression Nəticələri ---")
        print("     İlk 3 --> Təxmin:", np.round(y_pred_lin[:3], 2))
        print("     İlk 3 --> Həqiqi:", y_test_lin[:3].values)
        print("     R2 Score:", r2_score(y_test_lin, y_pred_lin))

        # Vizual Qrafik
        plt.scatter(y_test_lin, y_pred_lin, color='blue', alpha=0.5)
        plt.plot([y_test_lin.min(), y_test_lin.max()], [y_test_lin.min(), y_test_lin.max()], 'r--')
        plt.xlabel('Həqiqi Xallar')
        plt.ylabel('Təxmin Edilən Xallar')
        plt.show()

    except Exception as e:
        print(f"Xəta baş verdi: {e}")


if __name__ == "__main__":
    main()