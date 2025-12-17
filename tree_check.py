import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.model_selection import cross_val_score
import matplotlib.pyplot as plt
import os
import numpy as np

script_dir = os.path.dirname(os.path.abspath(__file__)) 
tweet_file_path = os.path.join(script_dir, "WineQT.csv")

df = pd.read_csv(tweet_file_path)

init_X = df.drop(columns=['quality', 'Id'])
scaler = StandardScaler()
X = scaler.fit_transform(init_X)

y = df['quality']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
tree_range = range(10,501, 10)
scores = []
    # model = LogisticRegression(random_state=42, max_iter=1000)

for i in tree_range:
    model = RandomForestClassifier(n_estimators=i, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    scores.append(accuracy)
    # precison = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    # recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    # print(f'n_estimators {i} acc: {accuracy:0.4f}')
    # # print(f'recall: {recall:0.4f}')
    # print(f'precision: {precison:0.4f}')

plt.plot(tree_range, scores, marker='o')
plt.xlabel('Number of Trees (n_estimators)')
plt.ylabel('Accuracy')
plt.title('Accuracy across different n_estimators in Random Forest')
plt.grid(True)
plt.show()