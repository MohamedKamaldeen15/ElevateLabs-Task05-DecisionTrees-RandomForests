import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.tree import plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix

os.makedirs("../Results", exist_ok=True)

df = pd.read_csv("../Datasets/heart.csv")

print("\nFirst 5 Rows")
print(df.head())

print("\nDataset Information")
df.info()

print("\nDataset Shape")
print(df.shape)

print("\nSummary Statistics")
print(df.describe())

print("\nMissing Values")
print(df.isnull().sum())

X = df.drop("target", axis=1)
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

decision_tree = DecisionTreeClassifier(
    max_depth=4,
    random_state=42
)

decision_tree.fit(X_train, y_train)

dt_predictions = decision_tree.predict(X_test)

dt_accuracy = accuracy_score(y_test, dt_predictions)

print("\nDecision Tree Accuracy")
print(dt_accuracy)

print("\nDecision Tree Classification Report")
print(classification_report(y_test, dt_predictions))

plt.figure(figsize=(18,10))

plot_tree(
    decision_tree,
    feature_names=X.columns,
    class_names=["No Disease","Heart Disease"],
    filled=True,
    rounded=True,
    fontsize=8
)

plt.title("Decision Tree")

plt.tight_layout()

plt.savefig("../Results/decision_tree.png", dpi=300)

plt.show()

plt.close()

random_forest = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

random_forest.fit(X_train, y_train)

rf_predictions = random_forest.predict(X_test)

rf_accuracy = accuracy_score(y_test, rf_predictions)

print("\nRandom Forest Accuracy")
print(rf_accuracy)

print("\nRandom Forest Classification Report")
print(classification_report(y_test, rf_predictions))

comparison = pd.DataFrame({
    "Model":["Decision Tree","Random Forest"],
    "Accuracy":[dt_accuracy, rf_accuracy]
})

plt.figure(figsize=(6,5))

sns.barplot(
    data=comparison,
    x="Model",
    y="Accuracy"
)

plt.title("Model Accuracy Comparison")

plt.tight_layout()

plt.savefig("../Results/model_comparison.png", dpi=300)

plt.show()

plt.close()

feature_importance = pd.DataFrame({
    "Feature":X.columns,
    "Importance":random_forest.feature_importances_
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

plt.figure(figsize=(10,6))

sns.barplot(
    data=feature_importance,
    x="Importance",
    y="Feature"
)

plt.title("Random Forest Feature Importance")

plt.tight_layout()

plt.savefig("../Results/feature_importance.png", dpi=300)

plt.show()

plt.close()

scores = cross_val_score(
    random_forest,
    X,
    y,
    cv=5
)

print("\nCross Validation Scores")
print(scores)

print("\nAverage Cross Validation Accuracy")
print(scores.mean())

cm = confusion_matrix(y_test, rf_predictions)

plt.figure(figsize=(6,5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["No Disease","Heart Disease"],
    yticklabels=["No Disease","Heart Disease"]
)

plt.xlabel("Predicted")

plt.ylabel("Actual")

plt.title("Confusion Matrix")

plt.tight_layout()

plt.savefig("../Results/confusion_matrix.png", dpi=300)

plt.show()

plt.close()

print("\nDecision Tree Accuracy :", dt_accuracy)

print("Random Forest Accuracy :", rf_accuracy)

if rf_accuracy > dt_accuracy:
    print("\nRandom Forest performed better than Decision Tree.")
elif rf_accuracy < dt_accuracy:
    print("\nDecision Tree performed better than Random Forest.")
else:
    print("\nBoth models achieved the same accuracy.")

print("\nTask 5 Completed Successfully!")