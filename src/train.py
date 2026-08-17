import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

# Import custom preprocessing pipeline
from preprocessing import get_prepared_data

# Use a relative path from the root directory where you are running the script
print("Loading and preprocessing data (this may take a minute or two for imputation)...")
X_train, X_test, y_train, y_test = get_prepared_data('data/weatherAUS.csv')

# Initialize the Logistic Regression model
# Increased max_iter and changed solver to 'saga' which handles large datasets better
log_reg = LogisticRegression(max_iter=3000, solver='saga', random_state=42)

print("Training Logistic Regression baseline...")
log_reg.fit(X_train, y_train)

# Generate predictions
y_pred = log_reg.predict(X_test)

# Evaluation
accuracy = accuracy_score(y_test, y_pred)
print(f"\nBaseline Accuracy: {accuracy:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Visualization the Confusion Matrix
conf_matrix = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['No Rain', 'Rain'], 
            yticklabels=['No Rain', 'Rain'])
plt.title('Logistic Regression - Confusion Matrix')
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.show()