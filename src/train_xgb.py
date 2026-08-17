import pandas as pd
import xgboost as xgb
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

# Import custom preprocessing pipeline
from preprocessing import get_prepared_data

print("Loading and preprocessing data...")
X_train, X_test, y_train, y_test, preprocessor = get_prepared_data('data/weatherAUS.csv')

# Initialize the XGBoost Classifier
# scale_pos_weight is the secret weapon here. It forces the model to care more 
# about getting the minority class (Rain) correct, which directly improves Recall.
xgb_model = xgb.XGBClassifier(
    n_estimators=300,        # Number of trees
    learning_rate=0.1,       # How fast it learns
    max_depth=6,             # Maximum depth of each tree
    scale_pos_weight=3.5,    # (Count of No Rain) / (Count of Rain) roughly balances the focus
    random_state=42,
    n_jobs=-1                # Use all CPU cores for faster training
)

print("Training XGBoost Production Model...")
xgb_model.fit(X_train, y_train)

# Generate predictions
y_pred = xgb_model.predict(X_test)

# Evaluate the results
accuracy = accuracy_score(y_test, y_pred)
print(f"\nXGBoost Accuracy: {accuracy:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Visualize the Confusion Matrix
conf_matrix = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Oranges', 
            xticklabels=['No Rain', 'Rain'], 
            yticklabels=['No Rain', 'Rain'])
plt.title('XGBoost - Confusion Matrix')
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.show()




import os

# --- 1. Extract and Visualize Feature Importance ---
# We use 'gain' to see which features contributed the most to accuracy
plt.figure(figsize=(10, 8))
xgb.plot_importance(xgb_model, max_num_features=15, importance_type='gain', show_values=False, title='Top 15 Weather Features (XGBoost)')
plt.tight_layout()
plt.show()

# --- 2. Serialization (Saving for Backend Deployment) ---
print("\nSerializing model for API deployment...")

# Ensure the models directory exists in your project structure
os.makedirs('models', exist_ok=True)

# Save the trained XGBoost model natively as a JSON file 
# This format is highly optimized for fast inference in production environments
model_path = 'models/weather_xgb_model.json'
xgb_model.save_model(model_path)

print(f"Model successfully saved to {model_path}!")




import joblib

# Add this right below where you saved the xgb_model
preprocessor_path = 'models/preprocessor.joblib'
joblib.dump(preprocessor, preprocessor_path)
print(f"Preprocessor successfully saved to {preprocessor_path}!")