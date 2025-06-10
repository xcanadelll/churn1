import pandas as pd
import datetime
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.metrics import confusion_matrix, classification_report

# Define current date for Recency calculation
# Based on the problem context, the current date is June 10, 2025
NOW = datetime.datetime(2025, 6, 10)

# --- 1. Load and Prepare Data ---
FILE_PATH = 'synthetic_rfm.csv'
try:
    df = pd.read_csv(FILE_PATH, parse_dates=['Last_Purchase_Date'])
except FileNotFoundError:
    print(f"Error: '{FILE_PATH}' not found. Make sure the file is in the same directory as the script.")
    exit()
except Exception as e:
    print(f"Error loading or parsing CSV: {e}")
    exit()

print(f"Successfully loaded data from {FILE_PATH}")
print("Original DataFrame head:")
print(df.head())

# Rename columns for easier use and to avoid issues with special characters/spaces
df.rename(columns={
    'Total_Purchase_Count': 'Frequency',
    'Total_Revenue (€)': 'MonetaryValue'
}, inplace=True)

print("\nRenamed columns. DataFrame head after renaming:")
print(df.head())

# --- 2. Feature Engineering: Calculate RFM values ---
# Recency: Days since last purchase from NOW
if 'Last_Purchase_Date' not in df.columns:
    print("Error: 'Last_Purchase_Date' column not found. Check CSV header.")
    exit()
df['Recency'] = (NOW - df['Last_Purchase_Date']).dt.days

# Frequency and MonetaryValue are already present (after renaming)
# Ensure required columns for RFM exist
required_rfm_cols = ['Recency', 'Frequency', 'MonetaryValue']
for col in required_rfm_cols:
    if col not in df.columns:
        print(f"Error: Required RFM column '{col}' is missing after preprocessing.")
        exit()

# Handle potential missing values in RFM columns (e.g., if a date was invalid)
if df[required_rfm_cols].isnull().any().any():
    print("\nWarning: Missing values found in RFM columns. Filling with mean for demonstration.")
    for col in required_rfm_cols:
        if df[col].isnull().any():
            df[col].fillna(df[col].mean(), inplace=True)

print("\nDataFrame head after calculating Recency:")
print(df[['CustomerID', 'Last_Purchase_Date', 'Recency', 'Frequency', 'MonetaryValue']].head())

# --- 3. RFM Segmentation ---
rfm_features_for_clustering = df[['Recency', 'Frequency', 'MonetaryValue']]

# Normalize RFM features
scaler = StandardScaler()
rfm_normalized = scaler.fit_transform(rfm_features_for_clustering)

# K-Means Clustering
# n_init='auto' is used to adopt the new default behavior and suppress a future warning.
# random_state is set for reproducibility.
kmeans = KMeans(n_clusters=5, random_state=42, n_init='auto')
df['RFM_Segment'] = kmeans.fit_predict(rfm_normalized)

print("\n--- RFM Segmentation Results ---")
print("DataFrame head with RFM Segment:")
print(df[['CustomerID', 'Recency', 'Frequency', 'MonetaryValue', 'RFM_Segment']].head())
print("\nRFM Segment distribution:")
print(df['RFM_Segment'].value_counts())

# --- 3.1. Analyze RFM Segment Characteristics ---
print("\n--- RFM Segment Characteristics (Mean Values) ---")
segment_characteristics = df.groupby('RFM_Segment')[['Recency', 'Frequency', 'MonetaryValue']].mean()
print(segment_characteristics)

# --- 4. Churn Prediction ---
# Generate Churn label: 1 if Recency > 180 days, 0 otherwise
CHURN_THRESHOLD_DAYS = 180
df['Churn'] = df['Recency'].apply(lambda x: 1 if x > CHURN_THRESHOLD_DAYS else 0)

print(f"\n--- Churn Definition (Recency > {CHURN_THRESHOLD_DAYS} days) ---")
print("Churn label distribution:")
print(df['Churn'].value_counts(normalize=True))

# Prepare data for Logistic Regression
X = df[['Recency', 'Frequency', 'MonetaryValue']] # Features
y = df['Churn'] # Target

# Split data into training and testing sets
# stratify=y is important for imbalanced datasets like churn
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print(f"\nTraining set size: {X_train.shape[0]}, Test set size: {X_test.shape[0]}")

# Initialize Logistic Regression model
# liblinear solver is often good for smaller datasets and binary classification.
log_reg_model = LogisticRegression(random_state=42, solver='liblinear')

# Cross-validation on the training set
print("\n--- Churn Prediction Model (Logistic Regression) ---")
try:
    cv_scores = cross_val_score(log_reg_model, X_train, y_train, cv=5, scoring='accuracy')
    print(f"Cross-validation accuracy scores (on training data): {cv_scores}")
    print(f"Mean cross-validation accuracy: {cv_scores.mean():.4f}")
except Exception as e:
    print(f"Error during cross-validation: {e}")

# Fit the model on the full training data
try:
    log_reg_model.fit(X_train, y_train)
    print("\nModel successfully trained on the training set.")

    # Predictions on the test set
    y_pred_test = log_reg_model.predict(X_test)

    # Evaluate the model
    print("\nModel Evaluation on Test Set:")
    print("Confusion Matrix:")
    # Ensure y_test and y_pred_test are not empty and have compatible shapes
    if len(y_test) > 0 and len(y_pred_test) > 0:
        print(confusion_matrix(y_test, y_pred_test))
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred_test))
    else:
        print("Could not generate confusion matrix/classification report due to empty test/prediction set.")
        
    # (Optional) Display Model Coefficients
    # print("\nModel Coefficients:")
    # try:
    #     coefficients = pd.DataFrame(log_reg_model.coef_[0], index=X.columns, columns=['Coefficient'])
    #     print(coefficients)
    # except Exception as e:
    #     print(f"Could not retrieve model coefficients: {e}")

except Exception as e:
    print(f"Error during model training or prediction: {e}")

print("\nChurn analysis script execution completed.")

