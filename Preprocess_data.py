import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split

# Load the final merged dataset
final_data = pd.read_csv(r"C:\Users\bolli\Desktop\ML\Project\datasets\final_merged_data.csv")  # Replace with your file path

# 1. Handling Missing Values:

# For numerical columns, impute missing values with the median (common practice)
numerical_cols = final_data.select_dtypes(include=['float64', 'int64']).columns
imputer = SimpleImputer(strategy='median')
final_data[numerical_cols] = imputer.fit_transform(final_data[numerical_cols])

# For categorical columns, impute missing values with the mode (most frequent value)
categorical_cols = final_data.select_dtypes(include=['object']).columns
imputer = SimpleImputer(strategy='most_frequent')
final_data[categorical_cols] = imputer.fit_transform(final_data[categorical_cols])

# 2. Feature Extraction:

# Assuming 'Date' is in string format, we can convert it to datetime and extract meaningful features:
final_data['Date'] = pd.to_datetime(final_data['Date'], errors='coerce')

# Extract additional features from 'Date' like year, month, day, weekday, etc.
final_data['Year'] = final_data['Date'].dt.year
final_data['Month'] = final_data['Date'].dt.month
final_data['Day'] = final_data['Date'].dt.day
final_data['Weekday'] = final_data['Date'].dt.weekday  # 0=Monday, 6=Sunday

# Drop the original 'Date' column as we now have the extracted features
final_data.drop(columns=['Date'], inplace=True)

# 3. Encoding Categorical Variables:

# If there are categorical columns, perform one-hot encoding to convert them into numeric format
final_data = pd.get_dummies(final_data, drop_first=True)

# 4. Feature Scaling:

# Scaling the numerical features (excluding the target variable 'Excess_Return')
numerical_cols = final_data.select_dtypes(include=['float64', 'int64']).columns
scaler = StandardScaler()
final_data[numerical_cols] = scaler.fit_transform(final_data[numerical_cols])

# 5. Splitting the Dataset:

# Define X (features) and y (target variable)
X = final_data.drop(columns=['Excess_Return'])  # Features (all columns except 'Excess_Return')
y = final_data['Excess_Return']  # Target variable (Excess_Return)

# Split the data into training and testing sets (80% training, 20% testing)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Optional: Save the preprocessed data to a new CSV file
final_data.to_csv('preprocessed_final_data.csv', index=False)

# Inspect the first few rows of the preprocessed data
print(final_data.head())

# Check the shapes of the train and test sets
print(f"Training Data Shape: X_train: {X_train.shape}, y_train: {y_train.shape}")
print(f"Test Data Shape: X_test: {X_test.shape}, y_test: {y_test.shape}")
