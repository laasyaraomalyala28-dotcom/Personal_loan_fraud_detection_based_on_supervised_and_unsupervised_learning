"""Test engineered features"""

from src.data_loader import DataLoader
from src.feature_engineering import FeatureEngineer
from src.config import SAMPLE_DATA_PATH

# Load data
dl = DataLoader()
X_train, X_test, y_train, y_test = dl.prepare_data(str(SAMPLE_DATA_PATH))

print('OK - Data loaded')
print(f'X_train shape: {X_train.shape}')
print(f'Columns: {list(X_train.columns)}')

# Create features
fe = FeatureEngineer()
X_train_fe = fe.create_all_features(X_train)

print(f'OK - Features engineered')
print(f'X_train_fe shape: {X_train_fe.shape}')
print(f'Columns: {list(X_train_fe.columns)}')

# Check for non-numeric
non_numeric = X_train_fe.select_dtypes(include=['object']).columns.tolist()
if non_numeric:
    print(f'ERROR - Non-numeric columns: {non_numeric}')
else:
    print('OK - ALL NUMERIC')

# Show sample
print(f'\nSample row 0:')
print(X_train_fe.iloc[0])
