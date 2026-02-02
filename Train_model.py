"""
Apple Stock Price Prediction - Model Training Script
This script trains the LSTM model and saves it along with all necessary data
Run this ONCE to train and save the model
"""

import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
import pickle
import json
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("APPLE STOCK PRICE PREDICTION - MODEL TRAINING")
print("=" * 80)

# ============================================================================
# STEP 1: DATA COLLECTION
# ============================================================================
print("\n[STEP 1] Fetching data from Yahoo Finance...")

ticker = "AAPL"
start_date = "2019-01-01"
end_date = pd.Timestamp.now().strftime('%Y-%m-%d')

df = yf.download(ticker, start=start_date, end=end_date, progress=False)

# Flatten multi-level columns if they exist
if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.get_level_values(0)

print(f"✓ Downloaded {len(df)} rows of data from {df.index[0].date()} to {df.index[-1].date()}")

# ============================================================================
# STEP 2: DATA CLEANING
# ============================================================================
print("\n[STEP 2] Cleaning data...")

initial_rows = len(df)
df = df.dropna()
df = df[~df.index.duplicated(keep='first')]
df = df[(df['High'] >= df['Low']) & (df['High'] >= df['Close']) & (df['Low'] <= df['Close'])]

Q1 = df['Volume'].quantile(0.25)
Q3 = df['Volume'].quantile(0.75)
IQR = Q3 - Q1
df = df[(df['Volume'] >= (Q1 - 1.5 * IQR)) & (df['Volume'] <= (Q3 + 1.5 * IQR))]

print(f"✓ Cleaned data: {initial_rows} -> {len(df)} rows")

# ============================================================================
# STEP 3: FEATURE ENGINEERING
# ============================================================================
print("\n[STEP 3] Creating features...")

# Calculate features
df['Daily_Return'] = df['Close'].pct_change()
df['Volatility'] = df['Daily_Return'].rolling(window=30).std()
df['MA_50'] = df['Close'].rolling(window=50).mean()
df['MA_200'] = df['Close'].rolling(window=200).mean()

# Calculate RSI
delta = df['Close'].diff()
gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
rs = gain / loss
df['RSI'] = 100 - (100 / (1 + rs))

# Calculate Bollinger Bands
df['BB_Middle'] = df['Close'].rolling(window=20).mean()
df['BB_Upper'] = df['BB_Middle'] + 2 * df['Close'].rolling(window=20).std()
df['BB_Lower'] = df['BB_Middle'] - 2 * df['Close'].rolling(window=20).std()

print("✓ Features created successfully")

# ============================================================================
# STEP 4: PREPARE DATA FOR LSTM
# ============================================================================
print("\n[STEP 4] Preparing data for LSTM...")

data = df['Close'].values.reshape(-1, 1)
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(data)

def create_sequences(data, seq_length=60):
    X, y = [], []
    for i in range(seq_length, len(data)):
        X.append(data[i-seq_length:i, 0])
        y.append(data[i, 0])
    return np.array(X), np.array(y)

sequence_length = 60
X, y = create_sequences(scaled_data, sequence_length)

train_size = int(len(X) * 0.8)
X_train, X_test = X[:train_size], X[train_size:]
y_train, y_test = y[:train_size], y[train_size:]

X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
X_test = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)

print(f"✓ Training set: {X_train.shape[0]} samples")
print(f"✓ Testing set: {X_test.shape[0]} samples")

# ============================================================================
# STEP 5: BUILD AND TRAIN MODEL
# ============================================================================
print("\n[STEP 5] Building and training LSTM model...")
print("This may take 5-10 minutes...")

model = Sequential([
    LSTM(units=50, return_sequences=True, input_shape=(X_train.shape[1], 1)),
    Dropout(0.2),
    LSTM(units=50, return_sequences=True),
    Dropout(0.2),
    LSTM(units=50),
    Dropout(0.2),
    Dense(units=1)
])

model.compile(optimizer='adam', loss='mean_squared_error')

early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

history = model.fit(
    X_train, y_train,
    epochs=50,
    batch_size=32,
    validation_data=(X_test, y_test),
    callbacks=[early_stop],
    verbose=1
)

print("✓ Model training completed!")

# ============================================================================
# STEP 6: EVALUATE MODEL
# ============================================================================
print("\n[STEP 6] Evaluating model...")

train_predict = model.predict(X_train, verbose=0)
test_predict = model.predict(X_test, verbose=0)

train_predict = scaler.inverse_transform(train_predict)
test_predict = scaler.inverse_transform(test_predict)
y_train_actual = scaler.inverse_transform(y_train.reshape(-1, 1))
y_test_actual = scaler.inverse_transform(y_test.reshape(-1, 1))

train_rmse = np.sqrt(mean_squared_error(y_train_actual, train_predict))
test_rmse = np.sqrt(mean_squared_error(y_test_actual, test_predict))
train_mae = mean_absolute_error(y_train_actual, train_predict)
test_mae = mean_absolute_error(y_test_actual, test_predict)
train_r2 = r2_score(y_train_actual, train_predict)
test_r2 = r2_score(y_test_actual, test_predict)

print(f"\n✓ Test RMSE: ${test_rmse:.2f}")
print(f"✓ Test MAE: ${test_mae:.2f}")
print(f"✓ Test R² Score: {test_r2:.4f}")

# ============================================================================
# STEP 7: PREDICT NEXT DAY
# ============================================================================
print("\n[STEP 7] Predicting next day price...")

last_60_days = scaled_data[-sequence_length:]
last_60_days = last_60_days.reshape(1, sequence_length, 1)

next_day_scaled = model.predict(last_60_days, verbose=0)
next_day_price = scaler.inverse_transform(next_day_scaled)[0][0]

current_price = df['Close'].iloc[-1]
price_change = next_day_price - current_price
percent_change = (price_change / current_price) * 100

print(f"\n💰 Current Price: ${current_price:.2f}")
print(f"🔮 Predicted Next Day Price: ${next_day_price:.2f}")
print(f"📊 Expected Change: ${price_change:.2f} ({percent_change:+.2f}%)")

# ============================================================================
# STEP 8: SAVE MODEL AND DATA
# ============================================================================
print("\n[STEP 8] Saving model and data...")

# Save the Keras model
model.save('lstm_model.h5')
print("✓ Model saved as 'lstm_model.h5'")

# Save the scaler
with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)
print("✓ Scaler saved as 'scaler.pkl'")

# Save the dataframe
df.to_csv('stock_data.csv')
print("✓ Stock data saved as 'stock_data.csv'")

# Save metrics and prediction
metrics = {
    'train_rmse': float(train_rmse),
    'test_rmse': float(test_rmse),
    'train_mae': float(train_mae),
    'test_mae': float(test_mae),
    'train_r2': float(train_r2),
    'test_r2': float(test_r2),
    'final_train_loss': float(history.history['loss'][-1]),
    'final_val_loss': float(history.history['val_loss'][-1]),
    'current_price': float(current_price),
    'predicted_price': float(next_day_price),
    'price_change': float(price_change),
    'percent_change': float(percent_change),
    'sequence_length': sequence_length,
    'last_update': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')
}

with open('model_metrics.json', 'w') as f:
    json.dump(metrics, f, indent=4)
print("✓ Metrics saved as 'model_metrics.json'")

print("\n" + "=" * 80)
print("✅ MODEL TRAINING COMPLETE!")
print("=" * 80)
print("\nSaved files:")
print("  - lstm_model.h5 (Trained model)")
print("  - scaler.pkl (Data scaler)")
print("  - stock_data.csv (Stock data)")
print("  - model_metrics.json (Model metrics)")
print("\nYou can now run 'dashboard.py' to view the results!")
print("=" * 80)