# Cell 1: Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import models, layers

# Cell 2: Load dataset
# Example if using CSV locally:
# dataset = pd.read_csv('insurance.csv')

# For FCC Colab, dataset is assumed to be preloaded as `dataset`
# dataset.head()

# Cell 3: Preprocessing
# Convert categorical columns to numeric
dataset = pd.get_dummies(dataset, columns=['sex', 'smoker', 'region'], drop_first=True)

# Split into train (80%) and test (20%)
from sklearn.model_selection import train_test_split

train_dataset, test_dataset = train_test_split(dataset, test_size=0.2, random_state=42)

# Pop "expenses" column as labels
train_labels = train_dataset.pop('expenses')
test_labels = test_dataset.pop('expenses')

# Optional: normalize features
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
train_dataset_scaled = scaler.fit_transform(train_dataset)
test_dataset_scaled = scaler.transform(test_dataset)

# Cell 4: Build model
model = models.Sequential([
    layers.Dense(64, activation='relu', input_shape=[train_dataset_scaled.shape[1]]),
    layers.Dense(64, activation='relu'),
    layers.Dense(1)
])

model.compile(optimizer='adam', loss='mean_absolute_error', metrics=['mae'])

# Cell 5: Train model
history = model.fit(
    train_dataset_scaled, train_labels,
    validation_split=0.2,
    epochs=100,
    batch_size=32,
    verbose=1
)

# Cell 6: Evaluate model
test_loss, test_mae = model.evaluate(test_dataset_scaled, test_labels, verbose=2)
print("Mean Absolute Error on Test Data: ", test_mae)

# Cell 7: Predictions
predictions = model.predict(test_dataset_scaled)

plt.figure(figsize=(8,6))
plt.scatter(test_labels, predictions)
plt.xlabel("True Expenses")
plt.ylabel("Predicted Expenses")
plt.title("Linear Regression Health Costs Prediction")
plt.plot([test_labels.min(), test_labels.max()],
         [test_labels.min(), test_labels.max()],
         'r--')  # line y=x
plt.show()
