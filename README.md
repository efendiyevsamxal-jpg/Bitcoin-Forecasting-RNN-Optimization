Bitcoin Price Forecasting: Univariate vs. Multivariate RNN Optimization

1. Project Overview
This repository focuses on financial time-series forecasting using Deep Learning. It compares
two distinct approaches to predict Bitcoin prices using Recurrent Neural Networks (RNN), specifically LSTM and GRU architectures.
To achieve maximum accuracy, Optuna is integrated into the pipeline to automate hyperparameter tuning.

Model A: Univariate Forecasting – Predicts the future "Open" price based solely on its historical data (1 feature).

Model B: Multivariate Forecasting – Uses a multi-dimensional approach by analyzing "Open", "High", "Low", and "Closing"
prices simultaneously (4 features) to capture market volatility and correlations.

2. Technical Stack
Deep Learning: TensorFlow, Keras (LSTM, GRU)

Optimization: Optuna (Automated Bayesian Optimization)

Data Science: Pandas, NumPy, Scikit-learn (MinMaxScaler)

Visualization: Matplotlib

3. Data Preprocessing & Sequence Engineering
For both models, the data is prepared using a Sliding Window approach:

Window Size: 31 days (using the past month to predict the next day).

Scaling: MinMaxScaler is applied to normalize prices between 0 and 1, ensuring stable gradient descent in RNN layers.

Reshaping: Data is transformed into the 3D format (samples, time_steps, features) required by Keras RNN layers.

4. Model Architecture & Optuna Tuning
The repository features a dynamic model creation function that Optuna uses to search for the best configuration:

RNN Type: Switching between LSTM and GRU.

Layer Depth: Searching from 1 to 8 hidden layers.

Neurons & Dropout: Optimizing units (20–100) and dropout rates (0.1–0.5) for every individual layer to prevent overfitting.

Optimizers: Testing Adam, SGD, RMSprop, and Adagrad with optimized learning rates.

5. Model Comparison: 1 Feature vs. 4 Features
Project 1: Univariate (1 Variable)
Feature: 24h Open (USD)

Focus: Capturing the internal momentum of a single price trend.

Outcome: Efficient and fast training, ideal for identifying basic trend directions.

Project 2: Multivariate (4 Variables)
Features: Open, High, Low, Closing Price

Focus: Analyzing the relationship between daily highs, lows, and closing points to understand market volatility.

Outcome: A more robust model that understands the "context" of a trading day, leading to more nuanced predictions.

6. Recursive Future Forecasting (30-Day Outlook)
Beyond simple testing, both projects implement a Recursive Prediction function.
This logic takes the last known window of real data and predicts the next 30 days into the future by 
feeding each prediction back into the model as an input for the next step.

def predict_future_bitcoin_prices(model, last_known_data, num_future_steps):
    # Logic to recursively forecast future steps
    # Each prediction becomes part of the input for the next prediction

7. Performance Evaluation
Models are evaluated using standard regression metrics:

MSE & RMSE: To measure the magnitude of prediction error.

MAE: For average absolute error in USD.

R2 Score: To determine how well the model captures the variance of Bitcoin prices.

8. Conclusion
This project demonstrates that while Univariate models are effective for simple trend following,
Multivariate RNNs provide a more comprehensive view of financial markets. The integration of
Optuna significantly reduces manual trial-and-error, finding optimal architectures that balance complexity and generalization.
