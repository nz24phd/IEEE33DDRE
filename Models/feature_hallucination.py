# -*- coding: utf-8 -*-
"""
Created on Fri Apr 18 10:11:04 2025

@author: USER
"""

import numpy as np
import pandas as pd
from typing import Tuple, List, Dict
from itertools import product

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt



def extract_weekly_baselines(time_series, time_col: str = None, value_col: str = None, freq: str = "1h") -> List[float]:
    """
    Extract weekly baseline values from time series

    Parameters:
    time_series: Input time series, can be DataFrame or Series
    time_col: Name of time column, must be provided if time_series is DataFrame and index is not time index
    value_col: Name of value column, must be provided if time_series is DataFrame
    freq: Frequency of time series, default is 1 hour

    Returns:
    List of weekly baseline values
    """
    # Check input type and process accordingly
    if isinstance(time_series, pd.Series):
        # If Series, check if index is DatetimeIndex
        if not isinstance(time_series.index, pd.DatetimeIndex):
            raise ValueError("当输入为Series时，必须有DatetimeIndex")
        # Group by week and calculate weekly average as baseline
        weekly_baselines = time_series.resample('W').mean().tolist()

    elif isinstance(time_series, pd.DataFrame):
        # If DataFrame, handle time column
        if time_col is not None and time_col in time_series.columns:
            # Use specified time column
            if value_col is None:
                raise ValueError("When input is DataFrame and time_col is specified, value_col must also be specified")

            # Ensure time column is datetime type
            time_series = time_series.copy()
            time_series[time_col] = pd.to_datetime(time_series[time_col])

            # Set time column as index, then resample
            time_series = time_series.set_index(time_col)
            weekly_baselines = time_series[value_col].resample('W').mean().tolist()

        elif isinstance(time_series.index, pd.DatetimeIndex):
            # If index is already DatetimeIndex
            if value_col is None:
                raise ValueError("When input is DataFrame, value_col must be specified")

            weekly_baselines = time_series[value_col].resample('W').mean().tolist()
        else:
            raise ValueError("When input is DataFrame and index is not DatetimeIndex, time_col must be specified")
    else:
        raise TypeError("Input must be pandas Series or DataFrame")

    return weekly_baselines


def build_training_set(x_df, y_df, time_col=None, exclude_cols=None, freq="1h"):
    """
    Build multivariate feature hallucination training set, generating all possible combinations of (Ybasei, Ybasej, Xbasei, Xbasej) for each feature variable

    Parameters:
    x_df: First input time series DataFrame
    y_df: Second input time series DataFrame
    time_col: Name of time column, if None assumes first column is time column
    exclude_cols: List of column names to exclude (besides time column)
    freq: Time series frequency, default is 1 hour

    Returns:
    Training set dictionary, keys are feature names, values are (X_train, y_train) tuples for that feature
    """
    # Handle time column
    if time_col is None:
        # Assume first column is time column
        time_col = x_df.columns[0]

    # Ensure both DataFrames have similar structure
    if not np.array_equal(x_df[time_col].values, y_df[time_col].values):
        raise ValueError("Time columns of both DataFrames must be identical")

    # Get features to process
    if exclude_cols is None:
        exclude_cols = []

    x_features = [col for col in x_df.columns if col != time_col and col not in exclude_cols]
    y_features = [col for col in y_df.columns if col != time_col and col not in exclude_cols]
    #x_features = x_df.columns[1]
    #y_features = y_df.columns[1]
    x_features = ['OT']
    y_features = ['OT']

    # Ensure feature column names are consistent
    if not set(x_features) == set(y_features):
        raise ValueError("Feature columns of both DataFrames must be identical")

    # Store training sets for each feature
    training_sets = {}

    # Build training set for each feature variable
    for feature in x_features:
        # Extract weekly baselines
        x_baselines = extract_weekly_baselines(x_df, time_col=time_col, value_col=feature, freq=freq)
        y_baselines = extract_weekly_baselines(y_df, time_col=time_col, value_col=feature, freq=freq)

        # Convert baseline values to numpy arrays
        x_base_array = np.array(x_baselines).reshape(-1, 1)  # Convert to column vector
        y_base_array = np.array(y_baselines).reshape(-1, 1)  # Convert to column vector

        # Get number of weeks
        n_weeks = len(x_baselines)

        # Prepare training data containers
        X_train = []  # Store (Ybasei, Ybasej, Xbasei)
        y_train = []  # Store (Xbasej)

        # Iterate through all possible combinations of i and j (i≠j)
        for i, j in product(range(n_weeks), range(n_weeks)):
            if i != j:  # Ensure i and j are different
                # Build training sample: (Ybasei, Ybasej, Xbasei) -> Xbasej
                X_sample = np.concatenate([y_base_array[i], y_base_array[j], x_base_array[i]])
                y_sample = x_base_array[j]

                X_train.append(X_sample)
                y_train.append(y_sample)

        # Convert to numpy arrays
        X_train = np.array(X_train).reshape(-1, 3)  # Each sample has 3 input features
        y_train = np.array(y_train).reshape(-1, 1)  # Each sample has 1 output target

        # Add this feature's training set to dictionary
        training_sets[feature] = (X_train, y_train)

    return training_sets


def create_transformation_model(input_dim=3, hidden_dim1=32, hidden_dim2=16, output_dim=1):
    """
    Create 3-layer MLP structure for feature hallucination model

    Parameters:
    input_dim: Input dimension, default is 3 (Ybasei, Ybasej, Xbasei)
    hidden_dim1: First hidden layer dimension, default is 32
    hidden_dim2: Second hidden layer dimension, default is 16
    output_dim: Output dimension, default is 1 (Xbasej)

    Returns:
    Feature hallucination model
    """
    # Implement 3-layer MLP using PyTorch
    
    class HallucinationMLP(nn.Module):
        def __init__(self, input_dim, hidden_dim1, hidden_dim2, output_dim):
            super(HallucinationMLP, self).__init__()
            self.fc1 = nn.Linear(input_dim, hidden_dim1)
            self.relu1 = nn.ReLU()
            self.fc2 = nn.Linear(hidden_dim1, hidden_dim2)
            self.relu2 = nn.ReLU()
            self.fc3 = nn.Linear(hidden_dim2, output_dim)
            
        def forward(self, x):
            x = self.relu1(self.fc1(x))
            x = self.relu2(self.fc2(x))
            x = self.fc3(x)
            return x
    
    # Create model instance
    model = HallucinationMLP(input_dim, hidden_dim1, hidden_dim2, output_dim)
    return model


def train_hallucination_models(training_sets, hidden_dim1=32, hidden_dim2=16, epochs=100, learning_rate=0.0001, batch_size=64):
    """
    Train multiple feature variable hallucination models

    Parameters:
    training_sets: Training set dictionary, keys are feature names, values are (X_train, y_train) tuples for that feature
    hidden_dim1: First hidden layer dimension, default is 32
    hidden_dim2: Second hidden layer dimension, default is 16
    epochs: Number of training epochs, default is 100
    learning_rate: Learning rate, default is 0.0001
    batch_size: Batch size, default is 64

    Returns:
    Dictionary of trained models, keys are feature names, values are models for that feature
    """

    # Store trained models
    models = {}

    # Train an independent model for each feature
    for feature, (X_train, y_train) in training_sets.items():
        print(f"\nFH start training '{feature}' ...")

        # Create model
        model = create_transformation_model(input_dim=3, hidden_dim1=hidden_dim1, hidden_dim2=hidden_dim2, output_dim=1)

        # Convert data to PyTorch tensors
        X_tensor = torch.FloatTensor(X_train)
        y_tensor = torch.FloatTensor(y_train)

        # Create dataset and data loader
        dataset = TensorDataset(X_tensor, y_tensor)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        # Define loss function and optimizer
        criterion = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=learning_rate)

        # Train model
        losses = []
        model.train()

        for epoch in range(epochs):
            epoch_loss = 0.0
            for batch_X, batch_y in dataloader:
                # Forward propagation
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)

                # Backward propagation and optimization
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                epoch_loss += loss.item()

            avg_loss = epoch_loss / len(dataloader)
            losses.append(avg_loss)

            # Print loss every 20 epochs
            if (epoch + 1) % 20 == 0:
                print(f'Epoch [{epoch + 1}/{epochs}], Loss: {avg_loss:.6f}')

        print(f"Feature Hallucination training completed!")
        models[feature] = model

    return models


def hallucinate_features_multivariate(models, y_base_i_dict, y_base_j_dict, x_base_i_dict):
    """
    Perform feature hallucination on multivariate time series based on trained models

    Parameters:
    models: Dictionary of trained models, keys are feature names, values are models for that feature
    y_base_i_dict: Source period Y baseline dictionary, keys are feature names, values are baseline values
    y_base_j_dict: Target period Y baseline dictionary, keys are feature names, values are baseline values
    x_base_i_dict: Source period X baseline dictionary, keys are feature names, values are baseline values

    Returns:
    Predicted target period X baseline dictionary, keys are feature names, values are predicted baseline values
    """
    import torch
    
    # Ensure all feature names are consistent
    features = set(models.keys())
    if not (set(y_base_i_dict.keys()) == features and 
            set(y_base_j_dict.keys()) == features and 
            set(x_base_i_dict.keys()) == features):
        raise ValueError("All input dictionaries must contain the same set of feature names")

    # Store prediction results
    x_base_j_pred_dict = {}

    # Make predictions for each feature
    for feature, model in models.items():
        # Get input values for current feature
        y_base_i = y_base_i_dict[feature]
        y_base_j = y_base_j_dict[feature]
        x_base_i = x_base_i_dict[feature]

        # Build input sample
        X_input = np.array([y_base_i, y_base_j, x_base_i]).reshape(1, -1)
        X_tensor = torch.FloatTensor(X_input)

        # Set model to evaluation mode
        model.eval()

        # Make prediction
        with torch.no_grad():
            output = model(X_tensor)

        # Convert to numpy and store
        x_base_j_pred = output.numpy()[0][0]
        x_base_j_pred_dict[feature] = x_base_j_pred

    return x_base_j_pred_dict



if __name__ == "__main__":
    np.random.seed(42)
    torch.manual_seed(2025)

    x_series = pd.read_csv(r'../Data/datasets/ETTh1.csv')
    y_series = pd.read_csv(r'../Data/datasets/ETTh2.csv')
    print("Data loading completed")
    print(f"X data shape: {x_series.shape}")
    print(f"Y data shape: {y_series.shape}")
    print(f"Column names: {x_series.columns.tolist()}")

    # Build training set
    training_sets = build_training_set(x_series, y_series)
    print(f"\nTraining set construction completed, contains {len(training_sets)} features")

    # Display training set information for each feature
    for feature, (X_train, y_train) in training_sets.items():
        print(f"Feature '{feature}' - X_train: {X_train.shape}, y_train: {y_train.shape}")

    # Train models
    model = train_hallucination_models(training_sets, epochs=100)

    source_week = 5
    target_week = 30

    # Extract baselines for multivariate data - need to extract baselines for each feature separately
    # Get feature column names (excluding time column)
    time_col = x_series.columns[0]  # 'date'
    feature_cols = ['OT']

    # Extract baselines for each feature
    x_baselines = {}
    y_baselines = {}

    for feature in feature_cols:
        x_baselines[feature] = extract_weekly_baselines(x_series, time_col=time_col, value_col=feature)
        y_baselines[feature] = extract_weekly_baselines(y_series, time_col=time_col, value_col=feature)

    print(f"\nBaseline extraction completed, each feature has {len(x_baselines[feature_cols[0]])} weekly baselines")

    # Build input dictionaries for feature hallucination
    y_base_i_dict = {feature: y_baselines[feature][source_week - 1] for feature in feature_cols}
    y_base_j_dict = {feature: y_baselines[feature][target_week - 1] for feature in feature_cols}
    x_base_i_dict = {feature: x_baselines[feature][source_week - 1] for feature in feature_cols}

    # Perform feature hallucination prediction
    x_hallucinated_dict = hallucinate_features_multivariate(
        model,
        y_base_i_dict,  # Source period Y baseline dictionary
        y_base_j_dict,  # Target period Y baseline dictionary
        x_base_i_dict  # Source period X baseline dictionary
    )

    print("\nFeature hallucination results:")
    print(f"Source period: {source_week}, Target period: {target_week}")
    print("-" * 60)

    for feature in feature_cols:
        actual_value = x_baselines[feature][target_week - 1]
        predicted_value = x_hallucinated_dict[feature]
        error = abs(predicted_value - actual_value)

        print(f"Feature '{feature}':")
        print(f"  Source period ({source_week}) baseline: {x_base_i_dict[feature]:.4f}")
        print(f"  Target period ({target_week}) actual baseline: {actual_value:.4f}")
        print(f"  Hallucinated baseline: {predicted_value:.4f}")
        print(f"  Error: {error:.4f}")
        print()
    
    
    


































