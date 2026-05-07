import numpy as np


class LinearRegressor:
    """Linear regression using Normal Equation (closed-form solution)."""
    
    def __init__(self):
        """Initialize LinearRegressor with empty weights."""
        self.weights_ = None
    
    def fit(self, X, y):
        """
        Train the model using the Normal Equation.
        
        Args:
            X: numpy array of shape (n_samples, n_features)
            y: numpy array of shape (n_samples,)
        
        Returns:
            self: Returns the instance for method chaining
        """
        # Add bias term (column of 1s)
        X_bias = np.column_stack([np.ones(X.shape[0]), X])
        
        # Normal Equation: w = (X^T X)^-1 X^T y
        self.weights_ = np.linalg.pinv(X_bias.T @ X_bias) @ X_bias.T @ y
        
        return self
    
    def predict(self, X):
        """
        Predict target values for the given input.
        
        Args:
            X: numpy array of shape (n_samples, n_features)
        
        Returns:
            numpy array of shape (n_samples,) with predicted values
        """
        
        if self.weights_ is None:
            raise ValueError("Model must be fitted before prediction. Call fit() first.")
        
        # Add bias term
        X_bias = np.column_stack([np.ones(X.shape[0]), X])
        return X_bias @ self.weights_


class SGDRegression:
    """Linear regression using Stochastic Gradient Descent."""
    
    def __init__(self, learning_rate=0.01, n_iterations=1000, batch_size=32, 
                 n_epochs=None, epochs=None, random_state=None):
        """
        Initialize SGD regressor with hyperparameters.
        
        Args:
            learning_rate: Learning rate for gradient descent (default: 0.01)
            n_iterations: Number of iterations/epochs (default: 1000)
            batch_size: Size of mini-batches (default: 32)
            n_epochs: Alternative parameter name for n_iterations
            epochs: Alternative parameter name for n_iterations
            random_state: Random seed for reproducibility (default: None)
        """
        if epochs is not None:
            n_iterations = epochs
        elif n_epochs is not None:
            n_iterations = n_epochs
        
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.batch_size = batch_size
        self.random_state = random_state
        self.weights_ = None
        self.bias_ = None
    
    def fit(self, X, y):
        """
        Train the model using stochastic gradient descent.
        
        Args:
            X: numpy array of shape (n_samples, n_features)
            y: numpy array of shape (n_samples,)
        
        Returns:
            self: Returns the instance for method chaining
        """
            np.random.seed(self.random_state)
        
        n_samples, n_features = X.shape
        
        # Initialize weights and bias
        self.weights_ = np.zeros(n_features)
        self.bias_ = 0
        
        # Training loop
        for epoch in range(self.n_iterations):
            indices = np.arange(n_samples)
            np.random.shuffle(indices)
            
            for i in range(0, n_samples, self.batch_size):
                batch_indices = indices[i:i + self.batch_size]
                X_batch = X[batch_indices]
                y_batch = y[batch_indices]
                
                # Forward pass: predictions
                y_pred = X_batch @ self.weights_ + self.bias_
                
                # Compute errors
                errors = y_pred - y_batch
                
                # Compute gradients
                dw = (2 / len(batch_indices)) * (X_batch.T @ errors)
                db = (2 / len(batch_indices)) * np.sum(errors)
                
                # Update weights and bias
                self.weights_ -= self.learning_rate * dw
                self.bias_ -= self.learning_rate * db
        
        return self
    
    def predict(self, X):
        """
        Predict target values for the given input.
        
        Args:
            X: numpy array of shape (n_samples, n_features)
        
        Returns:
            numpy array of shape (n_samples,) with predicted values
        """
        
        if self.weights_ is None:
            raise ValueError("Model must be fitted before prediction. Call fit() first.")
        
        return X @ self.weights_ + self.bias_