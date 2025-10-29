import numpy as np
import tqdm

class LogisticRegression():
    """
        A logistic regression model trained with stochastic gradient descent.
    """

    def __init__(self, num_epochs=100, learning_rate=1e-4, batch_size=16, regularization_lambda=0,  verbose=False):
        self.num_epochs = num_epochs
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.verbose = verbose
        self.regularization_lambda = regularization_lambda

        self.weights = None
        self.bias = 0.0
        self.fit_intercept = True

        self.history_ = None  # NEW: will store per-epoch metrics

    @ staticmethod
    def sigmoid(z):
        return 1 / (1 + np.exp(-z))

    def decision_function(self, X):
        X = np.asarray(X)
        return X @ self.weights + (self.bias if self.fit_intercept else 0.0)

    # NEW: numerically-stable loss (with same regularization scaling as your grad)
    def _compute_loss(self, X, y):
        z = self.decision_function(X)
        p = self.sigmoid(z)
        p = np.clip(p, 1e-12, 1 - 1e-12)  # stability
        data_loss = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
        reg = 0.5 * self.regularization_lambda * np.dot(self.weights, self.weights)  # no /n to match your grad
        return data_loss + reg

    def fit(self, X, Y, val_data=None):  # CHANGED: accept optional validation set
        """
            Train the logistic regression model using stochastic gradient descent.
            If val_data=(X_val, y_val) is provided, logs validation loss each epoch.
        """
        X = np.asarray(X)
        y = np.asarray(Y)

        num_samples, num_features = X.shape
        batch = max(1, min(int(self.batch_size), num_samples))

        # Initialize parameters if needed
        if self.weights is None:
            self.weights = np.zeros(num_features)
        if self.fit_intercept:
            self.bias = 0.0

        # NEW: initialize history containers
        self.history_ = {
            "epoch": [],
            "train_loss": [],
            "val_loss": []
        }

        for epoch in range(self.num_epochs):
            idx = np.random.permutation(num_samples)
            x_shuffled = X[idx]
            y_shuffled = y[idx]

            for start in range(0, num_samples, batch):
                end = start + batch
                X_subset = x_shuffled[start:end]
                y_subset = y_shuffled[start:end]

                # Compute gradients on the batch
                grad_weight, grad_bias = self.gradient(X_subset, y_subset)

                # SGD update
                self.weights -= self.learning_rate * grad_weight
                if self.fit_intercept:
                    self.bias -= self.learning_rate * grad_bias

            # NEW: end-of-epoch logging
            train_loss = self._compute_loss(X, y)
            if val_data is not None:
                Xv, yv = val_data
                Xv = np.asarray(Xv)
                yv = np.asarray(yv)
                val_loss = self._compute_loss(Xv, yv)
            else:
                val_loss = None

            self.history_["epoch"].append(epoch + 1)
            self.history_["train_loss"].append(float(train_loss))
            self.history_["val_loss"].append(None if val_loss is None else float(val_loss))

            if self.verbose and (epoch == 0 or (epoch + 1) % 10 == 0 or epoch == self.num_epochs - 1):
                if val_loss is None:
                    print(f"epoch {epoch+1}/{self.num_epochs}  train_loss={train_loss:.6f}")
                else:
                    print(f"epoch {epoch+1}/{self.num_epochs}  train_loss={train_loss:.6f}  val_loss={val_loss:.6f}")

        return self

    def gradient(self, X, Y):
        """
            Compute the gradient of the loss with respect to theta and bias with L2 Regularization.
            Hint: Pay special attention to the numerical stability of your implementation.
        """
        X = np.asarray(X)
        y = np.asarray(Y)

        # Forward pass
        z = X @ self.weights + (self.bias if self.fit_intercept else 0.0)
        p = self.sigmoid(z)

        # Gradient
        diff = (p - y)  # shape (mb,)

        # Gradients averaged over batch
        mb = X.shape[0]
        grad_weight = (X.T @ diff) / mb
        if self.regularization_lambda:
            grad_weight += self.regularization_lambda * self.weights  # no bias reg

        grad_bias = np.mean(diff) if self.fit_intercept else 0.0

        return grad_weight, grad_bias

    def predict_proba(self, X):
        """
            Predict the probability of lung cancer for each sample in X.
        """
        X = self.decision_function(X)
        return self.sigmoid(X)

    def predict(self, X, threshold=0.5):
        """
            Predict the if patient will develop lung cancer for each sample in X.
        """
        p = self.predict_proba(X)
        return [1 if prob >= threshold else 0 for prob in p]
