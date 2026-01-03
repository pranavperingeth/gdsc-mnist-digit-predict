import numpy as np
import pickle

# ================================
# 1. LOAD MNIST DATA
# ================================

def load_mnist():
    with open("mnist.pkl", "rb") as f:
        train_set, val_set, test_set = pickle.load(f, encoding="latin1")
    return train_set, test_set

(X_train, y_train), (X_test, y_test) = load_mnist()

# Normalize pixel values


# ================================
# 2. ONE-HOT ENCODING
# ================================

def one_hot(y, num_classes=10):
    out = np.zeros((y.size, num_classes))
    out[np.arange(y.size), y] = 1
    return out

y_train_oh = one_hot(y_train)
y_test_oh = one_hot(y_test)

# ================================
# 3. INITIALIZE PARAMETERS (He Init)
# ================================

np.random.seed(0)

input_size = 784
hidden_size = 128
output_size = 10

W1 = np.random.randn(input_size, hidden_size) * np.sqrt(2 / input_size)
b1 = np.zeros((1, hidden_size))

W2 = np.random.randn(hidden_size, output_size) * np.sqrt(2 / hidden_size)
b2 = np.zeros((1, output_size))

# ================================
# 4. ACTIVATION FUNCTIONS
# ================================

def relu(Z):
    return np.maximum(0, Z)

def relu_derivative(Z):
    return (Z > 0).astype(float)

def softmax(Z):
    Z = Z - np.max(Z, axis=1, keepdims=True)
    expZ = np.exp(Z)
    return expZ / np.sum(expZ, axis=1, keepdims=True)

# ================================
# 5. FORWARD PASS
# ================================

def forward(X):
    Z1 = X @ W1 + b1
    A1 = relu(Z1)

    Z2 = A1 @ W2 + b2
    A2 = softmax(Z2)

    return Z1, A1, Z2, A2

# ================================
# 6. LOSS FUNCTION
# ================================

def cross_entropy(y_true, y_pred):
    m = y_true.shape[0]
    return -np.sum(y_true * np.log(y_pred + 1e-9)) / m

# ================================
# 7. BACKPROPAGATION
# ================================

def backward(X, y, Z1, A1, A2):
    m = X.shape[0]

    dZ2 = A2 - y
    dW2 = (A1.T @ dZ2) / m
    db2 = np.sum(dZ2, axis=0, keepdims=True) / m

    dA1 = dZ2 @ W2.T
    dZ1 = dA1 * relu_derivative(Z1)

    dW1 = (X.T @ dZ1) / m
    db1 = np.sum(dZ1, axis=0, keepdims=True) / m

    return dW1, db1, dW2, db2

# ================================
# 8. TRAINING LOOP (FIXED)
# ================================

lr = 0.01
epochs = 200
batch_size = 128

for epoch in range(epochs):

    # SHUFFLE DATA (CRITICAL)
    indices = np.random.permutation(X_train.shape[0])
    X_train = X_train[indices]
    y_train_oh = y_train_oh[indices]

    for i in range(0, X_train.shape[0], batch_size):
        X_batch = X_train[i:i+batch_size]
        y_batch = y_train_oh[i:i+batch_size]

        Z1, A1, Z2, A2 = forward(X_batch)
        loss = cross_entropy(y_batch, A2)

        dW1, db1, dW2, db2 = backward(X_batch, y_batch, Z1, A1, A2)

        W1 -= lr * dW1
        b1 -= lr * db1
        W2 -= lr * dW2
        b2 -= lr * db2

    if epoch % 10 == 0:
        print(f"Epoch {epoch}, Loss: {loss:.4f}")

# ================================
# 9. EVALUATION
# ================================

_, _, _, test_preds = forward(X_test)
predicted_labels = np.argmax(test_preds, axis=1)

accuracy = np.mean(predicted_labels == y_test) * 100
print(f"\nTest Accuracy: {accuracy:.2f}%")
