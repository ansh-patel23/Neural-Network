import numpy as np
import matplotlib.pyplot as plt

# Toy network: 2 inputs -> 3 hidden (ReLU) -> 2 outputs (ReLU), MSE loss

# ---------- Data (one training example) ----------
x = np.array([[2], [3]])
y = np.array([[4], [2]])


# ---------- Parameters ---------
def initial_parameters():
    W1 = np.array([[0.5, 0.2], [0.1, 0.4], [0.3, 0.6]])
    b1 = np.array([[1], [2], [-1]])
    W2 = np.array([[0.2, 0.5, 0.3], [0.4, 0.1, 0.6]])
    b2 = np.array([[0.5], [-0.5]])
    return W1, b1, W2, b2


# ---------- Forward pass ----------
def forward_layer(W, x, b):
    z = (W @ x) + b
    a = np.maximum(0, z)
    return z, a


def relu_derivative(z):
    return np.where(z > 0, 1, 0)


# ---------- Loss ----------
def loss(a, y):
    return np.mean((a - y) ** 2)


# ---------- Backward pass ----------
def output_delta(a, y, r_d):
    # dL/da for MSE over 2 outputs
    loss_activation_derivative = a - y
    # times da/dz = f'(z), elementwise -> dL/dz
    delta = loss_activation_derivative * r_d
    return delta


def hidden_delta(W_next, delta_next, z):
    # dL/da: blame from every neuron in the next layer
    dl_da = W_next.T @ delta_next
    # times f'(z), elementwise -> dL/dz
    delta = dl_da * relu_derivative(z)
    return delta


def weight_gradient(delta, previous_activation):
    return delta @ previous_activation.T


def bias_gradient(delta):
    return delta


# ---------- Gradient descent ----------
def update_parameters(W, dW, b, db, learning_rate):
    updated_w = W - learning_rate * dW
    updated_b = b - learning_rate * db
    return updated_w, updated_b


# ---------- Training loop ----------
def train(learning_rate, iterations=100):
    W1, b1, W2, b2 = initial_parameters()
    losses = []

    for i in range(iterations):
        # 1. forward pass
        z1, a1 = forward_layer(W1, x, b1)
        z2, a2 = forward_layer(W2, a1, b2)

        # 2. loss
        losses.append(loss(a2, y))

        # 3. backward pass (all gradients BEFORE any update)
        d2 = output_delta(a2, y, relu_derivative(z2))
        dW2 = weight_gradient(d2, a1)
        db2 = bias_gradient(d2)
        d1 = hidden_delta(W2, d2, z1)
        dW1 = weight_gradient(d1, x)
        db1 = bias_gradient(d1)

        # 4. update
        W1, b1 = update_parameters(W1, dW1, b1, db1, learning_rate)
        W2, b2 = update_parameters(W2, dW2, b2, db2, learning_rate)

    return losses, a2


# ---------- Learning-rate experiment ----------
for lr in [0.001, 0.01, 0.05, 0.1]:
    losses, a2 = train(lr)
    print(f"lr={lr}: final loss {losses[-1]:.2e}, a2 = {a2.ravel()}")
    plt.plot(losses, label=f"lr = {lr}")

plt.yscale("log")
plt.xlabel("iteration")
plt.ylabel("loss")
plt.legend()
plt.show()