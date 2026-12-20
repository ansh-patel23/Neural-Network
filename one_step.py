import numpy as np

# ---------- Input and layer 1 ----------
x = np.array([[2], [3]])

W1 = np.array([
    [0.5, 0.2],
    [0.1, 0.4],
    [0.3, 0.6]
])

b1 = np.array([
    [1],
    [2],
    [-1]
])


def forward_layer(W, x, b):
    z = (W @ x) + b
    a = np.maximum(0, z)
    return z, a


def relu_derivative(z):
    d = np.where(z > 0, 1, 0)
    return d


z1, a1 = forward_layer(W1, x, b1)
print(z1)
# ---------- Layer 2 ----------
W2 = np.array([
    [0.2, 0.5, 0.3],
    [0.4, 0.1, 0.6]
])

b2 = np.array([
    [0.5],
    [-0.5]
])

z2, a2 = forward_layer(W2, a1, b2)

# ---------- Loss ----------
y = np.array([
    [4],
    [2]
])

def loss(a, y):
  val = np.mean((a - y) ** 2)
  return round(val, 3) 


# ---------- Backprop: output delta (Lesson 10) ----------
def output_delta(a, y, r_d):
    loss_activation_derivative = a - y

    delta = loss_activation_derivative * r_d
    return delta


delta2 = output_delta(a2, y, relu_derivative(z2))
print(delta2.shape)
print(delta2)

# ---------- Backprop: weight and bias gradients (Lesson 10b, your current task) ----------
def weight_gradient(delta, previous_activation):
    g = delta @ previous_activation.T
    return g


def bias_gradient(delta):
    g = delta
    return g


dW2 = weight_gradient(delta2, a1)
db2 = bias_gradient(delta2)
print(dW2)
print(db2)

# Hidden Layer Delta

def hidden_delta(W_next, delta_next, z):
    dl_da = (W_next.T @ delta_next)
    delta = dl_da * relu_derivative(z)
    return delta

delta1 = hidden_delta(W2, delta2, z1)
print(delta1)
print(delta1.shape)

dW1 = delta1 @ x.T
db1 = delta1

print(dW1)
print(db1)

def update_parameters(W, dW, b, db, learning_rate):
    updated_w = W - (learning_rate * dW)
    updated_b = b - (learning_rate * db)
    return updated_w, updated_b

new_W1, new_b1 = update_parameters(W1, dW1, b1, db1, 0.01)
new_z1, new_a1 = forward_layer(new_W1, x, new_b1)
new_W2, new_b2 = update_parameters(W2, dW2, b2, db2, 0.01)
new_z2, new_a2 = forward_layer(new_W2, new_a1, new_b2)
new_loss = loss(new_a2, y)

print(new_loss)

print(new_a2)