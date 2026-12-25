import numpy as np
import matplotlib.pyplot as plt
import random 
def loss(a, y):
    return np.mean((a - y) ** 2)

def relu_derivative(z):
    return np.where(z > 0, 1, 0)

def update_parameters(W, dW, b, db, learning_rate):
    updated_w = W - learning_rate * dW
    updated_b = b - learning_rate * db
    return updated_w, updated_b



def initialise_parameters(sizes, rng):
    W = []
    b = []
    for i in range(1 ,len(sizes)):
        s_d = np.sqrt(2/sizes[i-1])
        w_layer = rng.normal(0, s_d, size=(sizes[i], sizes[i-1]))
        b_layer = np.zeros((sizes[i], 1)) 
        W.append(w_layer)
        b.append(b_layer)
    return W, b


def forward(x, W, b):
    activations = [x]          
    zs = []
    for l in range(len(W)):   
        z = W[l] @ activations[-1] + b[l]
        if l == len(W)- 1:
            a = z
        else: 
            a = np.maximum(0, z) 
        zs.append(z)
        activations.append(a)
    return zs, activations


def backward(zs, activations, W, y):
    L = len(W)
    dW = [None] * L      
    db = [None] * L
    n = y.shape[0]
    delta = 2/n * (activations[-1] - y)
    for k in range(L-1, -1, -1):
        dW[k] = delta @ activations[k].T
        db[k] = delta
        if k > 0:
            delta = (W[k].T @ delta) * relu_derivative(zs[k-1])
    return dW, db

def network_loss(x, y, W, b):
    zs, activations = forward(x, W, b)
    return loss(activations[-1], y)


def gradient_check(x, y, W, b, layer, row, col, eps=1e-5):
    og_val = W[layer][row, col]

    W[layer][row, col] = og_val + eps
    L_plus = network_loss(x, y, W, b)

    W[layer][row, col] = og_val - eps
    L_minus = network_loss(x, y, W, b)

    W[layer][row, col] = og_val

    return (L_plus - L_minus) / (2*eps)


x = np.array([[2], [3]])
y = np.array([[4], [2]])


# W_toy = [np.array([[0.5, 0.2], [0.1, 0.4], [0.3, 0.6]]),
#          np.array([[0.2, 0.5, 0.3], [0.4, 0.1, 0.6]])]
# b_toy = [np.array([[1.0], [2.0], [-1.0]]),
#          np.array([[0.5], [-0.5]])]

# zs, activations = forward(x, W_toy, b_toy)
# dW, db = backward(zs, activations, W_toy, y)
# print("dW[0] =\n", dW[0])
# print("dW[1] =\n", dW[1])

# numerical = gradient_check(x, y, W_toy, b_toy, layer=0, row=0, col=0)
# print(f"\nTask C  backprop: {dW[0][0, 0]:.10f}   numerical: {numerical:.10f}")

 
def train(sizes, x, y, learning_rate, rng, iterations):
    W, b = initialise_parameters(sizes, rng)
    losses = []
    for i in range(iterations):
        zs, activations = forward(x, W, b)
        losses.append(loss(activations[-1], y))
        dW, db = backward(zs, activations, W, y)

        for k in range(len(W)):
            W[k], b[k] = update_parameters(W[k], dW[k], b[k], db[k], learning_rate)

    return losses, activations[-1]


print()
layer_sizes = [2, 8, 8, 2]
learning_rate = 0.01

seed_picker = np.random.default_rng()                 
seeds = seed_picker.integers(0, 100, size=3)      
print("Seeds used:", seeds)
# seeds = [1,42,67]
for seed in seeds:
    rng = np.random.default_rng(seed)
    losses, output = train(layer_sizes, x, y, learning_rate, rng, iterations=1000)

    print(f"Seed {seed}: first loss = {losses[0]:.3f}, final loss = {losses[-1]:.2e}, output = {output.ravel().round(3)}")
    plt.plot(losses, label=f"seed {seed}")


plt.yscale("log")
plt.xlabel("iteration")
plt.ylabel("loss")
plt.title(f"{layer_sizes} network, learning rate {learning_rate}")
plt.legend()
plt.show()


