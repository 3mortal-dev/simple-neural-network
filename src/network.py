from pathlib import Path
from urllib.request import urlretrieve
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
INPUT_PATH = DATA_DIR / "pneumoniamnist.npz"
OUTPUT_PATH = DATA_DIR / "pneumoniamnist_prepared.npz"
DATA_URL = "https://zenodo.org/records/10519652/files/pneumoniamnist.npz?download=1"


def download_if_missing(path: Path, url: str = DATA_URL):
    if path.exists():
        print(f"Found existing dataset at {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading pneumoniamnist.npz to {path} ...")
    urlretrieve(url, path)
    print("Download complete.")


def deduplicate(X, y):
    seen = set()
    keep = []
    for i, img in enumerate(X):
        h = img.tobytes()
        if h not in seen:
            seen.add(h)
            keep.append(i)
    return X[keep], y[keep]


def drop_overlap(X, y, ref_hashes):
    keep = np.array([img.tobytes() not in ref_hashes for img in X])
    return X[keep], y[keep], int((~keep).sum())


def prepare_data():
    if OUTPUT_PATH.exists():
        return
    download_if_missing(INPUT_PATH)
    raw = np.load(INPUT_PATH)

    X_train, y_train = raw["train_images"], raw["train_labels"]
    X_val, y_val = raw["val_images"], raw["val_labels"]
    X_test, y_test = raw["test_images"], raw["test_labels"]

    X_train, y_train = deduplicate(X_train, y_train)
    train_hashes = {img.tobytes() for img in X_train}
    X_val, y_val, _ = drop_overlap(X_val, y_val, train_hashes)
    X_test, y_test, _ = drop_overlap(X_test, y_test, train_hashes)

    X_train = X_train.reshape(len(X_train), -1).astype(np.float32) / 255.0
    X_val = X_val.reshape(len(X_val), -1).astype(np.float32) / 255.0
    X_test = X_test.reshape(len(X_test), -1).astype(np.float32) / 255.0

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUTPUT_PATH,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test
    )


# activation functions
def sigmoid(z):
    z = np.clip(z, -500, 500)   # stop overflow in exp
    return 1 / (1 + np.exp(-z))


def sigmoid_derivative(z):
    s = sigmoid(z)
    return s * (1 - s)


def relu(z):
    return np.maximum(0, z)


def relu_derivative(z):
    return (z > 0).astype(float)


def read_positive_int(message):
    while True:
        text = input(message)
        if text.strip().isdigit() and int(text) > 0:
            return int(text)
        print("please enter a number bigger than 0")


class NeuralNetwork:
    def __init__(self, n_inputs, n_outputs=1):
        self.n_inputs = n_inputs
        self.n_outputs = n_outputs
        self.layers = []
        self.weights = []
        self.biases = []
        self.act = None

    # take the network shape from the user
    def get_user_input(self):
        n_hidden = read_positive_int("Enter number of hidden layers: ")
        neurons = []
        for i in range(n_hidden):
            n = read_positive_int("Enter number of neurons in hidden layer " + str(i + 1) + ": ")
            neurons.append(n)

        act = input("Enter activation function (sigmoid or relu): ").lower()
        while act != "sigmoid" and act != "relu":
            act = input("wrong input, write sigmoid or relu: ").lower()

        return neurons, act

    # make the weights and biases of every layer
    def init_parameters(self, layers, act):
        np.random.seed(42)
        weights = []
        biases = []
        for i in range(1, len(layers)):
            if act == "relu":
                w = np.random.randn(layers[i - 1], layers[i]) * np.sqrt(2 / layers[i - 1])
            else:
                w = np.random.randn(layers[i - 1], layers[i]) * np.sqrt(1 / layers[i - 1])
            b = np.zeros((1, layers[i]))
            weights.append(w)
            biases.append(b)
        return weights, biases

    # forward propagation
    def forward(self, X):
        A = X
        Z_list = []
        A_list = [X] 

        # hidden layers
        for i in range(len(self.weights) - 1):
            Z = np.dot(A, self.weights[i]) + self.biases[i]
            if self.act == "relu":
                A = relu(Z)
            else:
                A = sigmoid(Z)
            Z_list.append(Z)
            A_list.append(A)

        # output layer: 1 neuron with sigmoid
        Z = np.dot(A, self.weights[-1]) + self.biases[-1]
        A = sigmoid(Z)
        Z_list.append(Z)
        A_list.append(A)

        cache = {"Z": Z_list, "A": A_list}
        return A, cache

    # build the whole network from user input
    def build_network(self):
        neurons, self.act = self.get_user_input()
        self.layers = [self.n_inputs] + neurons + [self.n_outputs]
        self.weights, self.biases = self.init_parameters(self.layers, self.act)
        print("network layers:", self.layers, "| activation:", self.act)
        return self.weights, self.biases, self.act

    def activation_derivative(self, Z):
        if self.act == "relu":
            return relu_derivative(Z)
        return sigmoid_derivative(Z)

    # Calculate the gradients
    def backward(self, y, output, cache):
        m = y.shape[0]

        # Gradients for all layers
        dW = [None] * len(self.weights)
        db = [None] * len(self.biases)

        # d l/a * d a/z
        # d l/z 
        delta = output - y

        dW[-1] = cache["A"][-2].T @ delta / m # d z/w = a from the previous layer
        db[-1] = np.sum(delta, axis=0, keepdims=True) / m # d z\b = 1

        # Move backward through hidden layers
        for l in range(len(self.weights) - 2, -1, -1):

            # delta_current = d l/z
            # delta_current = (d l/z next) * (d z next/a ) * (d a/z) 
            # delta_current = delta_next * layer weights * activation_derivative
            delta = (
                delta @ self.weights[l + 1].T
            ) * self.activation_derivative(cache["Z"][l])

            # Calculate gradients
            dW[l] = cache["A"][l].T @ delta / m # d z/w = a from the previous layer
            db[l] = np.sum(delta, axis=0, keepdims=True) / m # d z\b = 1

        return dW, db

    # update the parameters
    def update_parameters(self, dW, db, learning_rate=0.01):

        for l in range(len(self.weights)):

            # W = W - learning_rate * dW
            self.weights[l] -= learning_rate * dW[l]

            # b = b - learning_rate * db
            self.biases[l] -= learning_rate * db[l]


def compute_loss(y_true, y_pred):

    epsilon = 1e-15

    y_true = np.asarray(y_true).reshape(-1, 1)
    y_pred = np.asarray(y_pred).reshape(-1, 1)

    y_pred = np.clip(
        y_pred,
        epsilon,
        1 - epsilon
    )

    loss = -np.mean(
        y_true * np.log(y_pred)
        + (1 - y_true) * np.log(1 - y_pred)
    )

    return loss


def calculate_accuracy(y_true, y_pred):

    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)

    predicted_classes = (y_pred >= 0.5).astype(int)

    accuracy = np.mean(predicted_classes == y_true)

    return accuracy


def predict(model, image):

    image = np.asarray(image)
    image = image.reshape(1, -1)

    probabilities, cache = model.forward(image)

    probability = float(probabilities[0, 0])

    predicted_class = 1 if probability >= 0.5 else 0

    class_names = {
        0: "Normal",
        1: "Pneumonia"
    }

    print("Predicted Class:", class_names[predicted_class])

    return predicted_class


def evaluate(model, X_test, y_test):
    predictions, cache = model.forward(X_test)
    test_loss = compute_loss(y_test, predictions)
    test_accuracy = calculate_accuracy(y_test, predictions)

    y_true = np.asarray(y_test).reshape(-1)
    y_pred = (np.asarray(predictions).reshape(-1) >= 0.5).astype(int)

    tp = np.sum((y_true == 1) & (y_pred == 1))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))

    precision = tp / (tp + fp + 1e-15)
    recall = tp / (tp + fn + 1e-15)
    f1 = 2 * (precision * recall) / (precision + recall + 1e-15)

    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_accuracy * 100:.2f}%")
    print(f"Precision: {precision * 100:.2f}%")
    print(f"Recall: {recall * 100:.2f}%")
    print(f"F1-Score: {f1 * 100:.2f}%")
    return test_loss, test_accuracy


def train(model, X_train, y_train,
          X_val, y_val,
          epochs=10,
          batch_size=64,
          learning_rate=0.01):

    y_train = np.asarray(y_train).reshape(-1, 1)
    y_val = np.asarray(y_val).reshape(-1, 1)

    if batch_size <= 0:
        raise ValueError("Batch size must be positive")

    best_val_loss = float("inf")
    best_weights = None
    best_biases = None

    for epoch in range(epochs):

        indices = np.random.permutation(len(X_train))

        X_shuffled = X_train[indices]
        y_shuffled = y_train[indices]

        total_loss = 0

        for start in range(0, len(X_train), batch_size):

            end = start + batch_size

            X_batch = X_shuffled[start:end]
            y_batch = y_shuffled[start:end]

            # Forward
            output, cache = model.forward(X_batch)

            # Loss
            loss = compute_loss(y_batch, output)

            # Backpropagation
            dW, db = model.backward(
                y_batch, output, cache
            )

            # Update
            model.update_parameters(
                dW, db, learning_rate
            )

            total_loss += loss * len(X_batch)

        train_loss = total_loss / len(X_train)

        # Validation
        val_output, _ = model.forward(X_val)

        val_loss = compute_loss(y_val, val_output)

        val_accuracy = calculate_accuracy(
            y_val, val_output
        )

        # Save best model
        if val_loss < best_val_loss:

            best_val_loss = val_loss

            best_weights = [
                w.copy() for w in model.weights
            ]

            best_biases = [
                b.copy() for b in model.biases
            ]

        print(f"Epoch {epoch + 1}/{epochs}")
        print(f"Training Loss: {train_loss:.4f}")
        print(f"Validation Loss: {val_loss:.4f}")
        print(f"Validation Accuracy: {val_accuracy * 100:.2f}%")
        print("-" * 35)

    # Restore best parameters
    model.weights = best_weights
    model.biases = best_biases

    print("Best Validation Loss:", best_val_loss)

    return model


# Prepare and load dataset
prepare_data()
data = np.load(OUTPUT_PATH)

X_train = data["X_train"]
y_train = data["y_train"]

X_val = data["X_val"]
y_val = data["y_val"]

X_test = data["X_test"]
y_test = data["y_test"]


# Create model
nn = NeuralNetwork(X_train.shape[1])

nn.build_network()


# Train model
nn = train(
    nn,
    X_train,
    y_train,
    X_val,
    y_val,
    epochs=10,
    batch_size=64,
    learning_rate=0.01
)


# Evaluate model on the full test set
evaluate(nn, X_test, y_test)

# Predict 5 test samples
print("\nTesting 5 test samples:")

class_names = {
    0: "Normal",
    1: "Pneumonia"
}

correct = 0

for i in range(5):
    actual_class = int(y_test[i][0])
    predicted_class = predict(nn, X_test[i])

    if predicted_class == actual_class:
        correct += 1

    print(f"Image {i + 1}/5")
    print("Actual:", class_names[actual_class])
    print("Predicted:", class_names[predicted_class])
    print("Correct:", predicted_class == actual_class)
    print("-" * 35)

print(f"\nCorrect out of 5: {correct}/5")