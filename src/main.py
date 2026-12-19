import numpy as np

from network import NeuralNetwork
from prepare_pneumoniamnist import OUTPUT_PATH

from loss import train, evaluate, predict


# Load dataset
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


# Evaluate model
evaluate(nn, X_test, y_test)

print("\nTesting ALL test samples:")

class_names = {
    0: "Normal",
    1: "Pneumonia"
}

correct = 0

for i in range(len(X_test)):

    actual_class = int(y_test[i][0])

    predicted_class = predict(nn, X_test[i])

    if predicted_class == actual_class:
        correct += 1

    print(f"Image {i + 1}/{len(X_test)}")
    print("Actual:", class_names[actual_class])
    print("Predicted:", class_names[predicted_class])
    print("Correct:", predicted_class == actual_class)
    print("-" * 35)

print("\nFinal Test Results")
print("Total:", len(X_test))
print("Correct:", correct)
print("Incorrect:", len(X_test) - correct)
print("Accuracy:", correct / len(X_test) * 100, "%")