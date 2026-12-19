import numpy as np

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

    test_accuracy = calculate_accuracy(
        y_test,
        predictions
    )

    print("Test Loss:", test_loss)
    print("Test Accuracy:", test_accuracy * 100, "%")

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
