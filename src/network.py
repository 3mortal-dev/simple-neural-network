import numpy as np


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


# ask again until the user writes a number bigger than 0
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
        # layers = [input size, hidden1, hidden2, ..., output size]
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
        A_list = [X]   # A_list[0] is the input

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

        # cache is needed by member 3 in backpropagation
        cache = {"Z": Z_list, "A": A_list}
        return A, cache

    # build the whole network from user input
    def build_network(self):
        neurons, self.act = self.get_user_input()
        self.layers = [self.n_inputs] + neurons + [self.n_outputs]
        self.weights, self.biases = self.init_parameters(self.layers, self.act)
        print("network layers:", self.layers, "| activation:", self.act)
        return self.weights, self.biases, self.act


if __name__ == "__main__":
    from prepare_pneumoniamnist import OUTPUT_PATH

    data = np.load(OUTPUT_PATH)
    X_train, y_train = data["X_train"], data["y_train"]

    nn = NeuralNetwork(X_train.shape[1])
    weights, biases, act = nn.build_network()

    output, cache = nn.forward(X_train[:5])
    print("output shape:", output.shape)
    print("probability of pneumonia:", output.ravel())
    print("predicted classes:", (output >= 0.5).astype(int).ravel())
    print("real classes:     ", y_train[:5].astype(int).ravel())
