import random
import tensorflow as tf
import math
import json 

mnist = tf.keras.datasets.mnist
(x_train, y_train), (x_test, y_test) = mnist.load_data()

x_train = x_train.reshape(-1, 784).astype('float32') / 255.0
x_test = x_test.reshape(-1, 784).astype('float32') / 255.0

x_train = x_train.tolist()
x_test = x_test.tolist()

def create_matrix(rows, cols):
    arr = []
    for _ in range(rows):
        arr.append([0] * cols)
    return arr
def add_matrix(matrix1, matrix2):
    rows = len(matrix1)
    cols = len(matrix1[0])
    if rows != len(matrix2):
        print("Add mismatch row dimensions")
        return
    if cols != len(matrix2[0]):
        print("Add mismach column dimensions")
        return
    result = create_matrix(rows, cols)
    for i in range(rows):
        for j in range(cols):
            result[i][j] = matrix1[i][j] + matrix2[i][j]
    return result
def subtract_matrix(matrix1, matrix2):
    rows = len(matrix1)
    cols = len(matrix1[0])
    if rows != len(matrix2):
        print("Subtract mismatch row dimensions")
        return
    if cols != len(matrix2[0]):
        print("Subtract mismach column dimensions")
        return
    result = create_matrix(rows, cols)
    for i in range(rows):
        for j in range(cols):
            result[i][j] = matrix1[i][j] - matrix2[i][j]
    return result
def hadamard_product(matrix1, matrix2):
    rows = len(matrix1)
    cols = len(matrix1[0])
    if rows != len(matrix2):
        print("Hadamard mismatch row dimensions")
        return
    if cols != len(matrix2[0]):
        print("Hadamard mismach column dimensions")
        return
    result = create_matrix(rows, cols)
    for i in range(rows):
        for j in range(cols):
            result[i][j] = matrix1[i][j] * matrix2[i][j]
    return result
def scalar_multiply_matrix(scalar, matrix):
    result_matrix = create_matrix(len(matrix), len(matrix[0]))
    for i in range(len(matrix)):
        for j in range(len(matrix[0])):
            result_matrix[i][j] = matrix[i][j] * scalar
    return result_matrix
def sum_squares_matrix(matrix):
    total = 0
    for i in range(len(matrix)):
        total += ((matrix[i][0]) ** 2)
    return total
def multiply_matrix(matrix1, matrix2):
    total_rows = len(matrix1)
    total_cols = len(matrix2[0])
    inner = len(matrix2)
    if inner != len(matrix1[0]):
        print("Multiply Dimension Mismatch")
        return
    result_matrix = create_matrix(total_rows, total_cols)

    for i in range(total_rows):
        for j in range(total_cols):
            dot = 0
            for k in range(inner):
                dot += matrix1[i][k] * matrix2[k][j]
            result_matrix[i][j] = dot
    return result_matrix
def relu(value):
    return max(0.0, value)
def relu_matrix(matrix):
    result = create_matrix(len(matrix), len(matrix[0]))
    for i in range(len(matrix)):
        for j in range(len(matrix[0])):
            result[i][j] = relu(float(matrix[i][j]))
    return result
def relu_derivative(value):
    if (value <= 0):
        return 0
    return 1

def relu_derivative_matrix(matrix):
    result = create_matrix(len(matrix), len(matrix[0]))
    for i in range(len(matrix)):
        for j in range(len(matrix[0])):
            result[i][j] = relu_derivative(float(matrix[i][j]))
    return result
def transpose_matrix(matrix):
    rows = len(matrix[0])
    cols = len(matrix)
    result = create_matrix(rows, cols)
    for i in range(rows):
        for j in range(cols):
            result[i][j] = matrix[j][i]
    return result
def print_matrix_dimensions(matrix):
    print("Rows: ", len(matrix))
    print("Cols: ", len(matrix[0]))
class NeuralNetwork:
    def __init__(self, num_layers, neurons, learning_rate, batch_size, epochs):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.num_layers = num_layers
        self.neurons = neurons
        self.activations = []
        self.weights = []
        self.running_weight_correction = []
        self.running_bias_correction = []
        self.batch_size = batch_size
        self.errors = [None] * (self.num_layers-1)
        self.biases = []
        self.weighted_sum = []
        # self.create_random_weights()
        # self.create_random_biases()
    def load_weights_biases(self):
        with open("weights.txt", 'r') as file:
            self.weights = json.load(file)
        with open("biases.txt", 'r') as file:
            self.biases = json.load(file)
    def create_random_weights(self):
        for layer in range(1, self.num_layers):
            rows = self.neurons[layer]
            cols = self.neurons[layer-1]
            current_weights = create_matrix(rows, cols)
            for i in range(rows):
                for j in range(cols):
                    scale = math.sqrt(2 / self.neurons[layer-1])
                    current_weights[i][j] = random.uniform(-scale, scale)
            self.weights.append(current_weights)
    def create_random_biases(self):
        self.biases = []
        for layer in range(1, self.num_layers):
            rows = self.neurons[layer]
            cols = 1
            current_biases = create_matrix(rows, cols)
            self.biases.append(current_biases)
    def parse_input_layer(self, data):
        self.activations.append([[pixel] for pixel in data])
    def train(self, x_train_data, y_train_data):
        best_cost = float('inf')
        for i in range(self.epochs):
            x_new_train, y_new_train = self.shuffle_data(x_train_data, y_train_data)
            result = self.one_epoch_train(x_new_train, y_new_train)
            print(f"Epoch {i}/{self.epochs}   Cost: {result:.4f}")  
            if result < best_cost:
                best_cost = result
                with open("weights.txt", 'w') as file:
                    json.dump(self.weights, file)
                with open("biases.txt", 'w') as file:
                    json.dump(self.biases, file)
        print("Now testing data: ")
        self.test_accuracy(x_test, y_test)
    def shuffle_data(self, x_train_data, y_train_data):
        indices = list(range(len(x_train_data)))
        random.shuffle(indices)
        return [x_train_data[i] for i in indices], [y_train_data[i] for i in indices]
    def one_epoch_train(self, x_train_data, y_train_data):
        running_cost = 0
        current_batch_n = 0
        n = len(x_train_data)
        for i in range(n):
            mse = self.train_network_on_one_data(x_train_data[i], y_train_data[i])
            current_batch_n+=1
            if (current_batch_n == self.batch_size):
                # print("Gradient Decent Time")
                self.gradient_decent()
                current_batch_n = 0
            running_cost += mse
            # print("# " + str(i) + " Error: " + str(mse))
            if i % 10000 == 0:
                print("# " + str(i) + " Error: " + str(mse))
        running_cost = (1.0/(2.0*n)) * running_cost
        return running_cost
    def train_network_on_one_data(self, data, expected_result):
        self.activations = []
        self.weighted_sum = []
        self.errors = [None] * (self.num_layers-1)
        self.parse_input_layer(data)
        for layer in range(0, self.num_layers-1):
            matrix = add_matrix(multiply_matrix(self.weights[layer], self.activations[layer]), self.biases[layer])
            self.weighted_sum.append(matrix)
            if layer == self.num_layers - 2:
                self.activations.append(matrix)
            else:
                self.activations.append(relu_matrix(matrix))
        self.last_layer_activations = self.activations[len(self.activations)-1]
        expected_matrix = create_matrix(len(self.last_layer_activations), 1)
        expected_matrix[expected_result] = [1]
        self.last_layer_difference = subtract_matrix(self.last_layer_activations, expected_matrix)
        self.back_propogate()
        mse = sum_squares_matrix(self.last_layer_difference)
        # print("Output was ", self.activations[len(self.activations) - 1])
        # print("Expected Result : ", expected_result)
        return mse
    def calculate_last_layer_error(self):
        return self.last_layer_difference
    def back_propogate(self):
        last_layer_error = self.calculate_last_layer_error()
        self.errors[len(self.errors)-1] = last_layer_error
        for i in range(len(self.errors)-2, -1, -1):
            transposed_weights = transpose_matrix(self.weights[i+1])
            multiplication = multiply_matrix(transposed_weights, self.errors[i+1])
            derivative_matrix = relu_derivative_matrix(self.weighted_sum[i])
            a = hadamard_product(multiplication, derivative_matrix)
            self.errors[i] = a
        self.update_batch()
    def test_accuracy(self, x_test, y_test):
        correct = 0
        for i in range(len(x_test)):
            self.activations = []
            self.parse_input_layer(x_test[i])
            for layer in range(self.num_layers - 1):
                matrix = add_matrix(multiply_matrix(self.weights[layer], 
                        self.activations[layer]), self.biases[layer])
                if layer < self.num_layers - 2:
                    self.activations.append(relu_matrix(matrix)) 
                else:
                    self.activations.append(matrix)
            output = self.activations[-1]
            flat_output = [row[0] for row in output]
            predicted = flat_output.index(max(flat_output))
            if predicted == y_test[i]:
                correct += 1
        print(f"Accuracy: {correct/len(x_test)*100:.2f}%")
    def gradient_decent(self):
        for i in range(0, len(self.errors)):
            self.biases[i] = subtract_matrix(self.biases[i], scalar_multiply_matrix((self.learning_rate / float(self.batch_size)), self.running_bias_correction[i]))
            self.weights[i] = subtract_matrix(self.weights[i], scalar_multiply_matrix((self.learning_rate / float(self.batch_size)), self.running_weight_correction[i]))
        self.running_bias_correction = []
        self.running_weight_correction = []
    def update_batch(self):
        first_time = False
        if len(self.running_bias_correction) == 0:
            first_time = True
        for i in range(0, len(self.errors)):
            current_bias_correction = self.errors[i]
            current_weight_correction = multiply_matrix(self.errors[i], transpose_matrix(self.activations[i]))
            if first_time:
                self.running_bias_correction.append(current_bias_correction)
                self.running_weight_correction.append(current_weight_correction)
            else:
                self.running_bias_correction[i] = add_matrix(self.running_bias_correction[i], current_bias_correction)
                self.running_weight_correction[i] = add_matrix(self.running_weight_correction[i], current_weight_correction)
            
network = NeuralNetwork(4, [784, 128, 64, 10], 0.05, 32, 3)
network.load_weights_biases()
# network.train(x_train, y_train)
# print(x_test)
network.test_accuracy(x_test, y_test)
