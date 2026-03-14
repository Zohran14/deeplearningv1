import random
import tensorflow as tf
import numpy as np
import math
import json 

mnist = tf.keras.datasets.mnist
(x_train, y_train), (x_test, y_test) = mnist.load_data()

x_train = x_train.reshape(-1, 784).astype('float32') / 255.0
x_test = x_test.reshape(-1, 784).astype('float32') / 255.0

def relu(x):
    return np.maximum(0, x)
def relu_derivative(x):
    return np.where(x > 0, 1, 0)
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
        loaded = np.load("weights.npz")
        self.weights = [loaded[key] for key in loaded]

        loaded = np.load("biases.npz")
        self.biases = [loaded[key] for key in loaded]
    def create_random_weights(self):
        for layer in range(1, self.num_layers):
            rows = self.neurons[layer]
            cols = self.neurons[layer-1]
            scale = math.sqrt(2 / cols)
            current_weights = np.random.uniform(-scale, scale, size=(rows, cols))
            self.weights.append(current_weights)
    def create_random_biases(self):
        for layer in range(1, self.num_layers):
            rows = self.neurons[layer]
            cols = 1
            current_biases = np.zeros((rows, cols), dtype=float)
            self.biases.append(current_biases)
    def parse_input_layer(self, data):
        self.activations.append(np.array(data).reshape(-1, 1))
    def train(self, x_train_data, y_train_data):
        best_cost = float('inf')
        for i in range(self.epochs):
            x_new_train, y_new_train = self.shuffle_data(x_train_data, y_train_data)
            result = self.one_epoch_train(x_new_train, y_new_train)
            print(f"Epoch {i+1}/{self.epochs}   Cost: {result:.4f}")  
            if result < best_cost:
                best_cost = result
                np.savez("weights.npz", *self.weights)
                np.savez("biases.npz", *self.biases)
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
                self.gradient_decent(self.batch_size)
                current_batch_n = 0
            running_cost += mse
            # print("# " + str(i) + " Error: " + str(mse))
            if i % 10000 == 0:
                # print("# " + str(i) + " Error: " + str(mse))
                pass
        if (current_batch_n > 0):
            self.gradient_decent(current_batch_n)
        running_cost = (1.0/(2.0*n)) * running_cost
        return running_cost
    def train_network_on_one_data(self, data, expected_result):
        self.activations = []
        self.weighted_sum = []
        self.errors = [None] * (self.num_layers-1)
        self.parse_input_layer(data)
        for layer in range(0, self.num_layers-1):
            matrix = (self.weights[layer] @ self.activations[layer]) + self.biases[layer]
            self.weighted_sum.append(matrix)
            if layer == self.num_layers - 2:
                self.activations.append(matrix)
            else:
                self.activations.append(relu(matrix))
        self.last_layer_activations = self.activations[len(self.activations)-1]
        expected_matrix = np.zeros((len(self.last_layer_activations), 1), dtype=float)
        expected_matrix[expected_result] = 1.0
        # print(expected_matrix)
        self.last_layer_difference = self.last_layer_activations - expected_matrix
        self.back_propogate()
        # print(self.last_layer_activations)
        mse = np.sum(np.square(self.last_layer_difference))
        # print("Output was ", self.activations[len(self.activations) - 1])
        # print("Expected Result : ", expected_result)
        return mse
    def calculate_last_layer_error(self):
        return self.last_layer_difference
    def back_propogate(self):
        last_layer_error = self.calculate_last_layer_error()
        self.errors[len(self.errors)-1] = last_layer_error
        for i in range(len(self.errors)-2, -1, -1):
            transposed_weights = np.transpose(self.weights[i+1])
            multiplication = transposed_weights @ self.errors[i+1]
            derivative_matrix = relu_derivative(self.weighted_sum[i])
            a = multiplication * derivative_matrix
            self.errors[i] = a
        self.update_batch()
    def test_accuracy(self, x_test, y_test):
        correct = 0
        for i in range(len(x_test)):
            self.activations = []
            self.parse_input_layer(x_test[i])
            for layer in range(self.num_layers - 1):
                matrix = (self.weights[layer] @ self.activations[layer]) + self.biases[layer]
                if layer < self.num_layers - 2:
                    self.activations.append(relu(matrix)) 
                else:
                    self.activations.append(matrix)
            output = self.activations[-1]
            flat_output = [row[0] for row in output]
            predicted = flat_output.index(max(flat_output))
            if predicted == y_test[i]:
                correct += 1
        print(f"Accuracy: {correct/len(x_test)*100:.2f}%")
    def gradient_decent(self, batch):
        for i in range(0, len(self.errors)):
            self.biases[i] = self.biases[i] - (self.running_bias_correction[i] * (float(self.learning_rate) / batch))
            self.weights[i] = self.weights[i] - (self.running_weight_correction[i] * (float(self.learning_rate) / batch))
        self.running_bias_correction = []
        self.running_weight_correction = []
    def update_batch(self):
        first_time = False
        if len(self.running_bias_correction) == 0:
            first_time = True
        for i in range(0, len(self.errors)):
            current_bias_correction = self.errors[i]
            current_weight_correction = self.errors[i] @ np.transpose(self.activations[i])
            if first_time:
                self.running_bias_correction.append(current_bias_correction)
                self.running_weight_correction.append(current_weight_correction)
            else:
                self.running_bias_correction[i] = self.running_bias_correction[i] + current_bias_correction
                self.running_weight_correction[i] = self.running_weight_correction[i] + current_weight_correction
            
network = NeuralNetwork(4, [784, 128, 64, 10], 0.05, 32, 3)
network.load_weights_biases()
# network.create_random_biases()
# network.create_random_weights()
network.train(x_train, y_train)
# print(x_test)
# network.test_accuracy(x_test, y_test)
