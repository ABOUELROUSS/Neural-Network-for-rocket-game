import numpy as np
import random

class Neuron:
    def __init__(self, inputs_num):

        #placeholders

        self.bias = random.uniform(-1, 1)
        self.weights = np.random.uniform(-1, 1, size = inputs_num)
        self.delta_weights = np.zeros_like(self.weights)
        self.activation_value = 0

    def activate (self, inputs):

        
        #this loop calculates the output of the neuron before applying activation fn
        # using dot product for better performance
        total_input = np.dot(inputs, self.weights) + self.bias

        #sigmoid
        self.activation_value = 1 / (1 + np.exp(-total_input))
        return self.activation_value
        
    #ask about this fn
    def weight_multiplication(self, weight):
        return self.activation_value * weight

class Layer:
    def __init__(self, num_neurons, num_inputs_per_neuron):

        self.neurons = []
        #needed for backpropagation
        self.last_input = None
        self.last_output = None

        for n in range (num_neurons):
            neuron = Neuron(num_inputs_per_neuron) #initiate object
            self.neurons.append(neuron)

    def forward_pass(self, inputs):
        self.last_input = np.array(inputs)
        outputs = []
        for neuron in self.neurons:
            output = neuron.activate(inputs) #composite design pattern 
            outputs.append(output)
        self.last_output = np.array(outputs)    
        return self.last_output            
        
class Network:
    def __init__(self, layer_sizes):
        self.layers = []
        self.learning_rate = 0.6
        self.momentum = 0.5

        for i in range (1, len(layer_sizes)):
            layer = Layer(layer_sizes[i], layer_sizes[i-1])
            self.layers.append(layer)

    def forward_pass (self, inputs):
        output = inputs #temporarily storing the input
        for layer in self.layers:
            output = layer.forward_pass(output)
        return output           
        
#testing with a forward pass
Net = Network([2,1,2])
output = Net.forward_pass([0.5, 0.8])
print(output)
