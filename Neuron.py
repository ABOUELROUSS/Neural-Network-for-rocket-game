import random
import math

class Neuron:
    def __init__(self, inputs_num):

        #placeholders

        self.bias = random.uniform(-1, 1)
        self.delta_bias = 0.0
        self.weights = [random.uniform(-1, 1) for _ in range(inputs_num)]
        self.delta_weights = [0.0] * inputs_num
        self.activation_value = 0

    def activate (self, inputs):

        
        #this loop calculates the output of the neuron before applying activation fn
        # using dot product for better performance
        total_input = self.bias
        for i in range(len(inputs)):
            total_input += inputs[i] * self.weights[i]

        #sigmoid
        self.activation_value = 1 / (1 + math.exp(-total_input))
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
        
        self.last_input = list(inputs) 
        outputs = []
        for neuron in self.neurons:
            output = neuron.activate(inputs) #composite design pattern 
            outputs.append(output)
        self.last_output = outputs
        return self.last_output            
        
class Network:
    def __init__(self, layer_sizes):
        self.layers = []
        self.learning_rate = 0.1
        self.momentum = 0.06
        self.lamda = 1 

        for i in range (1, len(layer_sizes)):
            layer = Layer(layer_sizes[i], layer_sizes[i-1])
            self.layers.append(layer)

    def forward_pass (self, inputs):
        output = inputs #temporarily storing the input
        for layer in self.layers:
            output = layer.forward_pass(output)
        return output    

    def output_local_gradient (self, network_output, target):
        gradients = []
        for i in range(len(network_output)):
                out_value = network_output[i]
                target_value = target[i]
                error = target_value - out_value
                gradients.append(error * self.lamda * out_value * (1 - out_value))
        return gradients 
        

    def hidden_local_gradient (self, layer_output, output_layer_gradients, next_weights):
       
        num_hidden_neurons = len(layer_output)
        num_output_neurons = len(output_layer_gradients)
        result = []
        for i in range(num_hidden_neurons):
            weighted_sum = 0
            for j in range(num_output_neurons):
                weighted_sum += output_layer_gradients[j] * next_weights[j][i]
            result.append(weighted_sum * self.lamda * layer_output[i] * (1 - layer_output[i]))
        return result


    def back_propagate (self, target):
        
        output_layer = self.layers[-1] # the last layer
        output = output_layer.last_output
        
        output_weights = []
        for neuron in output_layer.neurons:
            output_weights.append(neuron.weights)
        
        output_layer_gradients = self.output_local_gradient(output, target)#computing the local gradients
        

        hidden_layer = self.layers[-2] # the second last layer
        hidden_output = hidden_layer.last_output
        hidden_layer_gradients = self.hidden_local_gradient(hidden_output, output_layer_gradients, output_weights)#computing the local gradients
    
        def update_layer(layer, gradients, inputs):
            for neuron_index in range(len(layer.neurons)):
                neuron = layer.neurons[neuron_index]
                local_gradient = gradients[neuron_index]

                for weight_index in range(len(neuron.weights)):
                    delta_w = self.learning_rate * local_gradient * inputs[weight_index]
                    delta_w += self.momentum * neuron.delta_weights[weight_index]
                    neuron.weights[weight_index] += delta_w
                    neuron.delta_weights[weight_index] = delta_w

                delta_bias = self.learning_rate * local_gradient + self.momentum * neuron.delta_bias
                neuron.bias += delta_bias
                neuron.delta_bias = delta_bias


        update_layer(output_layer, output_layer_gradients, output_layer.last_input)
        update_layer(hidden_layer, hidden_layer_gradients, hidden_layer.last_input)

               






        

  


#hidden_layers_size = 7



        

