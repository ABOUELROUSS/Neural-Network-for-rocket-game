from Neuron import Network 

Net = Network([2,1,2])
print(Net.forward_pass([0.5,0.8]))