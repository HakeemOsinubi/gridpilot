#creates the neural network

import torch
import torch.nn as nn

class CoverageNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = nn.Linear(27, 32) #hidden layer: 27 inputs connected to 32 hidden neurons
        self.output = nn.Linear(32,4)
        
    #takes in a current state and gives each output neuron(next action) a score  
    def forward(self, x):
        x = self.hidden(x)
        x = torch.relu(x) #keeps the neuron outputs non-negative like sigmoid
        x = self.output(x)
        return x
