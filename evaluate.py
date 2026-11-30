# runs the robot from all 25 possible starting positions and evaluates how well the neural net does

import torch
from model import CoverageNet
from environment import Environment

model = CoverageNet()
model.load_state_dict(torch.load("model.pt", weights_only=True))
model.eval()# switches the net to evaluation mode

#simulates the robot from a given starting position
def simulate(position):
    env = Environment(position=position)
    steps = 0
    with torch.no_grad():
        while env.get_coverage() < 100 and steps < 100:
            state = env.get_state()
            prediction = model(state)
            action = torch.argmax(prediction).item()
            env.move(action)
            steps += 1
    return env.get_coverage()

#creates a tensor to store the map coverage for each starting position
results = torch.zeros((5, 5))
for row in range(5):
    for col in range(5):
        coverage = simulate((row, col))
        results[row, col] = coverage
print(results)    

# Performance stats across all 25 simulations
print("Average coverage:", results.mean().item())
print("Best coverage:", results.max().item())
print("Worst coverage:", results.min().item())
print("Successful runs:", (results == 100).sum().item())

