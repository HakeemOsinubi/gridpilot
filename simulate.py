#simulates the robot's movement from a predetermined starting position using the trained neural net.

import torch
from model import CoverageNet
from environment import Environment

model = CoverageNet()
model.load_state_dict(torch.load("model.pt", weights_only=True))
env = Environment(position=(0,4)) #one of the test starting positions

steps = 0
with torch.no_grad():
    while env.get_coverage() < 100 and steps < 100: #more than a 100 steps is ridiculous so just stop :_) 
        state = env.get_state()
        prediction = model(state)
        action = torch.argmax(prediction).item()
        env.move(action)
        steps += 1
        print(steps, env.position, env.get_coverage())
print("coverage:", env.get_coverage())
print(env.map)
