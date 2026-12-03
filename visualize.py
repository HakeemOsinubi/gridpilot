# visualizes the robot's attempt to cover the map

import matplotlib
matplotlib.use("TkAgg")

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import torch
from environment import Environment
from model import CoverageNet

model = CoverageNet()
model.load_state_dict(torch.load("model.pt", weights_only=True))
model.eval()

env = Environment(position=(2,2))

image = plt.imshow(env.map.numpy(), cmap="Greens", vmin=0, vmax=1)

row, col = env.position
robot = plt.scatter(col, row, color="blue", s=200)

plt.xticks([0.5, 1.5, 2.5, 3.5])
plt.yticks([0.5, 1.5, 2.5, 3.5])
plt.grid(color="black")

plt.legend(handles=[
    Patch(facecolor="#f7fcf5", edgecolor="black", label="Unvisited"),
    Patch(facecolor="#00441b", label="Visited"),
    Patch(facecolor="blue", label="Robot")
], loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3)

plt.tight_layout()
plt.title("GridPilot V1")
plt.pause(1)
steps = 0
with torch.no_grad():
    while env.get_coverage() < 100 and steps < 100:
        state = env.get_state()
        prediction = model(state)
        action = torch.argmax(prediction).item()
        env.move(action)
        steps += 1      
        image.set_data(env.map.numpy())
        row, col = env.position
        robot.set_offsets([[col, row]])
        plt.title(f"GridPilot V1 | Step: {steps} | Coverage: {env.get_coverage():.0f}%")
        plt.pause(0.2)

plt.show()
