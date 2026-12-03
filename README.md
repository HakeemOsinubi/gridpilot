# GridPilot: Robot Map Coverage Using Neural Networks

This is a project I'm currently working on to learn PyTorch and get a better understanding of neural networks.

The goal is to train a neural network to control a robot and cover an entire room. For now, I'm using a 5x5 grid with no obstacles.

## V1 Demonstration

| Successful run (100%) | Failed run (92%) |
|:---:|:---:|
| ![](media/success.gif) | ![](media/failure.gif) |

## Environment

Each cell in the grid is represented by a 0 or 1 depending on whether the robot has visited it.

The state of the environment is represented by a 27 element tensor containing:

- 25 elements representing the coverage map
- 2 elements representing the robot's current position

The robot has 4 possible actions: up, down, left and right.

## Training data

I'm currently using imitation learning. I wrote a teacher algorithm that finds the nearest unvisited cell using Manhattan distance and moves the robot towards it.

I ran the teacher from all 25 possible starting positions and generated 630 state-action pairs.

I used 20 starting positions for training and saved the other 5 for testing.

## Neural network

The network consists of:

- 27 input nodes
- 32 hidden neurons with ReLU activation
- 4 output neurons representing the possible actions

I trained the network for 30,000 epochs using SGD with a learning rate of 0.01 and cross entropy loss.

## Simulation and evaluation

After training, the network controls the robot without the teacher. The action with the highest output score is selected at each step.

I evaluated the network from all 25 starting positions with a limit of 100 steps per simulation.

### V1 results

- Average coverage: 97.92%
- Successful runs: 22/25
- Worst coverage: 64%

The network achieved full coverage from all 20 training positions and 2 of the 5 testing positions.

The main issue right now is that in some simulations, the robot repeatedly moves back and forth between two cells without increasing its coverage. I think the robot getting stuck might be a limitation of imitation learning. Since the network was trained on the teacher's decisions, it might not know what to do when it makes a mistake and ends up in a state it hasn't seen during training. I want to look into this more before moving on to V2.

## Visualization

I used Matplotlib to visualize the robot's movement and see what happens when the network makes a wrong decision.

White cells represent unvisited cells.

Green cells represent visited cells.

The blue dot represents the robot's current position.

The visualization also displays the number of steps taken and the current coverage percentage.

## Running the project

Install the dependencies:

```bash
pip install torch numpy matplotlib
```

On Ubuntu, install Tkinter for the visualization:

```bash
sudo apt install python3-tk
```

Generate the dataset and train the network:

```bash
python3 generate.py
python3 train.py
```

Run the simulation and evaluate the network:

```bash
python3 simulate.py
python3 evaluate.py
```

Visualize the robot's movement:

```bash
python3 visualize.py
```

The starting position can be changed in `visualize.py` to observe how the network performs from different positions.

## Next steps

- Figure out how to prevent the robot from getting stuck
- Introduce obstacles into the environment
- Try reinforcement learning

