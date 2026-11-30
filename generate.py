#generates training data using a teacher algorithm
#given the robot's current position and coverage, what should be the next move?
#temporary solution: find the nearest unvisited cell and move towards it


import torch
from environment import Environment

def teacher(env):
    unvisited = torch.nonzero(env.map==0) #gets the coordinates of unvisited cells
    position = env.position
    closest = float("inf") #positive infinity
    target = None
    # finds the closest unvisited cell
    for row, column in unvisited.tolist():
            distance = abs(position[0]-row) + abs(position[1]-column)
            if distance < closest:
                closest = distance
                target = (row,column)
    # they aren't any unvisited cells left
    if target is None:
        return None
    row, col = position
    target_row, target_col = target
    #choosing vertical movement before horizontal but either works 
    if target_row < row:
        return 0
    elif target_row > row:
        return 1
    elif target_col < col:
        return 2
    elif target_col > col:
        return 3

#getting the training data: for each state what action would the teacher take?
states = [] 
actions = []
starts = [] #identifies all 25 starting positions so I can use some for training and some for testing

# generates data from all 25 possible starting positions 
for row in range(5):
    for col in range(5):
        env = Environment(position=(row, col))
        #gets each possible state and the corresponding right next move
        while env.get_coverage() < 100:
            state = env.get_state()
            action = teacher(env)
            states.append(state)
            actions.append(action)
            starts.append(row * 5 + col) #converts the starting position to an ID from 0 -24
            env.move(action)

X = torch.stack(states) #combines all the states into one big tensor
y = torch.tensor(actions, dtype=torch.long) # correct next move for each state
torch.save({ "X": X, "y": y, "starts": torch.tensor(starts)}, "dataset.pt") #saves the tensors



