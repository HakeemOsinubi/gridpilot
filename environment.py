#creates a grid environment(map) the robot is going to be navigating.

import torch

class Environment:
    def __init__(self, size = 5, position=None):
        self.size = size
        # 0 is an unvisited cell and 1 represents a visited cell
        self.map = torch.zeros((size,size))
        center = int(size/2)
        if position is None:
            self.position = (center,center)
        else:
            self.position = position
        self.map[self.position] = 1
    
    def get_coverage(self): # percentage of cells covered
        visited = self.map.sum().item() #adds all the elements in the map 
        total = self.map.numel() #returns the number of elements
        coverage = (visited/total)*100
        return coverage
        
    def move(self, action):
        directions = {
            0: (-1, 0),  #up
            1: (1, 0),   #down
            2: (0, -1),  #left
            3: (0, 1)    #right
        }
        if action not in directions:
            raise ValueError("Invalid action")
        row, col = self.position
        dr, dc = directions[action]
        new_row = row + dr
        new_col = col + dc
        #boundary check
        if not (0 <= new_row < self.size and 0 <= new_col < self.size):
            return False
        self.position = (new_row, new_col)
        self.map[self.position] = 1 #mark the cell as visited
        return True
    # returns a 27 element tensor where the first 25 elements are the map cells
    # and the last 2 elements are the robot's position.
    def get_state(self):
        coverage = self.map.flatten()
        position = torch.tensor(self.position, dtype =torch.float32)
        return torch.cat((coverage, position))
   
#quick test
if __name__ == "__main__":
    env = Environment()
    for _ in range(3):
        print(env.move(0))
    print(env.get_state())
    print(env.get_state().shape)
