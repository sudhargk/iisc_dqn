# Define memory for Experience Replay
from collections import deque
import random
class ReplayMemory():
    def __init__(self, maxlen, seed=None, num_actions=None):
        self.num_actions = num_actions
        
        if num_actions:
            # Balanced Memory: Separate buffer for each action
            # Divide total capacity by number of actions
            self.buffer_size = int(maxlen // num_actions)
            self.num_actions = int(num_actions)
            self.action_buffers = [deque([], maxlen=self.buffer_size) for _ in range(self.num_actions)]
            self.is_balanced = True
        else:
            # Standard Memory
            self.memory = deque([], maxlen=maxlen)
            self.is_balanced = False

        # Optional seed for reproducibility
        if seed is not None:
            random.seed(seed)

    def append(self, transition):
        if self.is_balanced:
            # Extract action from transition (state, action, new_state, reward, terminated)
            # Action is the 2nd element (index 1)
            action_tensor = transition[1] 
            action_idx = action_tensor.item()
            
            # Safety check
            if 0 <= action_idx < self.num_actions:
                self.action_buffers[action_idx].append(transition)
            else:
                # Fallback for invalid action (shouldn't happen)
                self.action_buffers[0].append(transition)
        else:
            self.memory.append(transition)

    def sample(self, sample_size):
        if self.is_balanced:
            samples = []
            samples_per_action = sample_size // self.num_actions
            remainder = sample_size % self.num_actions
            
            for i in range(self.num_actions):
                buffer = self.action_buffers[i]
                count = samples_per_action
                if i < remainder:
                    count += 1
                
                if len(buffer) >= count:
                    samples.extend(random.sample(buffer, count))
                elif len(buffer) > 0:
                    # Not enough samples, take what we have and duplicate random ones
                    samples.extend(buffer) # Take all
                    # Fill remaining with random choices from this buffer
                    needed = count - len(buffer)
                    samples.extend(random.choices(buffer, k=needed))
                else:
                    # Buffer empty! Try to fill from other buffers
                    # This is a fallback to prevent crash, though ideally shouldn't happen after warmup
                    pass 
            
            # If we still don't have enough (e.g. empty buffers), fill from any available
            if len(samples) < sample_size:
                all_data = []
                for buf in self.action_buffers:
                    all_data.extend(buf)
                
                if len(all_data) > 0:
                    needed = sample_size - len(samples)
                    samples.extend(random.choices(all_data, k=needed))
            
            random.shuffle(samples) # Shuffle to mix actions in the batch
            return samples
        else:
            return random.sample(self.memory, sample_size)

    def __len__(self):
        if self.is_balanced:
            return sum(len(buf) for buf in self.action_buffers)
        else:
            return len(self.memory)