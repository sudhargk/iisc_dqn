import torch
from torch import nn
import torch.nn.functional as F

class DQN(nn.Module):

    def __init__(self, state_dim, action_dim, hidden_dim=256, enable_dueling_dqn=True):
        super(DQN, self).__init__()

        self.enable_dueling_dqn=enable_dueling_dqn
        print("Initializing the DQN")
        self.hidden_layers = nn.ModuleList()
        self.fc1 = None
        
        # Check if hidden_dim is a list or int
        if isinstance(hidden_dim, int):
            self.fc1 = nn.Linear(state_dim, hidden_dim)
            in_dim = hidden_dim
        else:
            in_dim = state_dim
            for h_dim in hidden_dim:
                self.hidden_layers.append(nn.Linear(in_dim, h_dim))
                in_dim = h_dim

        if self.enable_dueling_dqn:
            # Value stream
            self.fc_value = nn.Linear(in_dim, 256)
            self.value = nn.Linear(256, 1)

            # Advantages stream
            self.fc_advantages = nn.Linear(in_dim, 256)
            self.advantages = nn.Linear(256, action_dim)

        else:
            self.output = nn.Linear(in_dim, action_dim)

    def forward(self, x):
        if self.fc1 is not None:
            x = F.relu(self.fc1(x))
        else:
            for layer in self.hidden_layers:
                x = F.relu(layer(x))

        if self.enable_dueling_dqn:
            # Value calc
            v = F.relu(self.fc_value(x))
            V = self.value(v)

            # Advantages calc
            a = F.relu(self.fc_advantages(x))
            A = self.advantages(a)

            # Calc Q
            Q = V + A - torch.mean(A, dim=1, keepdim=True)

        else:
            Q = self.output(x)

        return Q



class CNNDQN(nn.Module):
    def __init__(self, state_dim, action_dim, conv_layers=None, fc_layers=None, enable_dueling_dqn=True):
        super(CNNDQN, self).__init__()
        self.enable_dueling_dqn = enable_dueling_dqn
        print("Initializing the CNN")
        # Default to Nature DQN architecture if not specified
        if conv_layers is None:
            # (out_channels, kernel_size, stride)
            conv_layers = [
                (32, 8, 4),
                (64, 4, 2),
                (64, 3, 1)
            ]
        if fc_layers is None:
            fc_layers = [512]

        self.conv_layers = nn.ModuleList()
        
        # Input shape: (C, H, W)
        # The network dynamically calculates the output size of the conv layers
        # based on the input state_dim, so it works with any image size (e.g., 210x160, 84x84).
        in_channels = state_dim[0]
        
        # Create Conv layers
        for out_channels, kernel_size, stride in conv_layers:
            self.conv_layers.append(nn.Conv2d(in_channels, out_channels, kernel_size, stride))
            in_channels = out_channels
            
        # Calculate output size of conv layers
        def conv2d_size_out(size, kernel_size, stride):
            return (size - (kernel_size - 1) - 1) // stride + 1
            
        convw = state_dim[1]
        convh = state_dim[2]
        
        print(f"DEBUG: conv_layers={conv_layers}")
        for _, kernel_size, stride in conv_layers:
            convw = conv2d_size_out(convw, kernel_size, stride)
            convh = conv2d_size_out(convh, kernel_size, stride)
            print(f"DEBUG: After layer (k={kernel_size}, s={stride}): w={convw}, h={convh}")
            
        linear_input_size = convw * convh * in_channels
        print(f"DEBUG: linear_input_size={linear_input_size}, in_channels={in_channels}")
        
        # Create FC layers
        self.fc_layers = nn.ModuleList()
        in_dim = linear_input_size
        
        for h_dim in fc_layers:
            self.fc_layers.append(nn.Linear(in_dim, h_dim))
            in_dim = h_dim
        
        if self.enable_dueling_dqn:
            # Value stream
            self.fc_value = nn.Linear(in_dim, 1)
            # Advantages stream
            self.fc_advantages = nn.Linear(in_dim, action_dim)
        else:
            self.output = nn.Linear(in_dim, action_dim)

    def forward(self, x):
        for layer in self.conv_layers:
            x = F.relu(layer(x))
            
        x = x.view(x.size(0), -1) # Flatten
        
        for layer in self.fc_layers:
            x = F.relu(layer(x))
        
        if self.enable_dueling_dqn:
            v = self.fc_value(x)
            a = self.fc_advantages(x)
            Q = v + a - torch.mean(a, dim=1, keepdim=True)
        else:
            Q = self.output(x)
            
        return Q

if __name__ == '__main__':
    state_dim = 12
    action_dim = 2
    net = DQN(state_dim, action_dim)
    state = torch.randn(10, state_dim)
    output = net(state)
    print(output)
    
    # Test CNNDQN
    state_dim_cnn = (4, 84, 84)
    net_cnn = CNNDQN(state_dim_cnn, action_dim)
    state_cnn = torch.randn(10, *state_dim_cnn)
    output_cnn = net_cnn(state_cnn)
    print("CNNDQN Output:", output_cnn.shape)


