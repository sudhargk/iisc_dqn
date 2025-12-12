import gymnasium as gym
from wrappers import FireResetEnv, make_atari_env
import numpy as np

import matplotlib
import matplotlib.pyplot as plt

import random
import torch
from torch import nn
import torch.nn.functional as F
import yaml

from experience_replay import ReplayMemory
from experience_replay import ReplayMemory
from dqn import DQN, CNNDQN
from visualizer import DQNVisualizer

from datetime import datetime, timedelta
import argparse
import itertools

import os
import ale_py

gym.register_envs(ale_py)

# For printing date and time
DATE_FORMAT = "%m-%d %H:%M:%S"

# Directory for saving run info
RUNS_DIR = "runs"
os.makedirs(RUNS_DIR, exist_ok=True)

# 'Agg': used to generate plots as images and save them to a file instead of rendering to screen
matplotlib.use('Agg')

device = 'cuda' if torch.cuda.is_available() else 'cpu'
device = 'cpu'
# Deep Q-Learning Agent
class Agent():

    def __init__(self, hyperparameter_set):
        with open('hyperparameters.yml', 'r') as file:
            all_hyperparameter_sets = yaml.safe_load(file)
            hyperparameters = all_hyperparameter_sets[hyperparameter_set]
            # print(hyperparameters)

        self.hyperparameter_set = hyperparameter_set

        # Hyperparameters (adjustable)
        self.env_id             = hyperparameters['env_id']
        self.learning_rate_a    = hyperparameters['learning_rate_a']        # learning rate (alpha)
        self.discount_factor_g  = hyperparameters['discount_factor_g']      # discount rate (gamma)
        self.network_sync_rate  = hyperparameters['network_sync_rate']      # number of steps the agent takes before syncing the policy and target network
        self.replay_memory_size = hyperparameters['replay_memory_size']     # size of replay memory
        self.mini_batch_size    = hyperparameters['mini_batch_size']        # size of the training data set sampled from the replay memory
        self.epsilon_init       = hyperparameters['epsilon_init']           # 1 = 100% random actions
        self.epsilon_decay      = hyperparameters['epsilon_decay']          # epsilon decay rate
        self.epsilon_min        = hyperparameters['epsilon_min']            # minimum epsilon value
        self.epsilon_decay_interval = hyperparameters.get('epsilon_decay_interval', 1) # decay epsilon every n episodes
        self.learning_rate_decay = hyperparameters.get('learning_rate_decay', 1.0) # decay learning rate
        self.learning_rate_decay_interval = hyperparameters.get('learning_rate_decay_interval', 100000) # decay learning rate every n episodes
        self.clip_rewards       = hyperparameters.get('clip_rewards', False)
        self.gradient_clip_norm = hyperparameters.get('gradient_clip_norm', 0) # 0 means no clipping
        self.soft_update        = hyperparameters.get('soft_update', False)
        self.tau                = hyperparameters.get('tau', 1e-3)
        self.train_every_n_steps = hyperparameters.get('train_every_n_steps', 1)
        self.learning_starts    = hyperparameters.get('learning_starts', 5000) # SB3: start learning after this many steps
        self.gradient_steps     = hyperparameters.get('gradient_steps', 1) # SB3: -1 means train as many times as steps collected
        self.max_episode_steps  = hyperparameters.get('max_episode_steps', 0) # 0 means no limit
        self.save_policy        = hyperparameters.get('save_policy', 'best_episode') # best_episode, best_average, or both
        self.stop_on_reward     = hyperparameters['stop_on_reward']         # stop training after reaching this number of rewards
        self.fc1_nodes          = hyperparameters['fc1_nodes']
        self.env_make_params    = hyperparameters.get('env_make_params',{}) # Get optional environment-specific parameters, default to empty dict
        self.enable_double_dqn  = hyperparameters['enable_double_dqn']      # double dqn on/off flag
        self.enable_double_dqn  = hyperparameters['enable_double_dqn']      # double dqn on/off flag
        self.enable_dueling_dqn = hyperparameters['enable_dueling_dqn']     # dueling dqn on/off flag
        self.action_meanings    = hyperparameters.get('action_meanings', None)
        self.auto_fire          = hyperparameters.get('auto_fire', False)
        self.grayscale          = hyperparameters.get('grayscale', False)
        self.resize_scale       = hyperparameters.get('resize_scale', 1.0)
        self.conv_layers        = hyperparameters.get('conv_layers', None)
        self.fc_layers          = hyperparameters.get('fc_layers', None)
        self.exploration_action_probabilities = hyperparameters.get('exploration_action_probabilities', None)
        self.max_consecutive_actions = hyperparameters.get('max_consecutive_actions', 0)  # 0 means no limit
        self.balanced_sampling = hyperparameters.get('balanced_sampling', False)

        # Neural Network
        # Neural Network
        self.loss_fn_name = hyperparameters.get('loss_fn', 'mse').lower()
        if self.loss_fn_name == 'mse':
            self.loss_fn = nn.MSELoss()
        elif self.loss_fn_name == 'huber':
            self.loss_fn = nn.HuberLoss()
        elif self.loss_fn_name == 'smoothloss':
            self.loss_fn = nn.SmoothL1Loss()
        elif self.loss_fn_name == 'l1':
            self.loss_fn = nn.L1Loss()
        else:
            raise ValueError(f"Unsupported loss function: {self.loss_fn_name}")
        self.optimizer = None                # NN Optimizer. Initialize later.

        # Path to Run info
        self.LOG_FILE   = os.path.join(RUNS_DIR, f'{self.hyperparameter_set}.log')
        self.MODEL_FILE = os.path.join(RUNS_DIR, f'{self.hyperparameter_set}.pt')
        self.GRAPH_FILE = os.path.join(RUNS_DIR, f'{self.hyperparameter_set}.png')

    def state_to_tensor(self, state):
        # Handle batch or single state
        if isinstance(state, tuple):
             state = np.array(state)
        
        if self.is_image:
            # State is already (4, 84, 84) from FrameStack
            # Just convert to tensor and normalize
            state = torch.tensor(state, dtype=torch.float, device=device) / 255.0
        else:
            state = torch.tensor(state, dtype=torch.float, device=device)
        return state

    def run(self, is_training=True, render=False, resume=False):
        if is_training:
            start_time = datetime.now()
            last_graph_update_time = start_time

            log_message = f"{start_time.strftime(DATE_FORMAT)}: Training starting..."
            print(log_message)
            with open(self.LOG_FILE, 'w') as file:
                file.write(log_message + '\n')

        # Create instance of the environment.
        # Use "**self.env_make_params" to pass in environment-specific parameters from hyperparameters.yml.
        if self.env_id.startswith('ALE/') or 'NoFrameskip' in self.env_id:
             # Use optimized Atari wrappers
             render_mode = 'rgb_array' if render else None
             env = make_atari_env(self.env_id, render_mode=render_mode, **self.env_make_params)
        else:
             if render:
                  env = gym.make(self.env_id, render_mode='rgb_array', **self.env_make_params)
             else:
                  env = gym.make(self.env_id, render_mode=None, **self.env_make_params)
             
             # Apply FireResetEnv if specified (automatically presses FIRE on reset)
             if self.auto_fire:
                 env = FireResetEnv(env)
             
             # Apply max episode steps if specified (prevents hovering forever)
             if self.max_episode_steps > 0:
                 env = gym.wrappers.TimeLimit(env.unwrapped, max_episode_steps=self.max_episode_steps)

        # Number of possible actions
        
        num_actions = env.action_space.n

        # Get observation space size
        print(f"DEBUG: env.observation_space.shape={env.observation_space.shape}")
        if len(env.observation_space.shape) == 3:
            # Image input: (C, H, W) from FrameStack (4, 84, 84)
            c, h, w = env.observation_space.shape
            num_states = (c, h, w)
            self.is_image = True
        else:
            num_states = env.observation_space.shape[0] # Expecting type: Box(low, high, (shape0,), float64)
            self.is_image = False

        # List to keep track of rewards collected per episode.
        rewards_per_episode = []

        # Create policy and target network. Number of nodes in the hidden layer can be adjusted.
        if self.is_image:
            policy_dqn = CNNDQN(num_states, num_actions, self.conv_layers, self.fc_layers, self.enable_dueling_dqn).to(device)
        else:
            policy_dqn = DQN(num_states, num_actions, self.fc1_nodes, self.enable_dueling_dqn).to(device)

        # Print model parameter count
        param_count = sum(p.numel() for p in policy_dqn.parameters())
        print(f"Model Parameters: {param_count}")
        if is_training:
            with open(self.LOG_FILE, 'a') as file:
                file.write(f"Model Parameters: {param_count}\n")

        if is_training:
            # Initialize epsilon
            epsilon = self.epsilon_init

            # Initialize replay memory
            memory = ReplayMemory(self.replay_memory_size, num_actions=num_actions if self.balanced_sampling else None)

            # Create the target network and make it identical to the policy network
            if self.is_image:
                target_dqn = CNNDQN(num_states, num_actions, self.conv_layers, self.fc_layers, self.enable_dueling_dqn).to(device)
            else:
                target_dqn = DQN(num_states, num_actions, self.fc1_nodes, self.enable_dueling_dqn).to(device)
            target_dqn.load_state_dict(policy_dqn.state_dict())

            if resume and os.path.exists(self.MODEL_FILE):
                print(f"Resuming training from {self.MODEL_FILE}...")
                policy_dqn.load_state_dict(torch.load(self.MODEL_FILE, map_location=device))
                target_dqn.load_state_dict(policy_dqn.state_dict())

            # Policy network optimizer. "Adam" optimizer can be swapped to something else.
            self.optimizer = torch.optim.Adam(policy_dqn.parameters(), lr=self.learning_rate_a)

            # List to keep track of epsilon decay
            epsilon_history = []

            # Track number of steps taken. Used for syncing policy => target network.
            step_count=0

            # Track best reward
            best_reward = -9999999
            best_average_reward = -9999999
        else:
            # Load learned policy
            policy_dqn.load_state_dict(torch.load(self.MODEL_FILE, map_location=device))

            # switch model to evaluation mode
            policy_dqn.eval()

        if render:
            visualizer = DQNVisualizer(env)

        # Train INDEFINITELY, manually stop the run when you are satisfied (or unsatisfied) with the results
        for episode in itertools.count():

            state, _ = env.reset()  # Initialize environment. Reset returns (state,info).
            # state = self.preprocess_state(state) # REMOVED: Keep state as numpy array to save memory

            terminated = False      # True when agent reaches goal or fails
            truncated = False       # True when episode times out (max steps)
            episode_reward = 0.0    # Used to accumulate rewards per episode
            episode_rewards_history = [] # History of rewards for this episode
            step_rewards_history = [] # History of individual step rewards (for debugging)
            manual_action = None    # Manual override action
            action_history = []     # Track recent actions for diversity constraint

            # Perform actions until episode terminates, truncates, or reaches max rewards
            while(not terminated and not truncated and episode_reward < self.stop_on_reward):

                # Select action based on epsilon-greedy
                if manual_action is not None:
                    action = torch.tensor(manual_action, dtype=torch.int64, device=device)
                    manual_action = None # Reset after using
                elif is_training and random.random() < epsilon:
                    # select random action with diversity constraint
                    available_actions = list(range(num_actions))
                    
                    # Apply action diversity constraint during exploration
                    if self.max_consecutive_actions > 0 and len(action_history) >= self.max_consecutive_actions:
                        # Check if last N actions are all the same
                        recent_actions = action_history[-self.max_consecutive_actions:]
                        if len(set(recent_actions)) == 1:  # All same action
                            # Exclude the repeated action from selection
                            repeated_action = recent_actions[0]
                            available_actions = [a for a in available_actions if a != repeated_action]
                    
                    # Select from available actions
                    if self.exploration_action_probabilities and len(available_actions) == num_actions:
                        # Use custom probabilities if no actions are excluded
                        action = np.random.choice(num_actions, p=self.exploration_action_probabilities)
                    elif len(available_actions) > 0:
                        # Uniform random from available actions
                        action = np.random.choice(available_actions)
                    else:
                        # Fallback (shouldn't happen)
                        action = env.action_space.sample()
                    
                    action = torch.tensor(action, dtype=torch.int64, device=device)
                else:
                    # select best action
                    with torch.no_grad():
                        # state.unsqueeze(dim=0): Pytorch expects a batch layer, so add batch dimension i.e. tensor([1, 2, 3]) unsqueezes to tensor([[1, 2, 3]])
                        # policy_dqn returns tensor([[1], [2], [3]]), so squeeze it to tensor([1, 2, 3]).
                        # argmax finds the index of the largest element.
                        q_values = policy_dqn(self.state_to_tensor(state).unsqueeze(dim=0)).squeeze()
                        action = q_values.argmax()

                # Execute action. Truncated and info is not used.
                new_state,reward,terminated,truncated,info = env.step(action.item())
                # Accumulate rewards
                episode_reward += reward
                episode_rewards_history.append(episode_reward)

                # Convert new state and reward to tensors on device
                # new_state = self.preprocess_state(new_state) # REMOVED: Keep state as numpy array
                
                # Clip rewards if enabled
                if self.clip_rewards:
                    reward = max(min(reward, 1.0), -1.0)
                
                # Track step reward for debugging

                # Track step reward for debugging
                if render:
                    step_rewards_history.append(reward)
                # reward = torch.tensor(reward, dtype=torch.float, device=device) # REMOVED: Keep reward as scalar

                if is_training:
                    # Diversity-based Memory Filtering
                    # Only store if we haven't repeated the same action too many times
                    should_store = True
                    if self.max_consecutive_actions > 0 and len(action_history) >= self.max_consecutive_actions:
                         recent_actions = action_history[-self.max_consecutive_actions:]
                         if len(set(recent_actions)) == 1:
                             should_store = False
                             if render and len(action_history) % 10 == 0:
                                 print(f" [Skipping Memory]", end="")

                    if should_store:
                        # Save experience into memory
                        memory.append((state, action.item(), new_state, reward, terminated))
                        # Increment step counter
                        step_count+=1

                else:
                    if (terminated or truncated):
                        print(f"Episode {episode} terminated={terminated} or truncated={truncated} with reward {episode_reward}")
                        break

                # Track action for diversity constraint
                if is_training:
                    action_history.append(action.item())
                    # Keep only recent actions to save memory
                    if len(action_history) > max(self.max_consecutive_actions, 100):
                        action_history.pop(0)
                
                # Move to the next state
                state = new_state
                
                if render:
                    keep_running, next_manual_action = visualizer.render(env, episode_reward, episode_rewards_history, action, q_values, is_training, num_actions, self.action_meanings, terminated, truncated)
                    if not keep_running:
                        terminated = True
                        return
                    if next_manual_action is not None:
                        manual_action = next_manual_action
                    if terminated or truncated:
                        import time
                        time.sleep(1.5) # Pause to show termination message

            # Keep track of the rewards collected per episode.
            rewards_per_episode.append(episode_reward)

            # Save model based on save_policy
            if is_training:
                average_reward = np.mean(rewards_per_episode[-50:])
                
                # Save on best single episode reward
                if self.save_policy in ['best_episode', 'both'] and episode_reward > best_reward:
                    improvement = (episode_reward - best_reward) / abs(best_reward) * 100 if best_reward != 0 else 0.0
                    log_message = f"{datetime.now().strftime(DATE_FORMAT)}: New best episode reward {episode_reward:0.1f} ({improvement:+.1f}%) at episode {episode}, saving model..."
                    print(log_message)
                    with open(self.LOG_FILE, 'a') as file:
                        file.write(log_message + '\n')
                    if self.save_policy == 'both':
                        torch.save(policy_dqn.state_dict(), self.MODEL_FILE.replace('.pt', '_best.pt'))
                    else:
                        torch.save(policy_dqn.state_dict(), self.MODEL_FILE)
                    best_reward = episode_reward

                # Save on best average reward (last 50 episodes)
                if self.save_policy in ['best_average', 'both'] and len(rewards_per_episode) >= 50 and average_reward > best_average_reward:
                    improvement = (average_reward - best_average_reward) / abs(best_average_reward) * 100 if best_average_reward != -9999999 else 0.0
                    log_message = f"{datetime.now().strftime(DATE_FORMAT)}: New best average reward {average_reward:0.1f} ({improvement:+.1f}%) at episode {episode}, saving model..."
                    print(log_message)
                    with open(self.LOG_FILE, 'a') as file:
                        file.write(log_message + '\n')
                    if self.save_policy == 'both':
                        torch.save(policy_dqn.state_dict(), self.MODEL_FILE) # avg saves to main file for --resume
                    else:
                        torch.save(policy_dqn.state_dict(), self.MODEL_FILE)
                    best_average_reward = average_reward

                if episode % 10 == 0:
                    average_reward = np.mean(rewards_per_episode[-50:])
                    # Show appropriate "best" based on save_policy
                    display_best = best_average_reward if self.save_policy == 'best_average' else best_reward
                    log_message = f"{datetime.now().strftime(DATE_FORMAT)}: Episode {episode} - Average Reward (last 50): {average_reward:0.1f}, Best: {display_best:0.1f}, Epsilon: {epsilon:0.4f}"
                    print(log_message)
                    with open(self.LOG_FILE, 'a') as file:
                        file.write(log_message + '\n')


                # Update graph every x seconds
                current_time = datetime.now()
                if current_time - last_graph_update_time > timedelta(seconds=10):
                    self.save_graph(rewards_per_episode, epsilon_history)
                    last_graph_update_time = current_time

                # Decay epsilon
                if (episode + 1) % self.epsilon_decay_interval == 0:
                    epsilon = max(epsilon * self.epsilon_decay, self.epsilon_min)
                epsilon_history.append(epsilon)

                # Decay learning rate
                if (episode + 1) % self.learning_rate_decay_interval == 0:
                    for param_group in self.optimizer.param_groups:
                        param_group['lr'] *= self.learning_rate_decay
                    print(f"{datetime.now().strftime(DATE_FORMAT)}: Learning Rate updated to {self.optimizer.param_groups[0]['lr']:.6f}")
                    with open(self.LOG_FILE, 'a') as file:
                        file.write(f"{datetime.now().strftime(DATE_FORMAT)}: Learning Rate updated to {self.optimizer.param_groups[0]['lr']:.6f}\n")

                # If enough experience has been collected
                if len(memory) > max(self.learning_starts, self.mini_batch_size) and step_count % self.train_every_n_steps == 0:
                    # gradient_steps: -1 means train as many times as steps collected
                    num_gradient_steps = self.train_every_n_steps if self.gradient_steps == -1 else self.gradient_steps
                    for _ in range(num_gradient_steps):
                        mini_batch = memory.sample(self.mini_batch_size)
                        self.optimize(mini_batch, policy_dqn, target_dqn)

                    # Soft Update
                    if self.soft_update:
                        for target_param, local_param in zip(target_dqn.parameters(), policy_dqn.parameters()):
                            target_param.data.copy_(self.tau*local_param.data + (1.0-self.tau)*target_param.data)
                    else:
                        # Hard Update: Copy policy network to target network after a certain number of steps
                        if step_count > self.network_sync_rate:
                            target_dqn.load_state_dict(policy_dqn.state_dict())
                            step_count=0




    def save_graph(self, rewards_per_episode, epsilon_history):
        # Save plots
        fig = plt.figure(1)

        # Plot average rewards (Y-axis) vs episodes (X-axis)
        # Efficient Moving Average using Convolution
        window_size = 200
        if len(rewards_per_episode) >= window_size:
            mean_rewards = np.convolve(rewards_per_episode, np.ones(window_size)/window_size, mode='valid')
            # Pad the beginning to match the length of rewards_per_episode for plotting
            pad = np.full(window_size - 1, mean_rewards[0])
            mean_rewards = np.concatenate((pad, mean_rewards))
        else:
            mean_rewards = np.array(rewards_per_episode)

        plt.subplot(121) # plot on a 1 row x 2 col grid, at cell 1
        # plt.xlabel('Episodes')
        plt.ylabel('Mean Rewards')
        plt.plot(mean_rewards)

        # Plot epsilon decay (Y-axis) vs episodes (X-axis)
        plt.subplot(122) # plot on a 1 row x 2 col grid, at cell 2
        # plt.xlabel('Time Steps')
        plt.ylabel('Epsilon Decay')
        plt.plot(epsilon_history)

        plt.subplots_adjust(wspace=1.0, hspace=1.0)

        # Save plots
        fig.savefig(self.GRAPH_FILE)
        plt.close(fig)


    # Optimize policy network
    def optimize(self, mini_batch, policy_dqn, target_dqn):

        # Transpose the list of experiences and separate each element
        states, actions, new_states, rewards, terminations = zip(*mini_batch)

        # Stack tensors to create batch tensors
        # tensor([[1,2,3]])
        states = self.state_to_tensor(states)
        actions = torch.tensor(actions, dtype=torch.int64, device=device)
        new_states = self.state_to_tensor(new_states)
        rewards = torch.tensor(rewards, dtype=torch.float, device=device)
        terminations = torch.tensor(terminations, dtype=torch.float, device=device)

        with torch.no_grad():
            if self.enable_double_dqn:
                best_actions_from_policy = policy_dqn(new_states).argmax(dim=1)

                target_q = rewards + (1-terminations) * self.discount_factor_g * \
                                target_dqn(new_states).gather(dim=1, index=best_actions_from_policy.unsqueeze(dim=1)).squeeze()
            else:
                # Calculate target Q values (expected returns)
                target_q = rewards + (1-terminations) * self.discount_factor_g * target_dqn(new_states).max(dim=1)[0]
                '''
                    target_dqn(new_states)  ==> tensor([[1,2,3],[4,5,6]])
                        .max(dim=1)         ==> torch.return_types.max(values=tensor([3,6]), indices=tensor([3, 0, 0, 1]))
                            [0]             ==> tensor([3,6])
                '''

        # Calcuate Q values from current policy
        current_q = policy_dqn(states).gather(dim=1, index=actions.unsqueeze(dim=1)).squeeze()
        '''
            policy_dqn(states)  ==> tensor([[1,2,3],[4,5,6]])
                actions.unsqueeze(dim=1)
                .gather(1, actions.unsqueeze(dim=1))  ==>
                    .squeeze()                    ==>
        '''

        # Compute loss
        loss = self.loss_fn(current_q, target_q)

        # Optimize the model (backpropagation)
        self.optimizer.zero_grad()  # Clear gradients
        loss.backward()             # Compute gradients
        
        # Gradient Clipping
        if self.gradient_clip_norm > 0:
            torch.nn.utils.clip_grad_norm_(policy_dqn.parameters(), self.gradient_clip_norm)
            
        self.optimizer.step()       # Update network parameters i.e. weights and biases

if __name__ == '__main__':
    # Parse command line inputs
    parser = argparse.ArgumentParser(description='Train or test model.')
    parser.add_argument('hyperparameters', help='')
    parser.add_argument('--train', help='Training mode', action='store_true')
    parser.add_argument('--resume', help='Resume training from existing model', action='store_true')
    args = parser.parse_args()

    dql = Agent(hyperparameter_set=args.hyperparameters)

    if args.train:
        dql.run(is_training=True, resume=args.resume)
    else:
        dql.run(is_training=False, render=True)