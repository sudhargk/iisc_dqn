# Deep Q-Learning (DQN) Implementation in PyTorch

This repository contains a modular and robust implementation of Deep Q-Networks (DQN) and its advanced variants, **Double DQN** and **Dueling DQN**, using PyTorch. It is designed to solve various OpenAI Gymnasium environments, including classic control tasks and Atari games.

## Table of Contents
1. [Methodologies](#methodologies)
    - [Deep Q-Network (DQN)](#deep-q-network-dqn)
    - [Double DQN (DDQN)](#double-dqn-ddqn)
    - [Dueling DQN](#dueling-dqn)
2. [Environments](#environments)
    - [Cart Pole](#cart-pole)
    - [Atari Breakout](#atari-breakout)
    - [Lunar Lander](#lunar-lander)
3. [Setup and Installation](#setup-and-installation)
4. [Hyperparameter Configuration](#hyperparameter-configuration)
5. [Execution and Usage](#execution-and-usage)
6. [Implementation Summary](#implementation-summary)

---

## Methodologies

### Deep Q-Network (DQN)
**Deep Q-Learning** combines Q-Learning with Deep Neural Networks to solve Reinforcement Learning problems with high-dimensional state spaces.

- **Q-Learning**: A value-based method where the agent learns a Q-function $Q(s, a)$ that estimates the expected future reward of taking action $a$ in state $s$.
- **Neural Network Approximation**: Instead of a Q-table (which is impractical for large state spaces), a Neural Network is used to approximate the Q-function.
- **Experience Replay**: Transitions $(s, a, r, s', done)$ are stored in a replay buffer. The network is trained on random mini-batches from this buffer. This breaks the correlation between consecutive samples and stabilizes training.
- **Target Network**: A separate network (Target DQN) is used to calculate the target Q-values. Its weights are updated (synced) with the Policy DQN's weights periodically. This prevents the "moving target" problem and further stabilizes training.

**Loss Function**:
$$ L = \mathbb{E} \left[ (r + \gamma \max_{a'} Q_{target}(s', a') - Q_{policy}(s, a))^2 \right] $$

### Double DQN (DDQN)
**Double DQN** addresses the **overestimation bias** found in standard DQN. In standard DQN, the max operator $\max_{a'} Q_{target}(s', a')$ tends to overestimate Q-values because it always picks the maximum value, even if it's high due to noise.

**Solution**: Decouple action selection from action evaluation.
1. **Selection**: Use the **Policy Network** to select the best action for the next state: $a^* = \text{argmax}_{a'} Q_{policy}(s', a')$.
2. **Evaluation**: Use the **Target Network** to calculate the Q-value of that action: $Q_{target}(s', a^*)$.

**Target Formula**:
$$ Y = r + \gamma Q_{target}(s', \text{argmax}_{a'} Q_{policy}(s', a')) $$

### Dueling DQN
**Dueling DQN** modifies the neural network architecture to better estimate state values. It splits the network into two streams after the convolutional/feature layers:
1. **Value Stream $V(s)$**: Estimates the value of being in state $s$ (how good is the state itself?).
2. **Advantage Stream $A(s, a)$**: Estimates the advantage of taking action $a$ in state $s$ (how much better is this action than the average?).

**Aggregation**:
$$ Q(s, a) = V(s) + \left( A(s, a) - \frac{1}{|\mathcal{A}|} \sum_{a'} A(s, a') \right) $$

**Benefit**: This allows the agent to learn which states are valuable without having to learn the effect of every action in that state. This is particularly useful in states where the choice of action doesn't affect the outcome much.

---

## Environments

### Cart Pole
**Environment ID**: `CartPole-v1`
A pole is attached by an un-actuated joint to a cart, which moves along a frictionless track. The system is controlled by applying a force of +1 or -1 to the cart.

- **Goal**: Prevent the pole from falling over.
- **Observation Space (Box(4))**:
  1. Cart Position
  2. Cart Velocity
  3. Pole Angle
  4. Pole Angular Velocity
- **Action Space (Discrete(2))**:
  - `0`: Push cart to the left.
  - `1`: Push cart to the right.
- **Reward**: +1 for every step taken.
- **Termination**: Pole Angle > ±12°, Cart Position > ±2.4, or 500 steps.

### Atari Breakout
**Environment ID**: `ALE/Breakout-v5` or `BreakoutNoFrameskip-v4`
A classic Atari game where the player controls a paddle to bounce a ball and destroy a wall of bricks.

- **Goal**: Clear the screen of bricks.
- **Observation Space**:
  - **Pixel**: `(210, 160, 3)` RGB image. Typically preprocessed to grayscale and resized (e.g., 84x84).
  - **RAM**: `(128,)` byte array representing the console's memory.
- **Action Space (Discrete(4))**:
  - `0`: NOOP (Do nothing)
  - `1`: FIRE (Launch ball)
  - `2`: RIGHT
  - `3`: LEFT
- **Reward**: Points are awarded for destroying bricks. Higher rows yield more points.
- **Termination**: The agent loses a life (5 lives total).

### Lunar Lander
**Environment ID**: `LunarLander-v3`
The goal is to land the lander on the landing pad at coordinates (0,0).

- **Goal**: Land safely between the yellow flags.
- **Observation Space (Box(8))**:
  - Coordinates (x, y)
  - Linear velocities (vx, vy)
  - Angle
  - Angular velocity
  - Left leg contact (bool)
  - Right leg contact (bool)
- **Action Space (Discrete(4))**:
  - `0`: Do nothing
  - `1`: Fire left orientation engine
  - `2`: Fire main engine
  - `3`: Fire right orientation engine
- **Reward**:
  - Moving to landing pad: ~100-140 points.
  - Landing safely: +100 points.
  - Crash: -100 points.
  - Leg ground contact: +10 points per leg.
  - Main engine firing: -0.3 points per frame.
  - Side engine firing: -0.03 points per frame.

---

## Setup and Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/yourusername/dqn_pytorch.git
   cd dqn_pytorch
   ```

2. **Install Dependencies**:
   It is recommended to use a virtual environment.
   ```bash
   pip install -r requirement.txt
   ```
   *Note: Ensure you have `swig` installed for Box2D (LunarLander).*

---

## Hyperparameter Configuration

The training configuration is managed via `hyperparameters.yml`. This allows you to define multiple "sets" of hyperparameters for different experiments.

### Generalized Hyperparameter Setup

| Parameter | Description |
|-----------|-------------|
| `env_id` | The Gymnasium environment ID (e.g., `LunarLander-v3`). |
| `replay_memory_size` | Maximum number of transitions to store in the replay buffer. |
| `mini_batch_size` | Number of samples used for each training step. |
| `epsilon_init` | Initial value of epsilon (exploration rate). |
| `epsilon_decay` | Multiplicative decay factor for epsilon per episode. |
| `epsilon_min` | Minimum value for epsilon. |
| `network_sync_rate` | How many steps to wait before copying Policy weights to Target network. |
| `learning_rate_a` | Learning rate ($\alpha$) for the optimizer (Adam). |
| `discount_factor_g` | Discount factor ($\gamma$) for future rewards (0.99 is standard). |
| `stop_on_reward` | Training stops when the agent reaches this reward. |
| `fc1_nodes` | Architecture of the fully connected layers (e.g., `[256, 128]`). |
| `enable_double_dqn` | `True` to enable Double DQN, `False` for standard DQN. |
| `enable_dueling_dqn` | `True` to enable Dueling Architecture. |
| `loss_fn` | Loss function: `mse`, `huber`, or `smoothloss` (Smooth L1). |
| `learning_starts` | Number of steps to collect before training begins (warmup). |
| `train_every_n_steps` | Frequency of training steps (e.g., train every 4 environment steps). |
| `gradient_steps` | How many gradient updates to perform per training call. |
| `max_episode_steps` | Force episode termination after N steps (prevents getting stuck). |
| `clip_rewards` | Clip rewards to [-1, 1] (common in Atari). |

---

## Execution and Usage

To train an agent, run `agent.py` with the name of the hyperparameter set you want to use.

**Training:**
```bash
# Train using the 'lunarlander6' configuration
python agent.py lunarlander6 --train
```

**Resuming Training:**
```bash
# Resume training from a saved checkpoint
python agent.py lunarlander6 --train --resume
```

**Testing / Visualization:**
```bash
# Run the trained model and render the environment
python agent.py lunarlander6
```

---

## Implementation Summary

The `hyperparameters.yml` file contains several pre-configured setups:

1.  **`cartpole2`**:
    -   **Goal**: Solves CartPole-v1.
    -   **Setup**: Simple MLP (128 nodes), Standard DQN.
    -   **Status**: Good baseline for testing code correctness.

2.  **`lunarlander6` (Recommended for LunarLander)**:
    -   **Goal**: optimized for LunarLander-v3.
    -   **Setup**:
        -   Uses **Stable Baselines 3** tuned hyperparameters.
        -   **Double DQN** + **Dueling DQN** enabled.
        -   `smoothloss` (Huber-like) for stability.
        -   `gradient_clip_norm` to prevent exploding gradients.
        -   Hard updates (`network_sync_rate: 250`).

3.  **`breakoutroom5` (Recommended for Atari)**:
    -   **Goal**: Solves BreakoutNoFrameskip-v4 using raw pixels.
    -   **Setup**:
        -   **CNN Architecture**: 3 Convolutional layers (Nature DQN style).
        -   **Preprocessing**: Grayscale, Resize, Frame Stacking (handled by wrappers).
        -   **Double DQN** + **Dueling DQN**.
        -   `frameskip: 4` for efficiency.

4.  **`breakoutroomRam`**:
    -   **Goal**: Solves Breakout using RAM state instead of pixels.
    -   **Setup**: MLP architecture, faster to train than CNN but can be harder to generalize.

For detailed documentation on the code structure, refer to `agent.py` (Main loop), `dqn.py` (Neural Networks), and `experience_replay.py` (Buffer).
