# Reinforcement Learning Documentation

This document provides detailed information about the reinforcement learning components of the Pong game system.

## Table of Contents

- [Overview](#overview)
- [Environment Design](#environment-design)
- [Training System](#training-system)
- [Model Architecture](#model-architecture)
- [Advanced Usage](#advanced-usage)
- [Evaluation](#evaluation)
- [Troubleshooting](#troubleshooting)
- [Performance Optimization](#performance-optimization)

## Overview

The RL system implements a complete training pipeline for Pong using Stable Baselines3 and PPO (Proximal Policy Optimization). The agent learns to control the right paddle against various opponents, including scripted AI and other trained models.

### Key Features

- **Gymnasium-Compatible Environment**: Full compliance with Gymnasium standards
- **Flexible Opponent System**: Train against scripted AI or other trained models
- **Comprehensive Training Pipeline**: Automatic checkpointing, evaluation, and model saving
- **Real-time Visualization**: Watch training progress with live UI
- **Robust Evaluation**: Multiple evaluation metrics and testing scenarios

## Environment Design

### Observation Space

The agent receives a 5-dimensional normalized observation vector:

```python
observation = [ball_x, ball_y, paddle_y, ball_vel_x, ball_vel_y]
```

Where:
- `ball_x`: Ball's horizontal position (0-1, normalized)
- `ball_y`: Ball's vertical position (0-1, normalized)
- `paddle_y`: Agent's paddle vertical position (0-1, normalized)
- `ball_vel_x`: Ball's horizontal velocity (-10 to +10, normalized to 0-1)
- `ball_vel_y`: Ball's vertical velocity (-10 to +10, normalized to 0-1)

### Action Space

Discrete action space with 3 actions:
- `0`: No movement
- `1`: Move paddle up
- `2`: Move paddle down

### Reward System

The reward function is designed to encourage strategic play:

```python
reward = 0

# Reward for successful paddle hits
if paddle_hit and not previous_paddle_hit:
    reward += 1.0

# Reward for scoring/winning
if agent_scores:
    reward += 10.0
elif opponent_scores:
    reward -= 10.0

# Small negative reward per timestep (encourages fast play)
reward -= 0.001
```

### Termination Conditions

- **Win**: Agent reaches the target score (default: 1 point)
- **Loss**: Opponent reaches the target score
- **Timeout**: Maximum steps reached (default: unlimited)

## Training System

### Training Configuration

The default PPO configuration is optimized for Pong:

```python
PPO(
    "MlpPolicy",
    env,
    learning_rate=4e-4,        # Conservative learning rate
    n_steps=2048,              # Steps per update
    batch_size=64,             # Batch size for updates
    n_epochs=10,               # Epochs per update
    gamma=0.99,                # Discount factor
    gae_lambda=0.95,           # GAE lambda parameter
    clip_range=0.02,           # PPO clip range
    clip_range_vf=None,        # No value function clipping
    normalize_advantage=True,  # Normalize advantages
    ent_coef=2,                # High entropy coefficient for exploration
    vf_coef=0.2,               # Value function coefficient
    max_grad_norm=0.2,         # Gradient clipping
    use_sde=False,             # No state-dependent exploration
    sde_sample_freq=-1,        # Not used
    target_kl=None,            # No KL divergence target
    tensorboard_log="./tensorboard_logs/",
    policy_kwargs=dict(
        net_arch=dict(pi=[64, 64], vf=[64, 64])  # Separate policy/value networks
    ),
    verbose=1
)
```

### Training Callbacks

The training system includes several callbacks for monitoring and model management:

1. **EvalCallback**: Evaluates model performance and saves best model
2. **CheckpointCallback**: Saves regular checkpoints for resuming training

### Training Workflow

```bash
# Basic training
python3 train_rl_agent.py --mode train

# Training with specific opponent
python3 train_rl_agent.py --mode train --opponent ./best_model/best_model

# Training with custom parameters (modify train_rl_agent.py)
```

### Training Outputs

- `pong_agent_final.zip`: Final trained model
- `best_model/best_model.zip`: Best model during training
- `checkpoints/pong_model_*.zip`: Regular checkpoints
- `logs/evaluations.npz`: Evaluation metrics
- `tensorboard_logs/`: TensorBoard logs for visualization

## Model Architecture

### Network Structure

The agent uses separate policy and value function networks:

```python
policy_kwargs = dict(
    net_arch=dict(
        pi=[64, 64],    # Policy network: 2 hidden layers of 64 units
        vf=[64, 64]     # Value network: 2 hidden layers of 64 units
    )
)
```

### Activation Functions

- **Hidden Layers**: ReLU activation
- **Policy Output**: Softmax (for discrete actions)
- **Value Output**: Linear (for value estimation)

### Training Stability Features

- **Advantage Normalization**: Stabilizes training
- **Gradient Clipping**: Prevents exploding gradients
- **Entropy Regularization**: Encourages exploration
- **Separate Networks**: Policy and value function have independent parameters

## Advanced Usage

### Custom Training Scenarios

#### Self-Play Training

```python
# Train agent against itself
def train_self_play():
    # Start with scripted opponent
    train_agent(opponent_model_path=None)
    
    # Continue training against best model
    train_agent(opponent_model_path="./best_model/best_model")
```

#### Curriculum Learning

```python
# Progressive difficulty training
def curriculum_training():
    # Phase 1: Train against scripted AI
    train_agent(opponent_model_path=None)
    
    # Phase 2: Train against weak model
    train_agent(opponent_model_path="./weak_model.zip")
    
    # Phase 3: Train against strong model
    train_agent(opponent_model_path="./strong_model.zip")
```

### Hyperparameter Tuning

Key hyperparameters to experiment with:

```python
# Learning rate (try: 1e-4, 3e-4, 5e-4)
learning_rate=4e-4

# Network size (try: [32, 32], [128, 128], [64, 64, 64])
net_arch=dict(pi=[64, 64], vf=[64, 64])

# Entropy coefficient (try: 0.1, 1.0, 5.0)
ent_coef=2

# Steps per update (try: 1024, 2048, 4096)
n_steps=2048
```

### Custom Reward Functions

Modify the reward function in `pong_env.py`:

```python
def _calculate_reward(self):
    reward = 0
    
    # Custom reward components
    if self._check_paddle_hit():
        reward += 2.0  # Increased paddle hit reward
    
    # Distance-based reward
    ball_distance = abs(self.game.ball_pos[0] - self.width)
    reward -= ball_distance / self.width * 0.1  # Penalty for ball getting away
    
    # Speed-based reward
    ball_speed = (self.game.ball_vel[0]**2 + self.game.ball_vel[1]**2)**0.5
    reward += ball_speed * 0.01  # Reward for fast play
    
    return reward
```

## Evaluation

### Evaluation Metrics

The system tracks multiple evaluation metrics:

- **Win Rate**: Percentage of games won
- **Average Reward**: Mean reward per episode
- **Episode Length**: Average steps per episode
- **Paddle Hit Rate**: Success rate of paddle hits

### Evaluation Scripts

```bash
# Standard evaluation
python3 train_rl_agent.py --mode test

# Evaluation against specific opponent
python3 train_rl_agent.py --mode test --opponent ./best_model/best_model

# UI-based evaluation
python3 train_rl_agent.py --mode test-ui
```

### Benchmarking

Compare different models:

```python
def benchmark_models():
    models = [
        "pong_agent_final",
        "./best_model/best_model",
        "./checkpoints/pong_model_1000000"
    ]
    
    for model in models:
        print(f"Testing {model}...")
        test_agent(model_path=model)
```

## Troubleshooting

### Common Issues

#### Training Not Converging

**Symptoms**: Low win rate, decreasing reward
**Solutions**:
- Reduce learning rate: `learning_rate=1e-4`
- Increase exploration: `ent_coef=5.0`
- Use curriculum learning
- Check reward function balance

#### Model Loading Errors

**Symptoms**: FileNotFoundError or corrupted model
**Solutions**:
- Verify model file exists
- Check file permissions
- Re-train model if corrupted
- Use absolute paths

#### Memory Issues

**Symptoms**: OutOfMemoryError during training
**Solutions**:
- Reduce batch size: `batch_size=32`
- Reduce steps per update: `n_steps=1024`
- Use CPU training: `device='cpu'`
- Close other applications

#### Poor Performance

**Symptoms**: Agent doesn't learn paddle control
**Solutions**:
- Increase training time (100M+ steps)
- Adjust reward function
- Use better opponent (trained model)
- Check observation normalization

### Debug Mode

Enable detailed logging:

```python
import logging
logging.basicConfig(level=logging.DEBUG)

# In train_rl_agent.py
model = PPO(..., verbose=2)  # Maximum verbosity
```

### Performance Monitoring

Use TensorBoard for detailed monitoring:

```bash
# Start TensorBoard
tensorboard --logdir ./tensorboard_logs/

# View in browser: http://localhost:6006
```

## Performance Optimization

### Training Speed

1. **Use GPU**: Install CUDA version of PyTorch
2. **Vectorized Environment**: Use multiple environments
3. **Optimize Hyperparameters**: Reduce unnecessary computation
4. **Efficient Reward Calculation**: Minimize reward computation overhead

### Memory Efficiency

1. **Gradient Accumulation**: Use smaller batches
2. **Model Checkpointing**: Save only essential data
3. **Memory Profiling**: Monitor memory usage
4. **Cleanup**: Remove old checkpoints regularly

### Model Size

1. **Network Pruning**: Remove unnecessary connections
2. **Quantization**: Use lower precision weights
3. **Architecture Search**: Find optimal network size
4. **Knowledge Distillation**: Transfer knowledge to smaller model

### Best Practices

1. **Start Simple**: Begin with scripted opponent
2. **Monitor Progress**: Use TensorBoard regularly
3. **Save Checkpoints**: Enable automatic checkpointing
4. **Test Thoroughly**: Evaluate against multiple opponents
5. **Document Changes**: Keep track of hyperparameter changes

## Integration with Other Systems

### Custom Environments

Extend the environment for different scenarios:

```python
class CustomPongEnv(PongEnv):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Add custom features
        
    def _calculate_reward(self):
        # Custom reward function
        return custom_reward
```

### Multi-Agent Training

Train multiple agents simultaneously:

```python
def multi_agent_training():
    agents = []
    for i in range(4):
        agent = PPO("MlpPolicy", env)
        agents.append(agent)
    
    # Train agents against each other
    for episode in range(1000):
        # Tournament-style training
        pass
```

### Real-time Training

Train while playing:

```python
def real_time_training():
    env = PongEnv()
    model = PPO("MlpPolicy", env)
    
    while True:
        # Collect experience
        obs = env.reset()
        done = False
        while not done:
            action, _ = model.predict(obs)
            obs, reward, done, _ = env.step(action)
        
        # Update model periodically
        if episode % 100 == 0:
            model.learn(total_timesteps=1000)
```

This comprehensive documentation should help users understand and effectively use the reinforcement learning components of the Pong system.
