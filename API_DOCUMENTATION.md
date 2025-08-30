# API Documentation

This document provides detailed API documentation for all components of the Pong game system.

## Table of Contents

- [Game Logic API](#game-logic-api)
- [Environment API](#environment-api)
- [UI Components API](#ui-components-api)
- [Training API](#training-api)
- [Utility Functions](#utility-functions)

## Game Logic API

### PongGame Class

The core game logic class that handles all game mechanics.

#### Constructor

```python
PongGame(width: int = 600, height: int = 400)
```

**Parameters:**
- `width` (int): Game field width in pixels
- `height` (int): Game field height in pixels

**Example:**
```python
from game_logic import PongGame

game = PongGame(800, 600)
```

#### Methods

##### `init() -> None`
Initializes the game state, including paddle positions and scores.

##### `ball_init(right: bool) -> None`
Initializes the ball with random direction.

**Parameters:**
- `right` (bool): If True, ball starts moving right; if False, left

##### `update() -> None`
Performs one complete game update cycle:
1. Updates paddle positions
2. Updates ball position
3. Checks for collisions
4. Handles scoring

##### `update_paddle_positions() -> None`
Updates paddle positions based on their current velocities.

##### `update_ball_position() -> None`
Updates the ball position based on its velocity.

##### `check_collisions() -> None`
Checks for ball collisions with walls and paddles, updates scores.

##### `set_paddle1_velocity(velocity: int) -> None`
Sets the velocity of paddle 1 (left paddle).

**Parameters:**
- `velocity` (int): Velocity in pixels per frame (negative = up, positive = down)

##### `set_paddle2_velocity(velocity: int) -> None`
Sets the velocity of paddle 2 (right paddle).

**Parameters:**
- `velocity` (int): Velocity in pixels per frame (negative = up, positive = down)

##### `get_game_state() -> dict`
Returns the current game state.

**Returns:**
- `dict`: Dictionary containing ball position, paddle positions, and scores

**Example:**
```python
state = game.get_game_state()
print(f"Ball: {state['ball_pos']}")
print(f"Paddle 1: {state['paddle1_pos']}")
print(f"Paddle 2: {state['paddle2_pos']}")
print(f"Score: {state['l_score']}-{state['r_score']}")
```

##### `is_game_over() -> bool`
Checks if the game is over (currently always returns False for endless play).

**Returns:**
- `bool`: True if game is over, False otherwise

#### Attributes

- `width` (int): Game field width
- `height` (int): Game field height
- `ball_radius` (int): Ball radius in pixels
- `pad_width` (int): Paddle width in pixels
- `pad_height` (int): Paddle height in pixels
- `ball_pos` (List[int]): Ball position [x, y]
- `ball_vel` (List[int]): Ball velocity [x, y]
- `paddle1_pos` (List[int]): Paddle 1 position [x, y]
- `paddle2_pos` (List[int]): Paddle 2 position [x, y]
- `l_score` (int): Left player score
- `r_score` (int): Right player score

## Environment API

### PongEnv Class

Gymnasium-compatible environment for reinforcement learning.

#### Constructor

```python
PongEnv(width: int = 600, height: int = 400, max_score: int = 1, 
        max_steps: int = sys.maxsize, opponent_model_path: str = None)
```

**Parameters:**
- `width` (int): Environment width
- `height` (int): Environment height
- `max_score` (int): Score needed to win
- `max_steps` (int): Maximum steps per episode
- `opponent_model_path` (str): Path to opponent model file

**Example:**
```python
from pong_env import PongEnv

env = PongEnv(opponent_model_path="./best_model/best_model.zip")
```

#### Methods

##### `reset(seed=None, options=None) -> Tuple[np.ndarray, dict]`
Resets the environment to initial state.

**Parameters:**
- `seed` (int, optional): Random seed
- `options` (dict, optional): Additional options

**Returns:**
- `Tuple[np.ndarray, dict]`: Initial observation and info dict

##### `step(action: int) -> Tuple[np.ndarray, float, bool, bool, dict]`
Takes an action and returns the new state.

**Parameters:**
- `action` (int): Action to take (0=nothing, 1=up, 2=down)

**Returns:**
- `Tuple[np.ndarray, float, bool, bool, dict]`: (observation, reward, terminated, truncated, info)

##### `render() -> None`
Rendering method (implemented by UI).

##### `close() -> None`
Closes the environment.

#### Properties

- `action_space`: Discrete action space with 3 actions
- `observation_space`: Box space with 5 normalized values

#### Private Methods

##### `_get_observation() -> np.ndarray`
Returns the normalized observation vector.

**Returns:**
- `np.ndarray`: [ball_x, ball_y, paddle_y, ball_vel_x, ball_vel_y]

##### `_get_opponent_observation() -> np.ndarray`
Returns the observation for the opponent (mirrored).

##### `_calculate_reward() -> float`
Calculates the reward based on game state.

##### `_check_paddle_hit() -> bool`
Checks if the ball hit the agent's paddle.

##### `_is_terminated() -> bool`
Checks if the episode should terminate.

##### `_is_truncated() -> bool`
Checks if the episode should be truncated.

##### `_update_opponent_paddle() -> None`
Updates the opponent paddle based on model or scripted AI.

##### `_update_scripted_ai_paddle() -> None`
Updates the opponent paddle using scripted AI.

## UI Components API

### PongUI Class

Basic UI for human vs human gameplay.

#### Constructor

```python
PongUI(width: int = 600, height: int = 400)
```

**Parameters:**
- `width` (int): Window width
- `height` (int): Window height

#### Methods

##### `run() -> None`
Starts the main game loop.

##### `draw() -> None`
Draws the complete game state.

##### `handle_events() -> bool`
Handles pygame events.

**Returns:**
- `bool`: True if game should quit

##### `draw_field() -> None`
Draws the game field.

##### `draw_ball() -> None`
Draws the ball.

##### `draw_paddles() -> None`
Draws the paddles.

##### `draw_scores() -> None`
Draws the score display.

##### `handle_keydown(event) -> None`
Handles key press events.

##### `handle_keyup(event) -> None`
Handles key release events.

### PongRLUI Class

UI for reinforcement learning visualization.

#### Constructor

```python
PongRLUI(model_path="pong_agent_final", width: int = 600, height: int = 400, 
         opponent_model_path=None)
```

**Parameters:**
- `model_path` (str): Path to RL model
- `width` (int): Window width
- `height` (int): Window height
- `opponent_model_path` (str): Path to opponent model

#### Methods

##### `run() -> None`
Starts the main game loop.

##### `reset_game() -> None`
Resets the game state.

##### `get_rl_action() -> int`
Gets action from RL agent.

**Returns:**
- `int`: Action (0, 1, or 2)

##### `update_game() -> None`
Updates the game state.

##### `draw() -> None`
Draws the complete game state.

##### `draw_info() -> None`
Draws additional information (rewards, steps, etc.).

##### `handle_events() -> bool`
Handles pygame events.

### PongDemoUI Class

Demo UI showing random agent vs scripted AI.

#### Constructor

```python
PongDemoUI(width: int = 600, height: int = 400)
```

#### Methods

##### `run() -> None`
Starts the demo game loop.

##### `get_random_action() -> int`
Returns a random action.

##### `update_game() -> None`
Updates the game state.

## Training API

### Training Functions

#### `train_agent(opponent_model_path=None) -> None`

Trains a new RL agent.

**Parameters:**
- `opponent_model_path` (str, optional): Path to opponent model

**Example:**
```python
from train_rl_agent import train_agent

# Train against scripted AI
train_agent()

# Train against trained model
train_agent(opponent_model_path="./best_model/best_model.zip")
```

#### `test_agent(model_path="pong_agent_final", opponent_model_path=None) -> None`

Tests a trained agent.

**Parameters:**
- `model_path` (str): Path to model to test
- `opponent_model_path` (str, optional): Path to opponent model

**Example:**
```python
from train_rl_agent import test_agent

# Test final model
test_agent()

# Test specific model against specific opponent
test_agent("./best_model/best_model.zip", "./checkpoints/pong_model_1000000.zip")
```

#### `test_agent_ui(model_path="pong_agent_final", opponent_model_path=None) -> None`

Tests agent with UI visualization.

**Parameters:**
- `model_path` (str): Path to model to test
- `opponent_model_path` (str, optional): Path to opponent model

### Utility Functions

#### `make_env(opponent_model_path=None) -> PongEnv`

Creates a Pong environment.

**Parameters:**
- `opponent_model_path` (str, optional): Path to opponent model

**Returns:**
- `PongEnv`: Environment instance

#### `make_eval_env(opponent_model_path=None) -> Monitor`

Creates a monitored Pong environment for evaluation.

**Parameters:**
- `opponent_model_path` (str, optional): Path to opponent model

**Returns:**
- `Monitor`: Monitored environment instance

#### `load_best_model_if_exists() -> Optional[PPO]`

Loads the best model if it exists.

**Returns:**
- `Optional[PPO]`: Loaded model or None

## Main Entry Points

### `main.py`

Main entry point for the game with different modes.

#### Command Line Interface

```bash
python3 main.py [--mode {human_vs_human,human_vs_ai,ai_vs_ai}] 
                [--model MODEL] [--opponent-model OPPONENT_MODEL]
```

**Options:**
- `--mode`: Game mode (default: human_vs_human)
- `--model`: Path to RL model (default: pong_agent_final)
- `--opponent-model`: Path to opponent model (optional)

### `train_rl_agent.py`

Training and testing entry point.

#### Command Line Interface

```bash
python3 train_rl_agent.py [--mode {train,test,test-ui}] 
                          [--model MODEL] [--opponent OPPONENT]
```

**Options:**
- `--mode`: Operation mode (default: train)
- `--model`: Path to model (default: pong_agent_final)
- `--opponent`: Path to opponent model (optional)

## Data Structures

### Observation Vector

```python
observation = np.array([ball_x, ball_y, paddle_y, ball_vel_x, ball_vel_y], dtype=np.float32)
```

- `ball_x`: Normalized ball x position (0-1)
- `ball_y`: Normalized ball y position (0-1)
- `paddle_y`: Normalized paddle y position (0-1)
- `ball_vel_x`: Normalized ball x velocity (0-1)
- `ball_vel_y`: Normalized ball y velocity (0-1)

### Game State Dictionary

```python
game_state = {
    'ball_pos': [x, y],
    'paddle1_pos': [x, y],
    'paddle2_pos': [x, y],
    'l_score': int,
    'r_score': int
}
```

### Training Configuration

```python
training_config = {
    'learning_rate': 4e-4,
    'n_steps': 2048,
    'batch_size': 64,
    'n_epochs': 10,
    'gamma': 0.99,
    'gae_lambda': 0.95,
    'clip_range': 0.02,
    'ent_coef': 2,
    'vf_coef': 0.2,
    'max_grad_norm': 0.2,
    'net_arch': {'pi': [64, 64], 'vf': [64, 64]}
}
```

## Error Handling

### Common Exceptions

#### `FileNotFoundError`
Raised when model file is not found.

**Handling:**
```python
try:
    model = PPO.load("model.zip")
except FileNotFoundError:
    print("Model file not found. Please train a model first.")
```

#### `ValueError`
Raised when invalid parameters are provided.

**Handling:**
```python
try:
    env = PongEnv(width=-100)  # Invalid width
except ValueError:
    print("Invalid parameters provided.")
```

#### `RuntimeError`
Raised when Pygame display issues occur.

**Handling:**
```python
try:
    ui = PongUI()
    ui.run()
except RuntimeError:
    print("Display error. Check if X11 is available.")
```

## Performance Considerations

### Memory Usage

- **Game Logic**: ~1MB
- **Environment**: ~5MB
- **UI**: ~10-50MB (depending on window size)
- **Training**: ~2GB (with default settings)

### Processing Requirements

- **Game Logic**: Minimal CPU usage
- **UI Rendering**: 60 FPS target
- **RL Training**: CPU/GPU intensive
- **Model Inference**: ~1ms per action

### Optimization Tips

1. **Use GPU for training** when available
2. **Reduce batch size** if memory is limited
3. **Use smaller networks** for faster inference
4. **Disable UI** during training for better performance
5. **Use checkpoints** to resume interrupted training

## Integration Examples

### Custom Environment

```python
class CustomPongEnv(PongEnv):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.custom_feature = 0
    
    def _calculate_reward(self):
        base_reward = super()._calculate_reward()
        return base_reward + self.custom_feature
```

### Custom Training Loop

```python
def custom_training():
    env = PongEnv()
    model = PPO("MlpPolicy", env)
    
    for episode in range(1000):
        obs = env.reset()
        done = False
        total_reward = 0
        
        while not done:
            action, _ = model.predict(obs)
            obs, reward, done, truncated, _ = env.step(action)
            total_reward += reward
        
        if episode % 100 == 0:
            model.learn(total_timesteps=1000)
```

### Custom UI

```python
class CustomPongUI(PongRLUI):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.custom_display = True
    
    def draw_custom_info(self):
        if self.custom_display:
            # Draw custom information
            pass
```

This API documentation provides comprehensive information about all components of the Pong system, enabling developers to understand and extend the codebase effectively.
