# Algorithmus-Auswahl für Pong RL-Agent

Diese Dokumentation beschreibt die erweiterte Funktionalität zur Auswahl verschiedener Reinforcement Learning Algorithmen in der Pong-Anwendung.

## Verfügbare Algorithmen

Die Anwendung unterstützt derzeit drei verschiedene RL-Algorithmen:

### 1. PPO (Proximal Policy Optimization)
- **Typ**: Policy Gradient
- **Vorteile**: Stabil, gut für kontinuierliche Aktionen
- **Hyperparameter**: Optimiert für Pong-Spiel
- **Dateiname**: `pong_agent_ppo`

### 2. A2C (Advantage Actor-Critic)
- **Typ**: Actor-Critic
- **Vorteile**: Einfach, stabil, guter Baseline
- **Hyperparameter**: Standard A2C-Konfiguration
- **Dateiname**: `pong_agent_a2c`

### 3. DQN (Deep Q-Network)
- **Typ**: Value-based
- **Vorteile**: Gut dokumentiert, bewährt
- **Hyperparameter**: Optimiert für diskrete Aktionen
- **Dateiname**: `pong_agent_dqn`

## Verwendung

### Training mit verschiedenen Algorithmen

```bash
# Training mit PPO (Standard)
python3 train_rl_agent.py --mode train --algorithm ppo

# Training mit A2C
python3 train_rl_agent.py --mode train --algorithm a2c

# Training mit DQN
python3 train_rl_agent.py --mode train --algorithm dqn
```

### Testen verschiedener Algorithmen

```bash
# Test mit PPO
python3 train_rl_agent.py --mode test --algorithm ppo

# Test mit A2C
python3 train_rl_agent.py --mode test --algorithm a2c

# Test mit DQN
python3 train_rl_agent.py --mode test --algorithm dqn
```

### UI-Test mit verschiedenen Algorithmen

```bash
# UI-Test mit PPO
python3 train_rl_agent.py --mode test-ui --algorithm ppo

# UI-Test mit A2C
python3 train_rl_agent.py --mode test-ui --algorithm a2c

# UI-Test mit DQN
python3 train_rl_agent.py --mode test-ui --algorithm dqn
```

### Benutzerdefinierte Modell-Pfade

```bash
# Training mit benutzerdefiniertem Modell-Pfad
python3 train_rl_agent.py --mode train --algorithm ppo --model my_custom_model

# Test mit benutzerdefiniertem Modell-Pfad
python3 train_rl_agent.py --mode test --algorithm ppo --model my_custom_model
```

## Modell-Dateien

Jeder Algorithmus verwendet eigene Dateinamen:

### Automatische Dateinamen
- **PPO**: `pong_agent_ppo`
- **A2C**: `pong_agent_a2c`
- **DQN**: `pong_agent_dqn`

### Beste Modelle
- **PPO**: `./best_model_ppo/best_model`
- **A2C**: `./best_model_a2c/best_model`
- **DQN**: `./best_model_dqn/best_model`

**Hinweis**: Die besten Modelle werden automatisch in algorithmus-spezifischen Ordnern gespeichert, um Konflikte zwischen verschiedenen Algorithmen zu vermeiden.

### Checkpoints
- **PPO**: `./checkpoints/pong_model_ppo_*`
- **A2C**: `./checkpoints/pong_model_a2c_*`
- **DQN**: `./checkpoints/pong_model_dqn_*`

## TensorBoard-Logs

Jeder Algorithmus hat seine eigenen TensorBoard-Logs:

```bash
# TensorBoard für PPO starten
tensorboard --logdir ./tensorboard_logs/PPO/

# TensorBoard für A2C starten
tensorboard --logdir ./tensorboard_logs/A2C/

# TensorBoard für DQN starten
tensorboard --logdir ./tensorboard_logs/DQN/
```

## Hyperparameter

### PPO
```python
learning_rate=4e-4
n_steps=2048
batch_size=64
n_epochs=10
gamma=0.99
gae_lambda=0.95
clip_range=0.02
ent_coef=2
vf_coef=0.2
max_grad_norm=0.2
```

### A2C
```python
learning_rate=7e-4
n_steps=5
gamma=0.99
gae_lambda=1.0
ent_coef=0.01
vf_coef=0.25
max_grad_norm=0.5
rms_prop_eps=1e-5
```

### DQN
```python
learning_rate=1e-4
buffer_size=1000000
learning_starts=50000
batch_size=32
tau=1.0
gamma=0.99
train_freq=4
gradient_steps=1
target_update_interval=10000
exploration_fraction=0.1
exploration_initial_eps=1.0
exploration_final_eps=0.05
max_grad_norm=10
```

## Vergleich der Algorithmen

| Algorithmus | Stärken | Schwächen | Empfohlen für |
|-------------|---------|-----------|---------------|
| PPO | Stabil, gut für kontinuierliche Aktionen | Langsamer als A2C | Produktionsumgebungen |
| A2C | Schnell, einfach zu verstehen | Weniger stabil als PPO | Experimente, Prototyping |
| DQN | Bewährt, gut dokumentiert | Nur für diskrete Aktionen | Lernzwecke, einfache Probleme |

## Erweiterung um neue Algorithmen

Um einen neuen Algorithmus hinzuzufügen:

1. **Import hinzufügen** in `train_rl_agent.py`:
```python
from stable_baselines3 import PPO, A2C, DQN, NEW_ALGORITHM
```

2. **Algorithmus-Klasse registrieren**:
```python
def get_algorithm_class(algorithm_name):
    algorithms = {
        'ppo': PPO,
        'a2c': A2C,
        'dqn': DQN,
        'new_algorithm': NEW_ALGORITHM  # Neue Zeile
    }
    return algorithms.get(algorithm_name.lower())
```

3. **Hyperparameter definieren** in `create_model()`:
```python
elif algorithm_name.lower() == 'new_algorithm':
    return algorithm_class(
        "MlpPolicy",
        env,
        # Neue Hyperparameter hier
        tensorboard_log=f"./tensorboard_logs/{algorithm_name.upper()}/",
        verbose=1
    )
```

4. **Argument-Parser erweitern**:
```python
parser.add_argument("--algorithm", 
                   choices=["ppo", "a2c", "dqn", "new_algorithm"], 
                   default="ppo",
                   help="Zu verwendender RL-Algorithmus")
```

## Tests

Führen Sie die Tests aus, um die Funktionalität zu verifizieren:

```bash
python3 -m pytest tests/test_algorithm_selection.py -v
```

## Beispiele

### Vollständiges Training-Beispiel
```bash
# Training mit PPO gegen scripted Agent
python3 train_rl_agent.py --mode train --algorithm ppo

# Training mit A2C gegen vorheriges PPO-Modell
python3 train_rl_agent.py --mode train --algorithm a2c --opponent pong_agent_ppo

# Test aller drei Algorithmen
python3 train_rl_agent.py --mode test --algorithm ppo
python3 train_rl_agent.py --mode test --algorithm a2c
python3 train_rl_agent.py --mode test --algorithm dqn
```

### Vergleich der Performance
```bash
# Trainiere alle drei Algorithmen
python3 train_rl_agent.py --mode train --algorithm ppo
python3 train_rl_agent.py --mode train --algorithm a2c
python3 train_rl_agent.py --mode train --algorithm dqn

# Teste alle drei Algorithmen
python3 train_rl_agent.py --mode test --algorithm ppo
python3 train_rl_agent.py --mode test --algorithm a2c
python3 train_rl_agent.py --mode test --algorithm dqn

# Vergleiche mit TensorBoard
tensorboard --logdir ./tensorboard_logs/
```
