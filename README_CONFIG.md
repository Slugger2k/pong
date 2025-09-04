# Konfigurationsdatei für Pong RL-Agent

Diese Dokumentation beschreibt die `config.yml` Datei und deren Verwendung für die Konfiguration des Pong RL-Agents.

## Übersicht

Die `config.yml` Datei enthält alle Einstellungen für das Training und Testing der RL-Agenten. Sie ermöglicht eine zentrale Verwaltung aller Parameter und Hyperparameter.

## Problembehebung

### YAML-Typ-Konvertierung

**Problem**: Bei der Verwendung von wissenschaftlicher Notation in YAML (z.B. `1e-5`) werden diese Werte als Strings interpretiert, aber die RL-Algorithmen erwarten Float-Werte.

**Symptom**: 
```
TypeError: '<=' not supported between instances of 'float' and 'str'
```

**Lösung**: Der `ConfigManager` wurde erweitert, um automatisch alle numerischen Parameter von String zu Float zu konvertieren:

```python
# Konvertiere alle numerischen Werte zu Float falls sie Strings sind
numeric_params = [
    'learning_rate', 'gamma', 'gae_lambda', 'clip_range', 'clip_range_vf',
    'ent_coef', 'vf_coef', 'max_grad_norm', 'target_kl', 'rms_prop_eps',
    'tau', 'exploration_fraction', 'exploration_initial_eps', 'exploration_final_eps'
]

for param in numeric_params:
    if param in hyperparams:
        value = hyperparams[param]
        if isinstance(value, str):
            try:
                hyperparams[param] = float(value)
            except ValueError:
                raise ValueError(f"Ungültiger Wert für {param}: {value}")
```

**Test**: Die Funktionalität wird durch Unit-Tests in `tests/test_config_manager.py` überprüft.

### Device-Konfiguration

**Problem**: A2C läuft standardmäßig auf der GPU, was für MLP-Policies suboptimal ist und zu Warnungen führt.

**Symptom**: 
```
UserWarning: You are trying to run A2C on the GPU, but it is primarily intended to run on the CPU when not using a CNN policy
```

**Lösung**: Device-Parameter in der Konfiguration hinzugefügt:

```yaml
a2c:
  # ... andere Parameter ...
  device: "cpu"  # Erzwungen CPU für bessere Performance mit MLP-Policies
```

**Validierung**: Der ConfigManager validiert Device-Werte:
- Erlaubte Werte: `cpu`, `cuda`, `auto`
- Ungültige Werte führen zu ValueError

**Test**: Device-Validierung wird durch Unit-Tests überprüft.

## Dateistruktur

```yaml
# Pong RL-Agent Konfiguration
general:
  # Allgemeine Einstellungen
  total_timesteps: 100000000
  test_episodes: 10
  max_score: 11
  directories:
    best_model: "./best_model_{algorithm}/"
    checkpoints: "./checkpoints/"
    logs: "./logs/"
    tensorboard: "./tensorboard_logs/{algorithm}/"
    final_models: "./"

algorithms:
  # Algorithmus-spezifische Hyperparameter
  ppo:
    # PPO-spezifische Einstellungen
  a2c:
    # A2C-spezifische Einstellungen
  dqn:
    # DQN-spezifische Einstellungen

training:
  # Training-Einstellungen

testing:
  # Test-Einstellungen

ui:
  # UI-Einstellungen

logging:
  # Logging-Einstellungen

environment:
  # Umgebungs-Einstellungen
```

## Abschnitte im Detail

### 1. General (Allgemeine Einstellungen)

```yaml
general:
  # Maximale Anzahl von Trainings-Schritten
  total_timesteps: 100000000  # 100 Million Schritte
  
  # Anzahl von Test-Episoden
  test_episodes: 10
  
  # Maximale Punktzahl pro Spiel
  max_score: 11
  
  # Verzeichnisse
  directories:
    best_model: "./best_model_{algorithm}/"
    checkpoints: "./checkpoints/"
    logs: "./logs/"
    tensorboard: "./tensorboard_logs/{algorithm}/"
    final_models: "./"
```

**Parameter:**
- `total_timesteps`: Maximale Anzahl von Trainings-Schritten
- `test_episodes`: Anzahl von Episoden beim Testen
- `max_score`: Maximale Punktzahl pro Spiel
- `directories`: Verzeichnispfade (Platzhalter `{algorithm}` wird automatisch ersetzt)

### 2. Algorithms (Algorithmus-spezifische Hyperparameter)

#### PPO (Proximal Policy Optimization)

```yaml
algorithms:
  ppo:
    # Grundlegende Parameter
    learning_rate: 4e-4
    n_steps: 2048
    batch_size: 64
    n_epochs: 10
    gamma: 0.99
    gae_lambda: 0.95
    clip_range: 0.02
    clip_range_vf: null
    normalize_advantage: true
    ent_coef: 2
    vf_coef: 0.2
    max_grad_norm: 0.2
    use_sde: false
    sde_sample_freq: -1
    target_kl: null
    
    # Netzwerk-Architektur
    network_architecture:
      pi: [64, 64]  # Policy-Netzwerk
      vf: [64, 64]  # Value-Function-Netzwerk
    
    # Callback-Einstellungen
    callbacks:
      eval_freq: 1000
      save_freq: 5000
      name_prefix: "pong_model_ppo"
```

#### A2C (Advantage Actor-Critic)

```yaml
algorithms:
  a2c:
    # Grundlegende Parameter
    learning_rate: 7e-4
    n_steps: 5
    gamma: 0.99
    gae_lambda: 1.0
    ent_coef: 0.01
    vf_coef: 0.25
    max_grad_norm: 0.5
    rms_prop_eps: 1e-5
    use_rms_prop: true
    use_sde: false
    sde_sample_freq: -1
    normalize_advantage: false
    
    # Netzwerk-Architektur
    network_architecture:
      pi: [64, 64]  # Policy-Netzwerk
      vf: [64, 64]  # Value-Function-Netzwerk
    
    # Callback-Einstellungen
    callbacks:
      eval_freq: 1000
      save_freq: 5000
      name_prefix: "pong_model_a2c"
```

#### DQN (Deep Q-Network)

```yaml
algorithms:
  dqn:
    # Grundlegende Parameter
    learning_rate: 1e-4
    buffer_size: 1000000
    learning_starts: 50000
    batch_size: 32
    tau: 1.0
    gamma: 0.99
    train_freq: 4
    gradient_steps: 1
    target_update_interval: 10000
    exploration_fraction: 0.1
    exploration_initial_eps: 1.0
    exploration_final_eps: 0.05
    max_grad_norm: 10
    
    # Netzwerk-Architektur
    network_architecture: [64, 64]  # Einfache Liste für DQN
    
    # Callback-Einstellungen
    callbacks:
      eval_freq: 1000
      save_freq: 5000
      name_prefix: "pong_model_dqn"
```

### 3. Training (Training-Einstellungen)

```yaml
training:
  # Callback-Einstellungen
  eval_callback:
    deterministic: true
    render: false
  
  # Checkpoint-Einstellungen
  checkpoint_callback:
    save_freq: 5000
  
  # Allgemeine Einstellungen
  verbose: 1
  progress_bar: true
```

### 4. Testing (Test-Einstellungen)

```yaml
testing:
  deterministic: true
  render: false
```

### 5. UI (UI-Einstellungen)

```yaml
ui:
  window_width: 800
  window_height: 600
  fps: 60
  show_fps: true
  show_score: true
  show_algorithm: true
```

### 6. Logging (Logging-Einstellungen)

```yaml
logging:
  tensorboard: true
  console: true
  file: true
  level: "INFO"
```

### 7. Environment (Umgebungs-Einstellungen)

```yaml
environment:
  # Pong-Spiel-Einstellungen
  paddle_speed: 5
  ball_speed: 3
  paddle_height: 60
  paddle_width: 10
  ball_size: 10
  screen_width: 800
  screen_height: 600
  
  # Reward-Einstellungen
  reward_win: 1.0
  reward_lose: -1.0
  reward_hit: 0.1
  reward_miss: -0.1
```

## Verwendung

### 1. Konfiguration anzeigen

```bash
python3 train_rl_agent.py --show-config
```

### 2. Benutzerdefinierte Konfigurationsdatei

```bash
python3 train_rl_agent.py --config my_config.yml --show-config
```

### 3. Training mit Konfiguration

```bash
python3 train_rl_agent.py --mode train --algorithm ppo
python3 train_rl_agent.py --mode train --algorithm a2c
python3 train_rl_agent.py --mode train --algorithm dqn
```

### 4. Testen mit Konfiguration

```bash
python3 train_rl_agent.py --mode test --algorithm ppo
python3 train_rl_agent.py --mode test --algorithm a2c
python3 train_rl_agent.py --mode test --algorithm dqn
```

## Erweiterung um neue Algorithmen

Um einen neuen Algorithmus hinzuzufügen:

1. **Konfiguration hinzufügen** in `config.yml`:
```yaml
algorithms:
  new_algorithm:
    learning_rate: 1e-3
    batch_size: 128
    gamma: 0.99
    network_architecture:
      pi: [128, 128]
      vf: [128, 128]
    callbacks:
      eval_freq: 1000
      save_freq: 5000
      name_prefix: "pong_model_new_algorithm"
```

2. **Algorithmus-Klasse registrieren** in `train_rl_agent.py`:
```python
from stable_baselines3 import PPO, A2C, DQN, NEW_ALGORITHM

def get_algorithm_class(algorithm_name):
    algorithms = {
        'ppo': PPO,
        'a2c': A2C,
        'dqn': DQN,
        'new_algorithm': NEW_ALGORITHM
    }
    return algorithms.get(algorithm_name.lower())
```

## Validierung

Die Konfiguration wird automatisch validiert:

- **Erforderliche Abschnitte**: `general`, `algorithms`, `training`, `testing`
- **Algorithmus-Konfiguration**: Jeder Algorithmus muss `learning_rate` und `network_architecture` haben
- **Verzeichnisse**: Alle Verzeichnispfade werden auf Gültigkeit geprüft

## Vorteile

1. **Zentrale Verwaltung**: Alle Einstellungen an einem Ort
2. **Flexibilität**: Einfache Anpassung ohne Code-Änderungen
3. **Wiederverwendbarkeit**: Verschiedene Konfigurationen für verschiedene Experimente
4. **Validierung**: Automatische Prüfung der Konfiguration
5. **Dokumentation**: Selbst-dokumentierende Konfiguration
6. **Versionierung**: Konfigurationen können versioniert werden

## Beispiele

### Minimal-Konfiguration

```yaml
general:
  total_timesteps: 1000000
  test_episodes: 5
  max_score: 11
  directories:
    best_model: "./best_model_{algorithm}/"
    checkpoints: "./checkpoints/"
    logs: "./logs/"
    tensorboard: "./tensorboard_logs/{algorithm}/"
    final_models: "./"

algorithms:
  ppo:
    learning_rate: 4e-4
    batch_size: 64
    gamma: 0.99
    network_architecture:
      pi: [64, 64]
      vf: [64, 64]
    callbacks:
      eval_freq: 1000
      save_freq: 5000
      name_prefix: "pong_model_ppo"

training:
  verbose: 1
  progress_bar: true
  eval_callback:
    deterministic: true
    render: false

testing:
  deterministic: true
  render: false
```

### Erweiterte Konfiguration

Siehe die vollständige `config.yml` Datei für alle verfügbaren Optionen.
