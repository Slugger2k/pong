# Pong RL-Agent Finetuning System

## Übersicht

Das Finetuning-System ermöglicht es, vor-trainierte RL-Agenten mit optimierten Hyperparametern weiter zu trainieren, um ihre Performance zu verbessern.

## Dateien

- `config_finetuning.yml` - Optimierte Konfiguration für Finetuning
- `finetune_rl_agent.py` - Hauptskript für Finetuning
- `tests/test_finetuning.py` - Tests für das Finetuning-System

## Finetuning-Konfiguration

### Optimierte Hyperparameter

Die `config_finetuning.yml` enthält speziell für das Finetuning optimierte Werte:

#### Allgemeine Einstellungen
- **Reduzierte Trainings-Schritte**: 100k statt 100M für schnelles Finetuning
- **Mehr Test-Episoden**: 20 für bessere Evaluierung
- **Separate Verzeichnisse**: `_finetuned` Suffix für saubere Trennung

#### Algorithmus-spezifische Optimierungen

##### PPO
```yaml
learning_rate: 1e-4  # Reduziert für stabileres Finetuning
n_steps: 1024        # Reduziert für häufigeres Update
batch_size: 32       # Kleinere Batches für bessere Generalisierung
n_epochs: 4          # Weniger Epochs um Overfitting zu vermeiden
clip_range: 0.1      # Reduziert für konservativere Updates
ent_coef: 0.01       # Reduziert für weniger Exploration
target_kl: 0.01      # KL-Divergenz-Limit für konservative Updates
```

##### A2C
```yaml
learning_rate: 1e-3  # Reduziert für stabileres Finetuning
n_steps: 1024        # Reduziert für häufigeres Update
ent_coef: 0.01       # Reduziert für weniger Exploration
```

##### DQN
```yaml
learning_rate: 5e-5  # Sehr kleine LR für konservatives Finetuning
buffer_size: 50000   # Kleinerer Buffer für schnelleres Lernen
learning_starts: 1000 # Früherer Start
batch_size: 32       # Kleinere Batches
tau: 0.001           # Langsamere Target-Netzwerk-Updates
exploration_fraction: 0.1 # Weniger Exploration
```

#### Netzwerk-Architektur
- **Kleinere Netze**: [64, 64] statt [128, 128] für Finetuning
- **Weniger Parameter**: Reduziert Overfitting-Risiko

#### Reward-System
- **Subtilere Rewards**: Reduzierte Werte für feinere Anpassung
- **reward_hit**: 0.3 statt 0.5
- **reward_miss**: -0.3 statt -0.5
- **reward_step**: -0.0005 statt -0.001

## Verwendung

### Finetuning durchführen

```bash
# Finetuning eines A2C-Agents
python3 finetune_rl_agent.py \
  --mode finetune \
  --algorithm a2c \
  --pretrained_model ./pong_agent_a2c \
  --opponent_model ./pong_agent_dqn

# Finetuning eines PPO-Agents
python3 finetune_rl_agent.py \
  --mode finetune \
  --algorithm ppo \
  --pretrained_model ./pong_agent_ppo
```

### Fein-getunten Agent testen

```bash
# Test des fein-getunten Agents
python3 finetune_rl_agent.py \
  --mode test \
  --algorithm a2c \
  --test_model ./pong_agent_a2c_finetuned \
  --opponent_model ./pong_agent_dqn
```

## Finetuning-spezifische Features

### Early Stopping
```yaml
early_stopping:
  enabled: true
  patience: 10        # Anzahl Evaluierungen ohne Verbesserung
  min_delta: 0.01     # Minimale Verbesserung
```

### Learning Rate Scheduling
```yaml
lr_scheduling:
  enabled: true
  initial_lr: 1e-3
  final_lr: 1e-5
  decay_steps: 50000
```

### Gradient Clipping
```yaml
gradient_clipping:
  enabled: true
  max_norm: 0.5
```

### Regularisierung
```yaml
regularization:
  dropout_rate: 0.1
  weight_decay: 1e-4
```

## Verzeichnisstruktur

```
best_model_a2c_finetuned/     # Beste fein-getunten Modelle
checkpoints_finetuned/        # Checkpoints während Finetuning
logs_finetuned/              # Logs für Finetuning
tensorboard_logs/a2c_finetuned/ # TensorBoard-Logs
```

## Vorteile des Finetuning-Systems

### 1. Schnelleres Training
- Reduzierte Trainings-Schritte (100k vs 100M)
- Kleinere Netzwerk-Architekturen
- Optimierte Hyperparameter

### 2. Bessere Generalisierung
- Konservativere Updates
- Weniger Exploration
- Subtilere Reward-Signale

### 3. Overfitting-Prävention
- Early Stopping
- Regularisierung
- Gradient Clipping

### 4. Saubere Trennung
- Separate Verzeichnisse
- Klare Namenskonventionen
- Unabhängige Logs

## Best Practices

### 1. Vor-trainiertes Modell wählen
- Verwende ein gut trainiertes Modell als Basis
- Achte auf ähnliche Umgebungsbedingungen
- Prüfe die Performance vor dem Finetuning

### 2. Hyperparameter anpassen
- Reduziere Learning Rate für stabileres Training
- Verwende kleinere Batch-Sizes
- Erhöhe Evaluierungs-Frequenz

### 3. Monitoring
- Überwache Training mit TensorBoard
- Prüfe Early Stopping-Metriken
- Validiere auf separatem Test-Set

### 4. Iteratives Finetuning
- Starte mit konservativen Parametern
- Passe basierend auf Ergebnissen an
- Dokumentiere Änderungen

## Troubleshooting

### Häufige Probleme

#### 1. Keine Verbesserung
- Reduziere Learning Rate weiter
- Erhöhe Patience für Early Stopping
- Prüfe Reward-Signal

#### 2. Overfitting
- Erhöhe Regularisierung
- Reduziere Netzwerk-Größe
- Verwende mehr Dropout

#### 3. Instabiles Training
- Erhöhe Gradient Clipping
- Reduziere Batch-Size
- Verwende stabilere Optimizer

## Tests

Führe die Tests aus, um sicherzustellen, dass das Finetuning-System korrekt funktioniert:

```bash
python3 -m pytest tests/test_finetuning.py -v
```

## Integration

Das Finetuning-System ist vollständig in das bestehende Training-System integriert:

- Verwendet denselben ConfigManager
- Kompatible mit allen Algorithmen
- Unterstützt alle bestehenden Features
- Separate Logs und Verzeichnisse
