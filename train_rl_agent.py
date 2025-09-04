#!/usr/bin/env python3
"""
Training-Skript für den RL-Agent im Pong-Spiel
"""

import os
import numpy as np
from stable_baselines3 import PPO, A2C, DQN
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from pong_env import PongEnv
from pong_rl_ui import PongRLUI
from config_manager import get_config


def make_env(opponent_model_path=None):
    """Erstellt eine Pong-Umgebung"""
    return PongEnv(opponent_model_path=opponent_model_path)


def make_eval_env(opponent_model_path=None):
    """Erstellt eine Pong-Umgebung für die Evaluierung mit Monitor Wrapper"""
    return Monitor(PongEnv(opponent_model_path=opponent_model_path))


def get_algorithm_class(algorithm_name):
    """Gibt die entsprechende Algorithmus-Klasse zurück"""
    algorithms = {
        'ppo': PPO,
        'a2c': A2C,
        'dqn': DQN
    }
    return algorithms.get(algorithm_name.lower())


def get_model_filename(algorithm_name):
    """Gibt den Modell-Dateinamen für den Algorithmus zurück"""
    config = get_config()
    final_models_dir = config.get_directory('final_models')
    return f"{final_models_dir}pong_agent_{algorithm_name.lower()}"


def get_best_model_path(algorithm_name):
    """Gibt den Pfad zum besten Modell für den Algorithmus zurück"""
    config = get_config()
    return config.get_directory('best_model', algorithm_name) + "best_model"


def load_best_model_if_exists(algorithm_name):
    """Lädt das beste Modell falls vorhanden, sonst None"""
    best_model_path = get_best_model_path(algorithm_name)
    if os.path.exists(best_model_path + ".zip"):
        print(f"Lade bestes Modell aus {best_model_path}...")
        try:
            algorithm_class = get_algorithm_class(algorithm_name)
            config = get_config()
            hyperparams = config.get_algorithm_hyperparameters(algorithm_name)
            
            # Lade Modell mit Device-Parameter
            model = algorithm_class.load(best_model_path, device=hyperparams.get('device', 'auto'))
            print("Bestes Modell erfolgreich geladen!")
            return model
        except Exception as e:
            print(f"Fehler beim Laden des besten Modells: {e}")
            print("Erstelle neues Modell...")
            return None
    else:
        print("Kein bestes Modell gefunden. Erstelle neues Modell...")
        return None


def create_model(algorithm_name, env):
    """Erstellt ein neues Modell mit den entsprechenden Hyperparametern"""
    algorithm_class = get_algorithm_class(algorithm_name)
    config = get_config()
    
    # Lade Konfiguration für den Algorithmus
    algorithm_config = config.get_algorithm_config(algorithm_name)
    hyperparams = config.get_algorithm_hyperparameters(algorithm_name)
    network_arch = config.get_network_architecture(algorithm_name)
    tensorboard_log = config.get_directory('tensorboard', algorithm_name)
    training_config = config.get_training_config()
    
    # Erstelle policy_kwargs basierend auf Netzwerk-Architektur
    if algorithm_name.lower() == 'dqn':
        policy_kwargs = dict(net_arch=network_arch)
    else:
        policy_kwargs = dict(net_arch=network_arch)
    
    # Erstelle Modell mit Konfiguration
    return algorithm_class(
        "MlpPolicy",
        env,
        tensorboard_log=tensorboard_log,
        policy_kwargs=policy_kwargs,
        verbose=training_config.get('verbose', 1),
        **hyperparams
    )


def train_agent(algorithm_name, opponent_model_path=None):
    """Trainiert den RL-Agent"""
    config = get_config()
    general_config = config.get_general_config()
    training_config = config.get_training_config()
    callback_config = config.get_callback_config(algorithm_name)
    
    print(f"Starte Training des Pong RL-Agents mit {algorithm_name.upper()}...")
    
    if opponent_model_path:
        print(f"Training gegen Modell: {opponent_model_path}")
    else:
        print("Training gegen scripted Agent")
    
    # Umgebung erstellen
    env = DummyVecEnv([lambda: make_env(opponent_model_path)])
    
    # Evaluationsumgebung für Callbacks mit Monitor Wrapper
    eval_env = DummyVecEnv([lambda: make_eval_env(opponent_model_path)])
    
    # Callbacks für Training
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=config.get_directory('best_model', algorithm_name),
        log_path=config.get_directory('logs'),
        eval_freq=callback_config.get('eval_freq', 1000),
        deterministic=training_config.get('eval_callback', {}).get('deterministic', True),
        render=training_config.get('eval_callback', {}).get('render', False)
    )
    
    checkpoint_callback = CheckpointCallback(
        save_freq=callback_config.get('save_freq', 5000),
        save_path=config.get_directory('checkpoints'),
        name_prefix=callback_config.get('name_prefix', f"pong_model_{algorithm_name.lower()}")
    )
    
    # Prüfe ob bestes Modell vorhanden ist und lade es
    model = load_best_model_if_exists(algorithm_name)
    
    # Falls kein bestes Modell vorhanden, erstelle neues
    if model is None:
        # Agent erstellen
        model = create_model(algorithm_name, env)
    else:
        # Umgebung für das geladene Modell setzen
        model.set_env(env)
        print("Umgebung für geladenes Modell gesetzt.")
    
    # Training starten
    print("Training läuft... Drücken Sie Ctrl+C zum Stoppen")
    try:
        model.learn(
            total_timesteps=general_config.get('total_timesteps', 500000),
            callback=[eval_callback, checkpoint_callback],
            progress_bar=training_config.get('progress_bar', True)
        )
    except KeyboardInterrupt:
        print("\nTraining gestoppt durch Benutzer")
    
    # Modell speichern
    model_filename = get_model_filename(algorithm_name)
    model.save(model_filename)
    print(f"Training abgeschlossen. Modell gespeichert als '{model_filename}'")


def test_agent(algorithm_name, model_path=None, opponent_model_path=None):
    """Testet den trainierten Agent"""
    config = get_config()
    general_config = config.get_general_config()
    testing_config = config.get_testing_config()
    
    if model_path is None:
        model_path = get_model_filename(algorithm_name)
    
    print(f"Teste {algorithm_name.upper()}-Agent aus {model_path}...")
    
    if opponent_model_path:
        print(f"Gegen Modell: {opponent_model_path}")
    else:
        print("Gegen scripted Agent")
    
    # Modell laden
    algorithm_class = get_algorithm_class(algorithm_name)
    model = algorithm_class.load(model_path)
    
    # Testumgebung erstellen mit Monitor Wrapper
    env = Monitor(PongEnv(opponent_model_path=opponent_model_path))
    
    # Test-Episoden
    n_episodes = general_config.get('test_episodes', 10)
    total_rewards = []
    wins = 0
    
    for episode in range(n_episodes):
        obs, _ = env.reset()
        episode_reward = 0
        steps = 0
        
        while True:
            action, _ = model.predict(obs, deterministic=testing_config.get('deterministic', True))
            obs, reward, terminated, truncated, _ = env.step(action)
            episode_reward += reward
            steps += 1
            
            if terminated or truncated:
                break
        
        total_rewards.append(episode_reward)
        
        # Prüfe ob Agent gewonnen hat
        if env.env.game.r_score >= env.env.max_score:
            wins += 1
        
        print(f"Episode {episode + 1}: Reward = {episode_reward:.2f}, "
              f"Score = {env.env.game.l_score}-{env.env.game.r_score}, Steps = {steps}")
    
    avg_reward = np.mean(total_rewards)
    win_rate = wins / n_episodes
    
    print(f"\nTest-Ergebnisse für {algorithm_name.upper()}:")
    print(f"Durchschnittlicher Reward: {avg_reward:.2f}")
    print(f"Gewinnrate: {win_rate:.1%}")
    print(f"Gewonnene Spiele: {wins}/{n_episodes}")
    
    # Monitor-Statistiken ausgeben
    if hasattr(env, 'get_episode_rewards'):
        episode_rewards = env.get_episode_rewards()
        episode_lengths = env.get_episode_lengths()
        print(f"Monitor-Statistiken:")
        print(f"  Durchschnittliche Episode-Länge: {np.mean(episode_lengths):.1f}")
        print(f"  Standardabweichung der Rewards: {np.std(episode_rewards):.2f}")


def test_agent_ui(algorithm_name, model_path=None, opponent_model_path=None):
    """Testet den trainierten Agent mit UI"""
    if model_path is None:
        model_path = get_model_filename(algorithm_name)
    
    print(f"Starte UI-Test mit {algorithm_name.upper()}-Agent aus {model_path}...")
    
    if opponent_model_path:
        print(f"Gegen Modell: {opponent_model_path}")
    else:
        print("Gegen scripted Agent")
    
    try:
        # UI mit dem geladenen Modell und Gegner-Modell starten
        ui = PongRLUI(model_path, opponent_model_path=opponent_model_path)
        ui.run()
    except Exception as e:
        print(f"Fehler beim Starten der UI: {e}")
        print("Führe normalen Test durch...")
        test_agent(algorithm_name, model_path, opponent_model_path)


def cleanup_training_files():
    """Bereinigt alte Checkpoint- und Best-Model-Dateien."""
    config = get_config()
    checkpoints_dir = config.get_directory('checkpoints')
    best_models_dir = config.get_directory('best_model')
    final_models_dir = config.get_directory('final_models')

    print(f"Bereinige alte Dateien in {checkpoints_dir}...")
    for file in os.listdir(checkpoints_dir):
        if file.endswith(".zip"):
            os.remove(os.path.join(checkpoints_dir, file))
            print(f"  Entferne {file}")

    print(f"Bereinige alte Dateien in {best_models_dir}...")
    for file in os.listdir(best_models_dir):
        if file.endswith(".zip"):
            os.remove(os.path.join(best_models_dir, file))
            print(f"  Entferne {file}")

    print(f"Bereinige alte Dateien in {final_models_dir}...")
    for file in os.listdir(final_models_dir):
        if file.endswith(".zip"):
            os.remove(os.path.join(final_models_dir, file))
            print(f"  Entferne {file}")


def cleanup_and_train(algorithm_name, opponent_model_path=None):
    """Bereinigt alte Dateien und startet das Training"""
    print("=== Training mit automatischer Bereinigung ===")
    
    # Bereinige alte Dateien
    cleanup_training_files()
    
    # Starte Training
    train_agent(algorithm_name, opponent_model_path)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Pong RL-Agent Training")
    parser.add_argument("--mode", choices=["train", "test", "test-ui"], default="train",
                       help="Trainings-, Test- oder Test-UI-Modus")
    parser.add_argument("--algorithm", choices=["ppo", "a2c", "dqn"], default="ppo",
                       help="Zu verwendender RL-Algorithmus")
    parser.add_argument("--model", default=None,
                       help="Pfad zum Modell für Tests (falls None, wird Standard-Name verwendet)")
    parser.add_argument("--opponent", default=None,
                       help="Pfad zum Gegner-Modell (falls None, wird scripted Agent verwendet)")
    parser.add_argument("--config", default="config.yml",
                       help="Pfad zur Konfigurationsdatei")
    parser.add_argument("--show-config", action="store_true",
                       help="Zeigt die aktuelle Konfiguration an")
    
    args = parser.parse_args()
    
    # Lade und validiere Konfiguration
    try:
        config = get_config()
        config.validate_config()
        
        if args.show_config:
            config.print_config_summary()
            exit(0)
            
    except Exception as e:
        print(f"Fehler beim Laden der Konfiguration: {e}")
        exit(1)
    
    # Prüfe ob der Algorithmus unterstützt wird
    supported_algorithms = config.get_supported_algorithms()
    if args.algorithm not in supported_algorithms:
        print(f"Fehler: Algorithmus '{args.algorithm}' wird nicht unterstützt!")
        print(f"Verfügbare Algorithmen: {', '.join(supported_algorithms)}")
        exit(1)
    
    if args.mode == "train":
        train_agent(args.algorithm, args.opponent)
    elif args.mode == "test":
        test_agent(args.algorithm, args.model, args.opponent)
    elif args.mode == "test-ui":
        test_agent_ui(args.algorithm, args.model, args.opponent)
