#!/usr/bin/env python3
"""
Training-Skript für den RL-Agent im Pong-Spiel
"""

import os
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from pong_env import PongEnv
from pong_rl_ui import PongRLUI


def make_env(opponent_model_path=None):
    """Erstellt eine Pong-Umgebung"""
    return PongEnv(opponent_model_path=opponent_model_path)


def make_eval_env(opponent_model_path=None):
    """Erstellt eine Pong-Umgebung für die Evaluierung mit Monitor Wrapper"""
    return Monitor(PongEnv(opponent_model_path=opponent_model_path))


def load_best_model_if_exists():
    """Lädt das beste Modell falls vorhanden, sonst None"""
    best_model_path = "./best_model/best_model"
    if os.path.exists(best_model_path + ".zip"):
        print(f"Lade bestes Modell aus {best_model_path}...")
        try:
            model = PPO.load(best_model_path)
            print("Bestes Modell erfolgreich geladen!")
            return model
        except Exception as e:
            print(f"Fehler beim Laden des besten Modells: {e}")
            print("Erstelle neues Modell...")
            return None
    else:
        print("Kein bestes Modell gefunden. Erstelle neues Modell...")
        return None


def train_agent(opponent_model_path=None):
    """Trainiert den RL-Agent"""
    print("Starte Training des Pong RL-Agents...")
    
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
        best_model_save_path="./best_model/",
        log_path="./logs/",
        eval_freq=1000,
        deterministic=True,
        render=False
    )
    
    checkpoint_callback = CheckpointCallback(
        save_freq=5000,
        save_path="./checkpoints/",
        name_prefix="pong_model"
    )
    
    # Prüfe ob bestes Modell vorhanden ist und lade es
    model = load_best_model_if_exists()
    
    # Falls kein bestes Modell vorhanden, erstelle neues
    if model is None:
        # PPO-Agent erstellen
        model = PPO(
            "MlpPolicy",
            env,
            learning_rate=4e-4,
            n_steps=2048,
            batch_size=64,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.02,
            clip_range_vf=None,
            normalize_advantage=True,
            ent_coef=2,
            vf_coef=0.2,
            max_grad_norm=0.2,
            use_sde=False,
            sde_sample_freq=-1,
            target_kl=None,
            tensorboard_log="./tensorboard_logs/",
            policy_kwargs=dict(
                net_arch=dict(pi=[64, 64], vf=[64, 64])
            ),
            verbose=1
        )
    else:
        # Umgebung für das geladene Modell setzen
        model.set_env(env)
        print("Umgebung für geladenes Modell gesetzt.")
    
    # Training starten
    print("Training läuft... Drücken Sie Ctrl+C zum Stoppen")
    try:
        model.learn(
            total_timesteps=100000000,  # 100 Million Schritte
            callback=[eval_callback, checkpoint_callback],
            progress_bar=True
        )
    except KeyboardInterrupt:
        print("\nTraining gestoppt durch Benutzer")
    
    # Modell speichern
    model.save("pong_agent_final")
    print("Training abgeschlossen. Modell gespeichert als 'pong_agent_final'")


def test_agent(model_path="pong_agent_final", opponent_model_path=None):
    """Testet den trainierten Agent"""
    print(f"Teste Agent aus {model_path}...")
    
    if opponent_model_path:
        print(f"Gegen Modell: {opponent_model_path}")
    else:
        print("Gegen scripted Agent")
    
    # Modell laden
    model = PPO.load(model_path)
    
    # Testumgebung erstellen mit Monitor Wrapper
    env = Monitor(PongEnv(opponent_model_path=opponent_model_path))
    
    # Test-Episoden
    n_episodes = 10
    total_rewards = []
    wins = 0
    
    for episode in range(n_episodes):
        obs, _ = env.reset()
        episode_reward = 0
        steps = 0
        
        while True:
            action, _ = model.predict(obs, deterministic=True)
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
    
    print(f"\nTest-Ergebnisse:")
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


def test_agent_ui(model_path="pong_agent_final", opponent_model_path=None):
    """Testet den trainierten Agent mit UI"""
    print(f"Starte UI-Test mit Agent aus {model_path}...")
    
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
        test_agent(model_path, opponent_model_path)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Pong RL-Agent Training")
    parser.add_argument("--mode", choices=["train", "test", "test-ui"], default="train",
                       help="Trainings-, Test- oder Test-UI-Modus")
    parser.add_argument("--model", default="pong_agent_final",
                       help="Pfad zum Modell für Tests")
    parser.add_argument("--opponent", default=None,
                       help="Pfad zum Gegner-Modell (falls None, wird scripted Agent verwendet)")
    
    args = parser.parse_args()
    
    if args.mode == "train":
        train_agent(args.opponent)
    elif args.mode == "test":
        test_agent(args.model, args.opponent)
    elif args.mode == "test-ui":
        test_agent_ui(args.model, args.opponent)
