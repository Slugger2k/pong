import gymnasium as gym
import numpy as np
from gymnasium import spaces
from game_logic import PongGame
import sys
from stable_baselines3 import PPO


class PongEnv(gym.Env):
    """Gymnasium-Umgebung für das Pong-Spiel mit Reinforcement Learning"""
    
    def __init__(self, width: int = 600, height: int = 400, max_score: int = 1, 
                 max_steps: int = sys.maxsize, opponent_model_path: str = None):
        super().__init__()
        
        self.width = width
        self.height = height
        self.max_score = max_score
        self.max_steps = max_steps
        self.opponent_model_path = opponent_model_path
        
        # Action Space: 0 = nichts, 1 = hoch, 2 = runter
        self.action_space = spaces.Discrete(3)
        
        # Observation Space: [ball_x, ball_y, paddle_y, ball_vel_x, ball_vel_y]
        # Normalisiert zwischen 0 und 1
        self.observation_space = spaces.Box(
            low=0, high=1, shape=(5,), dtype=np.float32
        )
        
        # Spielinstanz
        self.game = None
        self.previous_score = 0
        self.previous_paddle_hit = False
        self.step_count = 0
        
        # Gegner-Modell laden falls angegeben
        self.opponent_model = None
        if opponent_model_path:
            try:
                self.opponent_model = PPO.load(opponent_model_path)
                print(f"Gegner-Modell erfolgreich aus {opponent_model_path} geladen")
            except Exception as e:
                print(f"Fehler beim Laden des Gegner-Modells: {e}")
                print("Verwende scripted Agent als Gegner...")
                self.opponent_model = None
        
    def reset(self, seed=None, options=None):
        """Setzt die Umgebung zurück"""
        super().reset(seed=seed)
        
        self.game = PongGame(self.width, self.height)
        self.previous_score = 0
        self.previous_paddle_hit = False
        self.step_count = 0
        
        # Gegner-AI aktualisieren
        self._update_opponent_paddle()
        
        return self._get_observation(), {}
    
    def step(self, action):
        """Führt eine Aktion aus und gibt den neuen Zustand zurück"""
        # Gegner-AI aktualisieren
        self._update_opponent_paddle()
        
        # RL-Agent steuert Paddle 2 (rechts)
        if action == 1:  # Hoch
            self.game.set_paddle2_velocity(-8)
        elif action == 2:  # Runter
            self.game.set_paddle2_velocity(8)
        else:  # Nichts
            self.game.set_paddle2_velocity(0)
        
        # Spiel aktualisieren
        self.game.update()
        
        # Schritt-Zähler erhöhen
        self.step_count += 1
        
        # Beobachtung und Reward berechnen
        observation = self._get_observation()
        reward = self._calculate_reward()
        terminated = self._is_terminated()
        truncated = self._is_truncated()
        
        return observation, reward, terminated, truncated, {}
    
    def _get_observation(self):
        """Gibt die normalisierte Beobachtung zurück"""
        # Ball-Position normalisieren
        ball_x = self.game.ball_pos[0] / self.width
        ball_y = self.game.ball_pos[1] / self.height
        
        # Paddle-Position normalisieren (nur Y-Koordinate)
        paddle_y = self.game.paddle2_pos[1] / self.height
        
        # Ball-Geschwindigkeit normalisieren
        ball_vel_x = (self.game.ball_vel[0] + 10) / 20  # Normalisiert von [-10, 10] zu [0, 1]
        ball_vel_y = (self.game.ball_vel[1] + 10) / 20  # Normalisiert von [-10, 10] zu [0, 1]
        
        return np.array([ball_x, ball_y, paddle_y, ball_vel_x, ball_vel_y], dtype=np.float32)
    
    def _get_opponent_observation(self):
        """Gibt die Beobachtung für den Gegner zurück (gespiegelt)"""
        # Ball-Position normalisieren (gespiegelt für Gegner)
        ball_x = (self.width - self.game.ball_pos[0]) / self.width
        ball_y = self.game.ball_pos[1] / self.height
        
        # Paddle-Position normalisieren (nur Y-Koordinate)
        paddle_y = self.game.paddle1_pos[1] / self.height
        
        # Ball-Geschwindigkeit normalisieren (X-Geschwindigkeit gespiegelt)
        ball_vel_x = (-self.game.ball_vel[0] + 10) / 20  # Normalisiert von [-10, 10] zu [0, 1]
        ball_vel_y = (self.game.ball_vel[1] + 10) / 20  # Normalisiert von [-10, 10] zu [0, 1]
        
        return np.array([ball_x, ball_y, paddle_y, ball_vel_x, ball_vel_y], dtype=np.float32)
    
    def _calculate_reward(self):
        """Berechnet den Reward basierend auf dem Spielzustand"""
        reward = 0
        
        # Reward für Paddle-Kollision
        current_paddle_hit = self._check_paddle_hit()
        if current_paddle_hit and not self.previous_paddle_hit:
            reward += 1.0  # Positiver Reward für erfolgreiche Abwehr
        self.previous_paddle_hit = current_paddle_hit
        
        # Reward für Punktgewinn/Verlust
        if self.game.r_score > self.previous_score:
            reward += 10.0  # Großer positiver Reward für Sieg
        elif self.game.l_score > self.previous_score:
            reward -= 10.0  # Großer negativer Reward für Niederlage
        
        self.previous_score = max(self.game.l_score, self.game.r_score)
        
        # Kleiner negativer Reward für jeden Zeitschritt (ermutigt schnelles Spiel)
        reward -= 0.001
        
        return reward
    
    def _check_paddle_hit(self):
        """Überprüft, ob der Ball das Paddle getroffen hat"""
        # Vereinfachte Kollisionserkennung für Paddle 2 (rechts)
        ball_x = self.game.ball_pos[0]
        ball_y = self.game.ball_pos[1]
        paddle_y = self.game.paddle2_pos[1]
        
        # Prüfe ob Ball in der Nähe des Paddles ist
        if (ball_x >= self.width - 30 and  # Ball ist nah am rechten Paddle
            abs(ball_y - paddle_y) <= 40):  # Ball ist auf Höhe des Paddles
            return True
        return False
    
    def _is_terminated(self):
        """Prüft ob das Spiel beendet ist"""
        return (self.game.l_score >= self.max_score or 
                self.game.r_score >= self.max_score)
    
    def _is_truncated(self):
        """Prüft ob die Episode abgebrochen werden soll"""
        return self.step_count >= self.max_steps
    
    def _update_opponent_paddle(self):
        """Aktualisiert das Gegner-Paddle basierend auf Modell oder scripted AI"""
        if self.opponent_model is not None:
            # Verwende geladenes Modell als Gegner
            opponent_obs = self._get_opponent_observation()
            try:
                action, _ = self.opponent_model.predict(opponent_obs, deterministic=True)
                if action == 1:  # Hoch
                    self.game.set_paddle1_velocity(-8)
                elif action == 2:  # Runter
                    self.game.set_paddle1_velocity(8)
                else:  # Nichts
                    self.game.set_paddle1_velocity(0)
            except Exception as e:
                print(f"Fehler bei Modell-Vorhersage: {e}")
                # Fallback zu scripted AI
                self._update_scripted_ai_paddle()
        else:
            # Verwende scripted AI
            self._update_scripted_ai_paddle()
    
    def _update_scripted_ai_paddle(self):
        """Einfache AI für Paddle 1 (links)"""
        # AI folgt dem Ball mit einer gewissen Verzögerung
        ball_y = self.game.ball_pos[1]
        paddle_y = self.game.paddle1_pos[1]
        
        # Einfache Regel: Bewege Paddle in Richtung Ball
        # Sehr kleine Toleranz für bessere Reaktion
        if ball_y < paddle_y - 2:
            self.game.set_paddle1_velocity(-6)
        elif ball_y > paddle_y + 2:
            self.game.set_paddle1_velocity(6)
        else:
            self.game.set_paddle1_velocity(0)
    
    def render(self):
        """Rendering-Methode (wird von der UI übernommen)"""
        pass
    
    def close(self):
        """Schließt die Umgebung"""
        pass
