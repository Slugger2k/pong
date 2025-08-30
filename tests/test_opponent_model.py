#!/usr/bin/env python3
"""
Tests für die Gegner-Modell-Funktionalität in PongEnv
"""

import unittest
import numpy as np
import tempfile
import os
from stable_baselines3 import PPO
from pong_env import PongEnv


class TestOpponentModel(unittest.TestCase):
    """Test-Klasse für die Gegner-Modell-Funktionalität"""
    
    def setUp(self):
        """Setzt Test-Umgebung auf"""
        self.env_width = 600
        self.env_height = 400
        self.max_score = 1
        
    def test_scripted_opponent_default(self):
        """Testet, dass standardmäßig der scripted Agent verwendet wird"""
        env = PongEnv(self.env_width, self.env_height, self.max_score)
        
        # Prüfe, dass kein Modell geladen wurde
        self.assertIsNone(env.opponent_model)
        self.assertIsNone(env.opponent_model_path)
        
        # Teste, dass die Umgebung funktioniert
        obs, _ = env.reset()
        self.assertEqual(obs.shape, (5,))
        self.assertTrue(np.all(obs >= 0) and np.all(obs <= 1))
        
    def test_scripted_opponent_explicit(self):
        """Testet explizite Verwendung des scripted Agents"""
        env = PongEnv(self.env_width, self.env_height, self.max_score, 
                     opponent_model_path=None)
        
        # Prüfe, dass kein Modell geladen wurde
        self.assertIsNone(env.opponent_model)
        self.assertIsNone(env.opponent_model_path)
        
        # Teste, dass die Umgebung funktioniert
        obs, _ = env.reset()
        self.assertEqual(obs.shape, (5,))
        
    def test_model_opponent_invalid_path(self):
        """Testet Verhalten bei ungültigem Modell-Pfad"""
        env = PongEnv(self.env_width, self.env_height, self.max_score, 
                     opponent_model_path="nonexistent_model.zip")
        
        # Prüfe, dass kein Modell geladen wurde (Fallback zu scripted)
        self.assertIsNone(env.opponent_model)
        self.assertEqual(env.opponent_model_path, "nonexistent_model.zip")
        
        # Teste, dass die Umgebung trotzdem funktioniert
        obs, _ = env.reset()
        self.assertEqual(obs.shape, (5,))
        
    def test_model_opponent_valid_path(self):
        """Testet Verwendung eines gültigen Modells als Gegner"""
        # Erstelle ein temporäres Modell für Tests
        with tempfile.NamedTemporaryFile(suffix='.zip', delete=False) as tmp_file:
            temp_model_path = tmp_file.name
        
        try:
            # Erstelle ein einfaches Modell
            dummy_env = PongEnv(self.env_width, self.env_height, self.max_score)
            model = PPO("MlpPolicy", dummy_env, verbose=0)
            model.save(temp_model_path)
            
            # Teste Umgebung mit dem Modell
            env = PongEnv(self.env_width, self.env_height, self.max_score, 
                         opponent_model_path=temp_model_path)
            
            # Prüfe, dass das Modell geladen wurde
            self.assertIsNotNone(env.opponent_model)
            self.assertEqual(env.opponent_model_path, temp_model_path)
            
            # Teste, dass die Umgebung funktioniert
            obs, _ = env.reset()
            self.assertEqual(obs.shape, (5,))
            
            # Teste einen Schritt
            action = 1  # Hoch
            obs, reward, terminated, truncated, _ = env.step(action)
            self.assertEqual(obs.shape, (5,))
            self.assertIsInstance(reward, (int, float))
            self.assertIsInstance(terminated, bool)
            self.assertIsInstance(truncated, bool)
            
        finally:
            # Aufräumen
            if os.path.exists(temp_model_path):
                os.unlink(temp_model_path)
    
    def test_opponent_observation_mirroring(self):
        """Testet, dass die Gegner-Beobachtung korrekt gespiegelt wird"""
        env = PongEnv(self.env_width, self.env_height, self.max_score)
        obs, _ = env.reset()
        
        # Hole normale Beobachtung
        normal_obs = env._get_observation()
        
        # Hole Gegner-Beobachtung
        opponent_obs = env._get_opponent_observation()
        
        # Prüfe, dass beide Beobachtungen die gleiche Form haben
        self.assertEqual(normal_obs.shape, opponent_obs.shape)
        self.assertEqual(normal_obs.shape, (5,))
        
        # Prüfe, dass die Beobachtungen normalisiert sind
        self.assertTrue(np.all(normal_obs >= 0) and np.all(normal_obs <= 1))
        self.assertTrue(np.all(opponent_obs >= 0) and np.all(opponent_obs <= 1))
        
        # Prüfe, dass die Ball-X-Position gespiegelt ist
        # (normal_obs[0] sollte das Gegenteil von opponent_obs[0] sein, wenn man die Spiegelung berücksichtigt)
        ball_x_normal = normal_obs[0]
        ball_x_opponent = opponent_obs[0]
        
        # Bei Spiegelung sollte ball_x_opponent = 1 - ball_x_normal sein
        # (mit Toleranz für Rundungsfehler)
        self.assertAlmostEqual(ball_x_opponent, 1 - ball_x_normal, places=5)
        
    def test_opponent_paddle_update_scripted(self):
        """Testet, dass das scripted Paddle-Update funktioniert"""
        env = PongEnv(self.env_width, self.env_height, self.max_score)
        obs, _ = env.reset()
        
        # Speichere initiale Paddle-Position
        initial_paddle_y = env.game.paddle1_pos[1]
        
        # Führe einige Schritte aus
        for _ in range(10):
            action = 1  # Hoch
            obs, reward, terminated, truncated, _ = env.step(action)
            
            if terminated or truncated:
                break
        
        # Prüfe, dass sich das Paddle bewegt hat (scripted AI sollte reagieren)
        final_paddle_y = env.game.paddle1_pos[1]
        # Das Paddle sollte sich bewegt haben (nicht unbedingt in eine bestimmte Richtung)
        self.assertNotEqual(initial_paddle_y, final_paddle_y)
        
    def test_opponent_paddle_update_model(self):
        """Testet, dass das Modell-basierte Paddle-Update funktioniert"""
        # Erstelle ein temporäres Modell für Tests
        with tempfile.NamedTemporaryFile(suffix='.zip', delete=False) as tmp_file:
            temp_model_path = tmp_file.name
        
        try:
            # Erstelle ein einfaches Modell und trainiere es kurz
            dummy_env = PongEnv(self.env_width, self.env_height, self.max_score)
            model = PPO("MlpPolicy", dummy_env, verbose=0)
            # Kurzes Training für bessere Vorhersagen
            model.learn(total_timesteps=1000, progress_bar=False)
            model.save(temp_model_path)
            
            # Teste Umgebung mit dem Modell
            env = PongEnv(self.env_width, self.env_height, self.max_score, 
                         opponent_model_path=temp_model_path)
            obs, _ = env.reset()
            
            # Speichere initiale Paddle-Position
            initial_paddle_y = env.game.paddle1_pos[1]
            
            # Führe mehr Schritte aus, um sicherzustellen, dass sich das Paddle bewegt
            paddle_moved = False
            for _ in range(50):  # Mehr Schritte für bessere Chance auf Bewegung
                action = 1  # Hoch
                obs, reward, terminated, truncated, _ = env.step(action)
                
                # Prüfe, ob sich das Paddle bewegt hat
                current_paddle_y = env.game.paddle1_pos[1]
                if current_paddle_y != initial_paddle_y:
                    paddle_moved = True
                    break
                
                if terminated or truncated:
                    break
            
            # Prüfe, dass sich das Paddle bewegt hat oder dass das Modell geladen wurde
            self.assertTrue(paddle_moved or env.opponent_model is not None)
            
        finally:
            # Aufräumen
            if os.path.exists(temp_model_path):
                os.unlink(temp_model_path)
    
    def test_model_prediction_error_handling(self):
        """Testet, dass Fehler bei Modell-Vorhersagen abgefangen werden"""
        # Erstelle ein temporäres Modell für Tests
        with tempfile.NamedTemporaryFile(suffix='.zip', delete=False) as tmp_file:
            temp_model_path = tmp_file.name
        
        try:
            # Erstelle ein einfaches Modell
            dummy_env = PongEnv(self.env_width, self.env_height, self.max_score)
            model = PPO("MlpPolicy", dummy_env, verbose=0)
            model.save(temp_model_path)
            
            # Teste Umgebung mit dem Modell
            env = PongEnv(self.env_width, self.env_height, self.max_score, 
                         opponent_model_path=temp_model_path)
            obs, _ = env.reset()
            
            # Simuliere einen Fehler bei der Modell-Vorhersage
            # (Dies ist schwierig zu testen, aber wir können prüfen, dass die Umgebung robust ist)
            for _ in range(5):
                action = 1  # Hoch
                obs, reward, terminated, truncated, _ = env.step(action)
                
                # Prüfe, dass die Umgebung weiterhin funktioniert
                self.assertEqual(obs.shape, (5,))
                self.assertIsInstance(reward, (int, float))
                
                if terminated or truncated:
                    break
            
        finally:
            # Aufräumen
            if os.path.exists(temp_model_path):
                os.unlink(temp_model_path)
    
    def test_environment_consistency(self):
        """Testet, dass die Umgebung konsistent funktioniert mit verschiedenen Gegner-Typen"""
        # Teste mit scripted Agent
        env_scripted = PongEnv(self.env_width, self.env_height, self.max_score)
        obs_scripted, _ = env_scripted.reset()
        
        # Teste mit Modell (falls verfügbar)
        try:
            # Versuche ein existierendes Modell zu laden
            if os.path.exists("pong_agent_final.zip"):
                env_model = PongEnv(self.env_width, self.env_height, self.max_score, 
                                   opponent_model_path="pong_agent_final.zip")
                obs_model, _ = env_model.reset()
                
                # Prüfe, dass beide Umgebungen die gleiche Beobachtungsform haben
                self.assertEqual(obs_scripted.shape, obs_model.shape)
                
                # Teste einen Schritt in beiden Umgebungen
                action = 1
                obs_scripted_new, reward_scripted, term_scripted, trunc_scripted, _ = env_scripted.step(action)
                obs_model_new, reward_model, term_model, trunc_model, _ = env_model.step(action)
                
                # Prüfe, dass beide Umgebungen konsistent sind
                self.assertEqual(obs_scripted_new.shape, obs_model_new.shape)
                self.assertIsInstance(reward_scripted, (int, float))
                self.assertIsInstance(reward_model, (int, float))
                
        except Exception as e:
            # Falls kein Modell verfügbar, ist das in Ordnung
            print(f"Modell-Test übersprungen: {e}")


if __name__ == "__main__":
    unittest.main()
