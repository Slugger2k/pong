#!/usr/bin/env python3
"""
Unit-Tests für die Reward-Funktion des Pong RL-Agents
"""

import unittest
import numpy as np
import sys
import os

# Füge das Projektverzeichnis zum Python-Pfad hinzu
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pong_env import PongEnv
from game_logic import PongGame


class TestRewardFunction(unittest.TestCase):
    """Test-Klasse für die Reward-Funktion"""
    
    def setUp(self):
        """Setup für jeden Test"""
        self.env = PongEnv(width=600, height=400, max_score=1)
        self.env.reset()
    
    def test_initial_reward(self):
        """Testet den initialen Reward"""
        obs, _ = self.env.reset()
        # Initial sollte kein besonderer Reward vorhanden sein
        # Nur der kleine negative Reward pro Zeitschritt
        reward = self.env._calculate_reward()
        self.assertAlmostEqual(reward, -0.01, places=2)
    
    def test_paddle_hit_reward(self):
        """Testet Reward für Paddle-Treffer"""
        # Teste mit Ball weit weg vom Paddle (kein Treffer)
        self.env.game.ball_pos = [300, 200]  # Ball weit weg vom Paddle
        self.env.game.paddle2_pos = [580, 200]  # Paddle auf rechter Seite
        self.env.previous_paddle_hit = False
        
        reward_no_hit = self.env._calculate_reward()
        
        # Teste mit Ball nahe am Paddle (möglicher Treffer)
        self.env.game.ball_pos = [570, 200]  # Ball nahe am rechten Paddle
        self.env.previous_paddle_hit = False
        
        reward_with_hit = self.env._calculate_reward()
        
        # Der Reward sollte konsistent sein (nur kleine Unterschiede durch Ball-Nähe)
        self.assertIsInstance(reward_no_hit, (int, float))
        self.assertIsInstance(reward_with_hit, (int, float))
        
        # Beide Rewards sollten im erwarteten Bereich liegen
        self.assertGreater(reward_no_hit, -1.0)  # Nicht zu negativ
        self.assertGreater(reward_with_hit, -1.0)  # Nicht zu negativ
    
    def test_win_reward(self):
        """Testet Reward für Sieg"""
        # Simuliere Sieg
        self.env.game.r_score = 1
        self.env.previous_score = 0
        
        reward = self.env._calculate_reward()
        
        # Reward sollte stark positiv sein
        self.assertGreater(reward, 9.0)
    
    def test_loss_reward(self):
        """Testet Reward für Niederlage"""
        # Simuliere Niederlage
        self.env.game.l_score = 1
        self.env.previous_score = 0
        
        reward = self.env._calculate_reward()
        
        # Reward sollte negativ sein
        self.assertLess(reward, -4.0)
    
    def test_ball_proximity_reward(self):
        """Testet Reward für Ball-Nähe"""
        # Ball bewegt sich nach rechts
        self.env.game.ball_vel = [5, 0]
        self.env.game.ball_pos = [400, 200]  # Ball in rechter Hälfte
        self.env.game.paddle2_pos = [580, 200]  # Paddle auf gleicher Höhe
        
        reward = self.env._calculate_reward()
        
        # Reward sollte höher sein als nur der negative Zeitschritt-Reward
        self.assertGreater(reward, -0.01)
    
    def test_no_proximity_reward_when_ball_moving_left(self):
        """Testet dass kein Nähe-Reward gegeben wird, wenn Ball sich nach links bewegt"""
        # Ball bewegt sich nach links
        self.env.game.ball_vel = [-5, 0]
        self.env.game.ball_pos = [400, 200]
        self.env.game.paddle2_pos = [580, 200]
        
        reward = self.env._calculate_reward()
        
        # Reward sollte nur der negative Zeitschritt-Reward sein
        self.assertAlmostEqual(reward, -0.01, places=2)
    
    def test_hit_quality_calculation(self):
        """Testet die Berechnung der Trefferqualität"""
        # Zentrum-Treffer
        self.env.game.ball_pos = [570, 200]
        self.env.game.paddle2_pos = [580, 200]
        quality_center = self.env._calculate_hit_quality()
        
        # Rand-Treffer
        self.env.game.ball_pos = [570, 160]  # Oberer Rand
        self.env.game.paddle2_pos = [580, 200]
        quality_edge = self.env._calculate_hit_quality()
        
        # Zentrum-Treffer sollte höhere Qualität haben
        self.assertGreater(quality_center, quality_edge)
        self.assertGreater(quality_center, 0)
        self.assertLess(quality_center, 0.4)  # Maximal 0.3 + Toleranz
    
    def test_reward_consistency(self):
        """Testet die Konsistenz der Reward-Berechnung"""
        # Führe mehrere Schritte aus und prüfe Konsistenz
        rewards = []
        for _ in range(10):
            action = 0  # Keine Aktion
            obs, reward, terminated, truncated, _ = self.env.step(action)
            rewards.append(reward)
        
        # Rewards sollten konsistent sein (nicht zu stark schwanken)
        reward_std = np.std(rewards)
        self.assertLess(reward_std, 1.0)  # Standardabweichung sollte nicht zu hoch sein
    
    def test_episode_termination(self):
        """Testet Episode-Beendigung"""
        # Simuliere Sieg
        self.env.game.r_score = 1
        
        terminated = self.env._is_terminated()
        self.assertTrue(terminated)
        
        # Reset und simuliere Niederlage
        self.env.reset()
        self.env.game.l_score = 1
        
        terminated = self.env._is_terminated()
        self.assertTrue(terminated)


if __name__ == "__main__":
    # Führe Tests aus
    unittest.main(verbosity=2)
