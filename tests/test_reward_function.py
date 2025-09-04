#!/usr/bin/env python3
"""
Unit-Tests für die verbesserte Reward-Funktion
"""

import unittest
import numpy as np
import sys
import os

# Füge das Hauptverzeichnis zum Python-Pfad hinzu
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pong_env import PongEnv
from game_logic import PongGame


class TestRewardFunction(unittest.TestCase):
    """Test-Klasse für die verbesserte Reward-Funktion"""
    
    def setUp(self):
        """Setup für jeden Test"""
        self.env = PongEnv(width=600, height=400)
        self.env.reset()
    
    def test_paddle_hit_reward(self):
        """Testet Reward für Paddle-Treffer"""
        # Simuliere Ball-Paddle-Kollision
        self.env.game.ball_pos = [570, 200]  # Ball nah am rechten Paddle
        self.env.game.paddle2_pos = [580, 200]  # Paddle auf gleicher Höhe
        self.env.previous_paddle_hit = False
        
        reward = self.env._calculate_reward()
        self.assertGreater(reward, 0.4)  # Sollte Paddle-Hit-Reward enthalten
    
    def test_ball_proximity_reward(self):
        """Testet verbesserte Ball-Nähe-Bewertung"""
        # Ball bewegt sich nach rechts und ist nah am Paddle
        self.env.game.ball_pos = [500, 200]
        self.env.game.ball_vel = [5, 0]  # Ball bewegt sich nach rechts
        self.env.game.paddle2_pos = [580, 200]  # Paddle auf gleicher Höhe
        
        reward = self.env._calculate_reward()
        self.assertGreater(reward, 0)  # Sollte Proximity-Reward enthalten
    
    def test_no_proximity_reward_when_ball_moving_away(self):
        """Testet dass kein Proximity-Reward gegeben wird wenn Ball sich entfernt"""
        # Ball bewegt sich nach links (weg vom Paddle)
        self.env.game.ball_pos = [500, 200]
        self.env.game.ball_vel = [-5, 0]  # Ball bewegt sich nach links
        self.env.game.paddle2_pos = [580, 200]
        
        reward_moving_away = self.env._calculate_reward()
        
        # Vergleich mit Ball der sich nähert
        self.env.game.ball_vel = [5, 0]  # Ball bewegt sich nach rechts
        reward_moving_towards = self.env._calculate_reward()
        
        # Ball der sich entfernt sollte niedrigeren Reward haben
        self.assertLess(reward_moving_away, reward_moving_towards)
    
    def test_continuous_proximity_reward(self):
        """Testet kontinuierliche Proximity-Bewertung"""
        # Teste verschiedene Distanzen
        self.env.game.ball_vel = [5, 0]  # Ball bewegt sich nach rechts
        self.env.game.ball_pos = [500, 200]
        
        # Sehr nahe Distanz
        self.env.game.paddle2_pos = [580, 200]  # Distanz = 0
        reward_close = self.env._calculate_reward()
        
        # Mittlere Distanz
        self.env.game.paddle2_pos = [580, 230]  # Distanz = 30
        reward_medium = self.env._calculate_reward()
        
        # Größere Distanz
        self.env.game.paddle2_pos = [580, 250]  # Distanz = 50
        reward_far = self.env._calculate_reward()
        
        # Kontinuierliche Abnahme sollte erkennbar sein
        self.assertGreater(reward_close, reward_medium)
        self.assertGreater(reward_medium, reward_far)
    
    def test_strategic_center_positioning(self):
        """Testet Belohnung für zentrale Positionierung"""
        # Paddle in der Mitte
        self.env.game.paddle2_pos = [580, 200]  # Zentrum bei height=400
        reward_center = self.env._calculate_reward()
        
        # Paddle am Rand
        self.env.game.paddle2_pos = [580, 50]  # Am oberen Rand
        reward_edge = self.env._calculate_reward()
        
        # Zentrale Position sollte höhere Belohnung haben
        self.assertGreater(reward_center, reward_edge)
    
    def test_edge_position_penalty(self):
        """Testet Strafe für Rand-Positionierung"""
        # Paddle am oberen Rand
        self.env.game.paddle2_pos = [580, 20]  # Sehr nah am oberen Rand
        reward_edge = self.env._calculate_reward()
        
        # Paddle in der Mitte
        self.env.game.paddle2_pos = [580, 200]  # Zentrum
        reward_center = self.env._calculate_reward()
        
        # Rand-Position sollte niedrigere Belohnung haben
        self.assertLess(reward_edge, reward_center)
    
    def test_ball_speed_reward(self):
        """Testet Belohnung für schnelles Spiel"""
        # Langsamer Ball
        self.env.game.ball_vel = [3, 2]  # Geschwindigkeit ~3.6
        reward_slow = self.env._calculate_reward()
        
        # Schneller Ball
        self.env.game.ball_vel = [8, 6]  # Geschwindigkeit ~10
        reward_fast = self.env._calculate_reward()
        
        # Schneller Ball sollte höhere Belohnung haben
        self.assertGreater(reward_fast, reward_slow)
    
    def test_score_rewards(self):
        """Testet Rewards für Punktgewinn/Verlust"""
        # Setze alle anderen Faktoren auf neutral
        self.env.game.ball_pos = [100, 200]  # Ball weit weg
        self.env.game.ball_vel = [-5, 0]  # Ball bewegt sich weg
        self.env.game.paddle2_pos = [580, 200]  # Paddle in der Mitte
        
        # Kein Punktgewinn
        self.env.previous_score = 0
        self.env.game.l_score = 0
        self.env.game.r_score = 0
        reward_no_score = self.env._calculate_reward()
        
        # Punktgewinn für RL-Agent
        self.env.game.r_score = 1
        reward_win = self.env._calculate_reward()
        
        # Reset für Loss-Test
        self.env.previous_score = 0
        self.env.game.l_score = 0
        self.env.game.r_score = 0
        self.env._calculate_reward()  # Reset previous_score
        
        # Punktgewinn für Gegner
        self.env.game.l_score = 1
        reward_loss = self.env._calculate_reward()
        
        # Win sollte höchste Belohnung haben, Loss niedrigste
        self.assertGreater(reward_win, reward_no_score)
        self.assertLess(reward_loss, reward_no_score)
        
        # Verifiziere dass Win-Reward und Loss-Reward korrekt sind
        self.assertEqual(reward_win - reward_no_score, 1.0)  # Win-Reward sollte +1.0 sein
        self.assertEqual(reward_no_score - reward_loss, 1.0)  # Loss-Reward sollte -1.0 sein
    
    def test_time_penalty(self):
        """Testet dass Zeitstrafe in jedem Schritt angewendet wird"""
        # Teste dass Zeitstrafe angewendet wird
        reward = self.env._calculate_reward()
        
        # Berechne Reward ohne Zeitstrafe für Vergleich
        self.env.game.ball_pos = [100, 100]  # Ball weit weg
        self.env.game.ball_vel = [-5, 0]  # Ball bewegt sich weg
        self.env.game.paddle2_pos = [580, 50]  # Paddle am Rand (Strafe)
        
        reward_with_penalties = self.env._calculate_reward()
        
        # Reward sollte niedriger sein als ohne Strafen
        # (Zeitstrafe ist -0.001, Randstrafe ist -0.001)
        self.assertLess(reward_with_penalties, reward)


if __name__ == '__main__':
    unittest.main()
