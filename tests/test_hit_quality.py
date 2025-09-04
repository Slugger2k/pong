#!/usr/bin/env python3
"""
Unit-Tests für die Hit-Quality-Funktion
"""

import unittest
import numpy as np
import sys
import os

# Füge das Hauptverzeichnis zum Python-Pfad hinzu
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pong_env import PongEnv


class TestHitQuality(unittest.TestCase):
    """Test-Klasse für die Hit-Quality-Funktion"""
    
    def setUp(self):
        """Setup für jeden Test"""
        self.env = PongEnv(width=600, height=400)
        self.env.reset()
    
    def test_center_hit_quality(self):
        """Testet höchste Qualität bei Zentrum-Treffer"""
        # Ball trifft genau im Zentrum des Paddles
        self.env.game.ball_pos = [570, 200]  # Ball nah am Paddle
        self.env.game.paddle2_pos = [580, 200]  # Paddle-Zentrum bei y=200
        
        hit_quality = self.env._calculate_hit_quality()
        
        # Zentrum-Treffer sollte maximale Qualität haben (0.3)
        self.assertAlmostEqual(hit_quality, 0.3, places=2)
    
    def test_edge_hit_quality(self):
        """Testet niedrige Qualität bei Rand-Treffer"""
        # Ball trifft am oberen Rand des Paddles
        self.env.game.ball_pos = [570, 160]  # Ball nah am oberen Rand
        self.env.game.paddle2_pos = [580, 200]  # Paddle-Zentrum bei y=200
        
        edge_quality = self.env._calculate_hit_quality()
        
        # Rand-Treffer sollte deutlich niedrigere Qualität haben
        self.assertLess(edge_quality, 0.1)
    
    def test_quality_gradient(self):
        """Testet Qualitätsgradient von Rand zu Zentrum"""
        self.env.game.paddle2_pos = [580, 200]  # Paddle-Zentrum bei y=200
        
        # Teste verschiedene Trefferpositionen
        positions = [
            (160, "oberer Rand"),
            (180, "obere Hälfte"),
            (200, "Zentrum"),
            (220, "untere Hälfte"),
            (240, "unterer Rand")
        ]
        
        qualities = []
        for ball_y, position_name in positions:
            self.env.game.ball_pos = [570, ball_y]
            quality = self.env._calculate_hit_quality()
            qualities.append(quality)
            print(f"{position_name}: {quality:.3f}")
        
        # Zentrum sollte höchste Qualität haben
        center_quality = qualities[2]  # Zentrum
        self.assertGreater(center_quality, qualities[0])  # > oberer Rand
        self.assertGreater(center_quality, qualities[1])  # > obere Hälfte
        self.assertGreater(center_quality, qualities[3])  # > untere Hälfte
        self.assertGreater(center_quality, qualities[4])  # > unterer Rand
        
        # Qualität sollte symmetrisch abnehmen
        self.assertAlmostEqual(qualities[0], qualities[4], places=3)  # Oberer = unterer Rand
        self.assertAlmostEqual(qualities[1], qualities[3], places=3)  # Obere = untere Hälfte
    
    def test_hit_quality_in_reward(self):
        """Testet dass Hit-Quality in den Gesamt-Reward einfließt"""
        # Simuliere Paddle-Treffer im Zentrum
        self.env.game.ball_pos = [570, 200]  # Ball im Zentrum
        self.env.game.paddle2_pos = [580, 200]  # Paddle-Zentrum
        self.env.previous_paddle_hit = False
        
        reward_center = self.env._calculate_reward()
        
        # Simuliere Paddle-Treffer am Rand
        self.env.game.ball_pos = [570, 160]  # Ball am Rand
        self.env.previous_paddle_hit = False
        
        reward_edge = self.env._calculate_reward()
        
        # Zentrum-Treffer sollte höheren Reward haben
        self.assertGreater(reward_center, reward_edge)
        
        # Differenz sollte etwa der Hit-Quality-Differenz entsprechen
        expected_diff = 0.3 - self.env._calculate_hit_quality()  # ~0.3 - ~0.01
        actual_diff = reward_center - reward_edge
        self.assertGreater(actual_diff, 0.2)  # Mindestens 0.2 Unterschied
    
    def test_quality_bounds(self):
        """Testet dass Qualität innerhalb gültiger Grenzen liegt"""
        self.env.game.paddle2_pos = [580, 200]
        
        # Teste extreme Positionen
        for ball_y in [100, 150, 200, 250, 300]:
            self.env.game.ball_pos = [570, ball_y]
            quality = self.env._calculate_hit_quality()
            
            # Qualität sollte zwischen 0 und 0.3 liegen
            self.assertGreaterEqual(quality, 0.0)
            self.assertLessEqual(quality, 0.3)
    
    def test_relative_position_calculation(self):
        """Testet die Berechnung der relativen Trefferposition"""
        self.env.game.paddle2_pos = [580, 200]  # Paddle-Zentrum bei y=200
        
        # Paddle-Höhe ist 80, also von y=160 bis y=240
        
        # Teste oberen Rand (y=160)
        self.env.game.ball_pos = [570, 160]
        quality_upper = self.env._calculate_hit_quality()
        
        # Teste unteren Rand (y=240)
        self.env.game.ball_pos = [570, 240]
        quality_lower = self.env._calculate_hit_quality()
        
        # Beide Ränder sollten gleiche Qualität haben
        self.assertAlmostEqual(quality_upper, quality_lower, places=3)
        
        # Beide sollten deutlich niedriger sein als Zentrum
        self.env.game.ball_pos = [570, 200]
        quality_center = self.env._calculate_hit_quality()
        self.assertGreater(quality_center, quality_upper)


if __name__ == '__main__':
    unittest.main()
