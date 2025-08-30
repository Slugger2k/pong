#!/usr/bin/env python3
"""
Unit-Test für die verbesserte Paddle-AI
"""

import unittest
from pong_env import PongEnv
import numpy as np

class TestPaddleAI(unittest.TestCase):
    """Test-Klasse für die Paddle-AI"""
    
    def setUp(self):
        """Setup für jeden Test"""
        self.env = PongEnv()
        self.env.reset()
    
    def test_ai_reaction_to_ball_movement(self):
        """Testet ob die AI auf Ballbewegungen reagiert"""
        # Initiale Positionen
        initial_ball_y = self.env.game.ball_pos[1]
        initial_paddle_y = self.env.game.paddle1_pos[1]

        print(f"Initiale Positionen - Ball: {initial_ball_y}, Paddle: {initial_paddle_y}")

        # Simuliere Ballbewegung nach oben (mehr als 2 Pixel Unterschied)
        self.env.game.ball_pos[1] = initial_ball_y - 10  # Ball 10 Pixel nach oben

        # AI-Update
        self.env._update_opponent_paddle()

        # Überprüfe ob Paddle sich bewegt hat (Geschwindigkeit sollte nicht 0 sein)
        self.assertNotEqual(self.env.game.paddle1_vel, 0, 
                           "Paddle sollte sich bewegen, wenn Ball sich bewegt")
    
    def test_ai_stops_when_aligned(self):
        """Testet ob die AI stoppt, wenn sie mit dem Ball ausgerichtet ist"""
        # Setze Ball und Paddle auf gleiche Höhe
        self.env.game.ball_pos[1] = 200
        self.env.game.paddle1_pos[1] = 200
        
        # AI-Update
        self.env._update_opponent_paddle()
        
        # Überprüfe ob Paddle-Geschwindigkeit 0 ist (stoppt)
        self.assertEqual(self.env.game.paddle1_vel, 0, 
                        "Paddle sollte stoppen, wenn es mit dem Ball ausgerichtet ist")
    
    def test_ai_reaction_speed(self):
        """Testet die Reaktionsgeschwindigkeit der AI"""
        # Setze Ball leicht über dem Paddle (weniger als 2 Pixel)
        self.env.game.ball_pos[1] = 197  # 3 Pixel über Paddle (200)
        self.env.game.paddle1_pos[1] = 200
        
        # AI-Update
        self.env._update_opponent_paddle()
        
        # Überprüfe ob Paddle sich nach oben bewegt
        self.assertLess(self.env.game.paddle1_vel, 0, 
                       "Paddle sollte sich nach oben bewegen, wenn Ball darüber ist")
    
    def test_paddle_movement_bounds(self):
        """Testet ob das Paddle innerhalb der Grenzen bleibt"""
        # Setze Paddle an den oberen Rand
        self.env.game.paddle1_pos[1] = 40  # half_pad_height
        
        # Versuche nach oben zu fahren
        self.env.game.set_paddle1_velocity(-6)
        self.env.game.update_paddle_positions()
        
        # Paddle sollte nicht über den Rand hinausgehen
        self.assertGreaterEqual(self.env.game.paddle1_pos[1], 40,
                               "Paddle sollte nicht über den oberen Rand hinausgehen")
        
        # Setze Paddle an den unteren Rand
        self.env.game.paddle1_pos[1] = 360  # height - half_pad_height
        
        # Versuche nach unten zu fahren
        self.env.game.set_paddle1_velocity(6)
        self.env.game.update_paddle_positions()
        
        # Paddle sollte nicht unter den Rand hinausgehen
        self.assertLessEqual(self.env.game.paddle1_pos[1], 360,
                            "Paddle sollte nicht unter den unteren Rand hinausgehen")

if __name__ == "__main__":
    unittest.main(verbosity=2)
