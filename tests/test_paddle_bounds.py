#!/usr/bin/env python3
"""
Unit-Test für die verbesserte Paddle-Randbehandlung
"""

import unittest
from game_logic import PongGame

class TestPaddleBounds(unittest.TestCase):
    """Test-Klasse für die Paddle-Randbehandlung"""
    
    def setUp(self):
        """Setup für jeden Test"""
        self.game = PongGame(600, 400)
    
    def test_paddle_stops_at_upper_bound(self):
        """Testet ob das Paddle am oberen Rand stoppt"""
        # Setze Paddle an den oberen Rand
        self.game.paddle1_pos[1] = 40  # half_pad_height
        
        # Versuche nach oben zu fahren
        self.game.set_paddle1_velocity(-6)
        self.game.update_paddle_positions()
        
        # Paddle sollte am Rand bleiben
        self.assertEqual(self.game.paddle1_pos[1], 40,
                        "Paddle sollte am oberen Rand bleiben")
    
    def test_paddle_stops_at_lower_bound(self):
        """Testet ob das Paddle am unteren Rand stoppt"""
        # Setze Paddle an den unteren Rand
        self.game.paddle1_pos[1] = 360  # height - half_pad_height
        
        # Versuche nach unten zu fahren
        self.game.set_paddle1_velocity(6)
        self.game.update_paddle_positions()
        
        # Paddle sollte am Rand bleiben
        self.assertEqual(self.game.paddle1_pos[1], 360,
                        "Paddle sollte am unteren Rand bleiben")
    
    def test_paddle_can_move_away_from_bounds(self):
        """Testet ob das Paddle sich von den Rändern wegbewegen kann"""
        # Setze Paddle an den oberen Rand
        self.game.paddle1_pos[1] = 40
        
        # Versuche nach unten zu fahren
        self.game.set_paddle1_velocity(6)
        self.game.update_paddle_positions()
        
        # Paddle sollte sich nach unten bewegen
        self.assertEqual(self.game.paddle1_pos[1], 46,
                        "Paddle sollte sich nach unten bewegen können")
        
        # Setze Paddle an den unteren Rand
        self.game.paddle1_pos[1] = 360
        
        # Versuche nach oben zu fahren
        self.game.set_paddle1_velocity(-6)
        self.game.update_paddle_positions()
        
        # Paddle sollte sich nach oben bewegen
        self.assertEqual(self.game.paddle1_pos[1], 354,
                        "Paddle sollte sich nach oben bewegen können")
    
    def test_paddle_movement_in_middle(self):
        """Testet ob das Paddle sich in der Mitte frei bewegen kann"""
        # Setze Paddle in die Mitte
        self.game.paddle1_pos[1] = 200
        
        # Teste Bewegung nach oben
        self.game.set_paddle1_velocity(-6)
        self.game.update_paddle_positions()
        self.assertEqual(self.game.paddle1_pos[1], 194,
                        "Paddle sollte sich nach oben bewegen")
        
        # Teste Bewegung nach unten
        self.game.set_paddle1_velocity(6)
        self.game.update_paddle_positions()
        self.assertEqual(self.game.paddle1_pos[1], 200,
                        "Paddle sollte sich nach unten bewegen")
    
    def test_paddle_never_goes_out_of_bounds(self):
        """Testet ob das Paddle niemals außerhalb der Grenzen geht"""
        # Teste verschiedene Positionen und Geschwindigkeiten
        test_cases = [
            (40, -6),   # Am oberen Rand, nach oben
            (360, 6),   # Am unteren Rand, nach unten
            (200, -6),  # In der Mitte, nach oben
            (200, 6),   # In der Mitte, nach unten
        ]
        
        for start_pos, velocity in test_cases:
            self.game.paddle1_pos[1] = start_pos
            self.game.set_paddle1_velocity(velocity)
            self.game.update_paddle_positions()
            
            # Paddle sollte innerhalb der Grenzen bleiben
            self.assertGreaterEqual(self.game.paddle1_pos[1], 40,
                                   f"Paddle sollte nicht über den oberen Rand hinausgehen (Start: {start_pos}, Vel: {velocity})")
            self.assertLessEqual(self.game.paddle1_pos[1], 360,
                                f"Paddle sollte nicht unter den unteren Rand hinausgehen (Start: {start_pos}, Vel: {velocity})")

if __name__ == "__main__":
    unittest.main(verbosity=2)
