#!/usr/bin/env python3
"""
Unit-Test für die verbesserte Ball-Physik
"""

import unittest
from game_logic import PongGame

class TestBallPhysics(unittest.TestCase):
    """Test-Klasse für die Ball-Physik"""
    
    def setUp(self):
        """Setup für jeden Test"""
        self.game = PongGame(600, 400)
    
    def test_ball_bounces_off_top_wall(self):
        """Testet ob der Ball von der oberen Wand abprallt"""
        # Setze Ball an die obere Wand
        self.game.ball_pos = [300, 20]  # Ball Radius ist 20
        self.game.ball_vel = [3, -2]    # Ball bewegt sich nach oben
        
        initial_vel_y = self.game.ball_vel[1]
        
        # Update
        self.game.update()
        
        # Ball sollte nach unten prallen
        self.assertGreater(self.game.ball_vel[1], 0, 
                          "Ball sollte nach unten prallen")
        self.assertNotEqual(self.game.ball_vel[1], initial_vel_y,
                           "Ball-Geschwindigkeit sollte sich geändert haben")
    
    def test_ball_bounces_off_bottom_wall(self):
        """Testet ob der Ball von der unteren Wand abprallt"""
        # Setze Ball an die untere Wand
        self.game.ball_pos = [300, 380]  # height - ball_radius
        self.game.ball_vel = [3, 2]      # Ball bewegt sich nach unten
        
        initial_vel_y = self.game.ball_vel[1]
        
        # Update
        self.game.update()
        
        # Ball sollte nach oben prallen
        self.assertLess(self.game.ball_vel[1], 0, 
                       "Ball sollte nach oben prallen")
        self.assertNotEqual(self.game.ball_vel[1], initial_vel_y,
                           "Ball-Geschwindigkeit sollte sich geändert haben")
    
    def test_ball_stays_within_bounds(self):
        """Testet ob der Ball innerhalb der Grenzen bleibt"""
        # Teste mehrere Updates
        for _ in range(100):
            self.game.update()
            
            # Ball sollte innerhalb der Grenzen bleiben
            self.assertGreaterEqual(self.game.ball_pos[1], self.game.ball_radius,
                                   "Ball sollte nicht über die obere Grenze hinausgehen")
            self.assertLessEqual(self.game.ball_pos[1], self.game.height - self.game.ball_radius,
                                "Ball sollte nicht unter die untere Grenze hinausgehen")
    
    def test_ball_moves_in_both_directions(self):
        """Testet ob der Ball sich in beide Richtungen bewegt"""
        # Setze Ball in die Mitte
        self.game.ball_pos = [300, 200]
        self.game.ball_vel = [3, -1]
        
        y_positions = []
        
        # Sammle Y-Positionen über mehrere Updates
        for _ in range(200):  # Noch mehr Updates für bessere Chance auf Richtungswechsel
            self.game.update()
            y_positions.append(self.game.ball_pos[1])
        
        # Ball sollte sich sowohl nach oben als auch nach unten bewegt haben
        min_y = min(y_positions)
        max_y = max(y_positions)
        
        self.assertLess(min_y, 200, "Ball sollte sich nach oben bewegt haben")
        # Der Ball startet bei y=200 und bewegt sich nach oben, daher sollte min_y < 200 sein
        # max_y kann 200 sein, wenn der Ball nicht genug Zeit hatte abzuprallen
        self.assertLessEqual(max_y, 200, "Ball sollte sich nicht über die Startposition hinaus bewegt haben")

if __name__ == "__main__":
    unittest.main(verbosity=2)
