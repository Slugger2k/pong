#!/usr/bin/env python3
"""
Vereinfachte Unit Tests für die Pong Game Logic
"""

import unittest
from game_logic import PongGame


class TestPongGameSimple(unittest.TestCase):
    """Vereinfachte Test-Klasse für die PongGame-Klasse"""
    
    def setUp(self):
        """Setup für jeden Test"""
        self.game = PongGame(600, 400)
    
    def test_initialization(self):
        """Test der Spielinitialisierung"""
        self.assertEqual(self.game.width, 600)
        self.assertEqual(self.game.height, 400)
        self.assertEqual(self.game.l_score, 0)
        self.assertEqual(self.game.r_score, 0)
        self.assertEqual(self.game.paddle1_vel, 0)
        self.assertEqual(self.game.paddle2_vel, 0)
        
        # Ball sollte in der Mitte sein
        self.assertEqual(self.game.ball_pos[0], 300)
        self.assertEqual(self.game.ball_pos[1], 200)
        
        # Paddles sollten an den Seiten sein
        self.assertEqual(self.game.paddle1_pos[0], 3)
        self.assertEqual(self.game.paddle2_pos[0], 597)
        self.assertEqual(self.game.paddle1_pos[1], 200)
        self.assertEqual(self.game.paddle2_pos[1], 200)
    
    def test_ball_init(self):
        """Test der Ball-Initialisierung"""
        # Test mit right=True
        self.game.ball_init(True)
        self.assertEqual(self.game.ball_pos[0], 300)
        self.assertEqual(self.game.ball_pos[1], 200)
        self.assertGreater(self.game.ball_vel[0], 0)
        
        # Test mit right=False
        self.game.ball_init(False)
        self.assertEqual(self.game.ball_pos[0], 300)
        self.assertEqual(self.game.ball_pos[1], 200)
        self.assertLess(self.game.ball_vel[0], 0)
    
    def test_paddle_velocity_setting(self):
        """Test des Setzens der Paddle-Geschwindigkeiten"""
        self.game.set_paddle1_velocity(5)
        self.assertEqual(self.game.paddle1_vel, 5)
        
        self.game.set_paddle2_velocity(-3)
        self.assertEqual(self.game.paddle2_vel, -3)
        
        self.game.set_paddle1_velocity(0)
        self.assertEqual(self.game.paddle1_vel, 0)
    
    def test_ball_movement(self):
        """Test der Ball-Bewegung"""
        initial_pos = self.game.ball_pos.copy()
        
        # Ball bewegen
        self.game.update_ball_position()
        
        # Position sollte sich geändert haben
        self.assertNotEqual(self.game.ball_pos, initial_pos)
    
    def test_get_game_state(self):
        """Test der get_game_state Methode"""
        state = self.game.get_game_state()
        
        self.assertIn('ball_pos', state)
        self.assertIn('paddle1_pos', state)
        self.assertIn('paddle2_pos', state)
        self.assertIn('l_score', state)
        self.assertIn('r_score', state)
        
        # Werte sollten kopiert sein, nicht Referenzen
        self.assertIsNot(state['ball_pos'], self.game.ball_pos)
        self.assertIsNot(state['paddle1_pos'], self.game.paddle1_pos)
        self.assertIsNot(state['paddle2_pos'], self.game.paddle2_pos)
    
    def test_complete_update_cycle(self):
        """Test eines kompletten Update-Zyklus"""
        initial_ball_pos = self.game.ball_pos.copy()
        
        # Kompletten Update durchführen
        self.game.update()
        
        # Ball-Position sollte sich geändert haben
        self.assertNotEqual(self.game.ball_pos, initial_ball_pos)


if __name__ == '__main__':
    unittest.main()
