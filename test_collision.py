#!/usr/bin/env python3
"""
Unit-Tests für die Kollisionserkennung im Pong-Spiel
"""

import unittest
import sys
import os

# Füge das aktuelle Verzeichnis zum Python-Pfad hinzu
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from game_logic import PongGame


class TestPongCollision(unittest.TestCase):
    """Test-Klasse für die Kollisionserkennung"""
    
    def setUp(self):
        """Setzt die Test-Umgebung auf"""
        self.game = PongGame(width=600, height=400)
    
    def test_no_false_collision_when_ball_far_from_paddle(self):
        """Testet, dass keine Kollision erkannt wird, wenn der Ball weit vom Paddle entfernt ist"""
        # Ball weit weg von Paddle 2 setzen
        self.game.ball_pos = [300, 200]  # Mitte des Spielfelds
        self.game.ball_vel = [5, 0]  # Ball bewegt sich nach rechts
        self.game.paddle2_pos = [580, 200]  # Paddle 2 rechts
        
        # Ursprüngliche Ball-Geschwindigkeit speichern
        original_ball_vel_x = self.game.ball_vel[0]
        
        # Kollisionsprüfung durchführen
        self.game.check_collisions()
        
        # Ball sollte nicht abgeprallt sein (Geschwindigkeit unverändert)
        self.assertEqual(self.game.ball_vel[0], original_ball_vel_x)
    
    def test_collision_detection_when_ball_hits_paddle(self):
        """Testet, dass eine Kollision erkannt wird, wenn der Ball das Paddle trifft"""
        # Ball direkt vor Paddle 2 setzen
        self.game.ball_pos = [570, 200]  # Ball vor Paddle 2
        self.game.ball_vel = [5, 0]  # Ball bewegt sich nach rechts
        self.game.paddle2_pos = [580, 200]  # Paddle 2 rechts
        
        # Ursprüngliche Ball-Geschwindigkeit speichern
        original_ball_vel_x = self.game.ball_vel[0]
        
        # Kollisionsprüfung durchführen
        self.game.check_collisions()
        
        # Ball sollte abgeprallt sein (Geschwindigkeit umgekehrt)
        self.assertLess(self.game.ball_vel[0], 0)  # Ball bewegt sich jetzt nach links
        self.assertNotEqual(self.game.ball_vel[0], original_ball_vel_x)
    
    def test_no_collision_when_ball_moving_away_from_paddle(self):
        """Testet, dass keine Kollision erkannt wird, wenn sich der Ball vom Paddle wegbewegt"""
        # Ball direkt vor Paddle 2 setzen, aber bewegt sich nach links
        self.game.ball_pos = [570, 200]  # Ball vor Paddle 2
        self.game.ball_vel = [-5, 0]  # Ball bewegt sich nach links (weg vom Paddle)
        self.game.paddle2_pos = [580, 200]  # Paddle 2 rechts
        
        # Ursprüngliche Ball-Geschwindigkeit speichern
        original_ball_vel_x = self.game.ball_vel[0]
        
        # Kollisionsprüfung durchführen
        self.game.check_collisions()
        
        # Ball sollte nicht abgeprallt sein
        self.assertEqual(self.game.ball_vel[0], original_ball_vel_x)
    
    def test_collision_with_paddle_edge(self):
        """Testet Kollision mit dem Rand des Paddles"""
        # Ball trifft den oberen Rand von Paddle 2
        self.game.ball_pos = [570, 160]  # Ball vor Paddle 2, Höhe = 200 - 40 (Paddle-Höhe/2)
        self.game.ball_vel = [5, 0]  # Ball bewegt sich nach rechts
        self.game.paddle2_pos = [580, 200]  # Paddle 2 rechts
        
        # Ursprüngliche Ball-Geschwindigkeit speichern
        original_ball_vel_x = self.game.ball_vel[0]
        
        # Kollisionsprüfung durchführen
        self.game.check_collisions()
        
        # Ball sollte abgeprallt sein
        self.assertLess(self.game.ball_vel[0], 0)
        self.assertNotEqual(self.game.ball_vel[0], original_ball_vel_x)
    
    def test_score_increment_when_ball_misses_paddle(self):
        """Testet, dass der Score erhöht wird, wenn der Ball das Paddle verfehlt"""
        # Ball direkt vor Paddle 2 setzen, aber außerhalb der Paddle-Höhe
        self.game.ball_pos = [595, 100]  # Ball fast am rechten Rand, aber zu hoch
        self.game.ball_vel = [5, 0]  # Ball bewegt sich nach rechts
        self.game.paddle2_pos = [580, 200]  # Paddle 2 rechts
        
        # Ursprünglichen Score speichern
        original_l_score = self.game.l_score
        
        # Ball bewegen, damit er das Paddle verfehlt und über den Rand geht
        self.game.update_ball_position()
        
        # Kollisionsprüfung durchführen
        self.game.check_collisions()
        
        # Score sollte erhöht worden sein
        self.assertEqual(self.game.l_score, original_l_score + 1)
    
    def test_ball_position_correction_after_collision(self):
        """Testet, dass der Ball nach einer Kollision korrekt positioniert wird"""
        # Ball direkt vor Paddle 2 setzen
        self.game.ball_pos = [570, 200]  # Ball vor Paddle 2
        self.game.ball_vel = [5, 0]  # Ball bewegt sich nach rechts
        self.game.paddle2_pos = [580, 200]  # Paddle 2 rechts
        
        # Kollisionsprüfung durchführen
        self.game.check_collisions()
        
        # Ball sollte aus dem Paddle herausgedrückt worden sein
        # Paddle 2 Position: 580, Paddle-Breite: 8, Ball-Radius: 20
        # Ball sollte bei 580 - 4 - 20 = 556 sein
        expected_ball_x = 580 - 4 - 20  # paddle_x - half_pad_width - ball_radius
        self.assertEqual(self.game.ball_pos[0], expected_ball_x)
    
    def test_wall_collision_prevention(self):
        """Testet, dass der Ball nicht in Wänden stecken bleibt"""
        # Ball direkt an der oberen Wand
        self.game.ball_pos = [300, 20]  # Ball-Radius = 20
        self.game.ball_vel = [0, -5]  # Ball bewegt sich nach oben
        
        # Kollisionsprüfung durchführen
        self.game.check_collisions()
        
        # Ball sollte an der Wand positioniert sein
        self.assertEqual(self.game.ball_pos[1], 20)
        # Ball sollte nach unten abprallen
        self.assertGreater(self.game.ball_vel[1], 0)


if __name__ == '__main__':
    unittest.main()
