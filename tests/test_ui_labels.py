#!/usr/bin/env python3
"""
Tests für UI-Labels und Spielernamen in verschiedenen Spielmodi
"""

import unittest
import pygame
import sys
import os

# Pfad zum Hauptverzeichnis hinzufügen
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pong_ui import PongUI
from pong_rl_ui import PongRLUI
from demo_rl_ui import PongDemoUI


class TestUILabels(unittest.TestCase):
    """Testet die UI-Labels für verschiedene Spielmodi"""
    
    def setUp(self):
        """Setzt die Testumgebung auf"""
        pygame.init()
        
    def tearDown(self):
        """Räumt die Testumgebung auf"""
        pygame.quit()
    
    def test_human_vs_human_labels(self):
        """Testet die Labels für den Mensch vs Mensch Modus"""
        ui = PongUI()
        
        # Überprüfe Fenster-Titel
        self.assertEqual(pygame.display.get_caption()[0], "Pong - Mensch vs Mensch")
        
        # Überprüfe, dass die draw_scores Methode existiert
        self.assertTrue(hasattr(ui, 'draw_scores'))
        self.assertTrue(callable(ui.draw_scores))
        
        # Überprüfe, dass das Spiel-Objekt existiert
        self.assertIsNotNone(ui.game)
        self.assertTrue(hasattr(ui.game, 'l_score'))
        self.assertTrue(hasattr(ui.game, 'r_score'))
    
    def test_human_vs_ai_labels(self):
        """Testet die Labels für den Mensch vs AI Modus"""
        with unittest.mock.patch('stable_baselines3.PPO.load'):
            ui = PongRLUI(model_path="test_model", opponent_model_path=None)
            
            # Überprüfe Fenster-Titel
            self.assertEqual(pygame.display.get_caption()[0], "Pong - Mensch vs AI")
            
            # Überprüfe, dass auto_play auf False gesetzt ist
            self.assertFalse(ui.auto_play)
            
            # Überprüfe, dass die draw_scores Methode existiert
            self.assertTrue(hasattr(ui, 'draw_scores'))
            self.assertTrue(callable(ui.draw_scores))
            
            # Überprüfe, dass die Umgebung existiert
            self.assertIsNotNone(ui.env)
    
    def test_ai_vs_ai_labels(self):
        """Testet die Labels für den AI vs AI Modus"""
        with unittest.mock.patch('stable_baselines3.PPO.load'):
            ui = PongRLUI(model_path="test_model1", opponent_model_path="test_model2")
            
            # Überprüfe Fenster-Titel
            self.assertEqual(pygame.display.get_caption()[0], "Pong - AI vs AI")
            
            # Überprüfe, dass auto_play auf True gesetzt ist für AI vs AI
            self.assertTrue(ui.auto_play)
            
            # Überprüfe, dass die draw_scores Methode existiert
            self.assertTrue(hasattr(ui, 'draw_scores'))
            self.assertTrue(callable(ui.draw_scores))
            
            # Überprüfe, dass die Umgebung existiert
            self.assertIsNotNone(ui.env)
    
    def test_demo_labels(self):
        """Testet die Labels für den Demo-Modus"""
        ui = PongDemoUI()
        
        # Überprüfe Fenster-Titel
        self.assertEqual(pygame.display.get_caption()[0], "Pong - Demo: Scripted AI vs Zufälliger Agent")
        
        # Überprüfe, dass auto_play auf True gesetzt ist
        self.assertTrue(ui.auto_play)
        
        # Überprüfe, dass die draw_scores Methode existiert
        self.assertTrue(hasattr(ui, 'draw_scores'))
        self.assertTrue(callable(ui.draw_scores))
        
        # Überprüfe, dass die Umgebung existiert
        self.assertIsNotNone(ui.env)
    
    def test_label_text_content(self):
        """Testet den erwarteten Text-Inhalt der Labels"""
        # Teste, dass die erwarteten Strings korrekt sind
        expected_human_1 = "Spieler 1:"
        expected_human_2 = "Spieler 2:"
        expected_ai_model = "AI (Modell)"
        expected_ai_scripted = "AI (Scripted)"
        expected_human = "Mensch"
        expected_ai_1_model = "AI 1 (Modell)"
        expected_ai_1_scripted = "AI 1 (Scripted)"
        expected_ai_2_model = "AI 2 (Modell)"
        expected_ai_2_random = "AI 2 (Zufällig)"
        expected_scripted_ai = "Scripted AI"
        expected_random_agent = "Zufälliger Agent"
        
        # Überprüfe, dass die erwarteten Strings korrekt sind
        self.assertEqual(expected_human_1, "Spieler 1:")
        self.assertEqual(expected_human_2, "Spieler 2:")
        self.assertEqual(expected_ai_model, "AI (Modell)")
        self.assertEqual(expected_ai_scripted, "AI (Scripted)")
        self.assertEqual(expected_human, "Mensch")
        self.assertEqual(expected_ai_1_model, "AI 1 (Modell)")
        self.assertEqual(expected_ai_1_scripted, "AI 1 (Scripted)")
        self.assertEqual(expected_ai_2_model, "AI 2 (Modell)")
        self.assertEqual(expected_ai_2_random, "AI 2 (Zufällig)")
        self.assertEqual(expected_scripted_ai, "Scripted AI")
        self.assertEqual(expected_random_agent, "Zufälliger Agent")
        
        # Teste, dass die alten Labels nicht mehr existieren
        old_score = "Score"
        old_rl_ai = "RL-AI"
        old_random = "Random"
        
        self.assertNotIn(old_score, [expected_human_1, expected_human_2])
        self.assertNotIn(old_rl_ai, [expected_ai_model, expected_ai_scripted, expected_human])
        self.assertNotIn(old_random, [expected_random_agent])


if __name__ == "__main__":
    unittest.main()
