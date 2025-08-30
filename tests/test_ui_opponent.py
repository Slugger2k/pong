#!/usr/bin/env python3
"""
Tests für die UI mit Gegner-Modell-Funktionalität
"""

import unittest
import tempfile
import os
import sys
import numpy as np
from unittest.mock import patch, MagicMock
from stable_baselines3 import PPO
from pong_env import PongEnv

# Importiere die UI-Klasse
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pong_rl_ui import PongRLUI


class TestUIOpponent(unittest.TestCase):
    """Test-Klasse für die UI mit Gegner-Modell-Funktionalität"""
    
    def setUp(self):
        """Setzt Test-Umgebung auf"""
        self.env_width = 600
        self.env_height = 400
        self.max_score = 1
        
    @patch('pygame.display.set_mode')
    @patch('pygame.init')
    @patch('pygame.font.SysFont')
    def test_ui_scripted_opponent(self, mock_font, mock_init, mock_display):
        """Testet UI mit scripted Gegner"""
        # Mock-Setup
        mock_font.return_value.render.return_value = MagicMock()
        mock_display.return_value = MagicMock()

        # Teste UI mit scripted Gegner (human_vs_ai Modus)
        ui = PongRLUI("test_model.zip", opponent_model_path=None)

        # Prüfe, dass die Umgebung korrekt erstellt wurde
        self.assertIsInstance(ui.env, PongEnv)
        self.assertIsNone(ui.env.opponent_model)
        # In human_vs_ai Modus wird model_path als opponent_model_path verwendet
        self.assertEqual(ui.env.opponent_model_path, "test_model.zip")
        
    @patch('pygame.display.set_mode')
    @patch('pygame.init')
    @patch('pygame.font.SysFont')
    def test_ui_model_opponent(self, mock_font, mock_init, mock_display):
        """Testet UI mit Modell-Gegner"""
        # Erstelle ein temporäres Modell für Tests
        with tempfile.NamedTemporaryFile(suffix='.zip', delete=False) as tmp_file:
            temp_model_path = tmp_file.name
        
        try:
            # Erstelle ein einfaches Modell
            dummy_env = PongEnv(self.env_width, self.env_height, self.max_score)
            model = PPO("MlpPolicy", dummy_env, verbose=0)
            model.save(temp_model_path)
            
            # Mock-Setup
            mock_font.return_value.render.return_value = MagicMock()
            mock_display.return_value = MagicMock()
            
            # Teste UI mit Modell-Gegner
            ui = PongRLUI("test_model.zip", opponent_model_path=temp_model_path)
            
            # Prüfe, dass die Umgebung korrekt erstellt wurde
            self.assertIsInstance(ui.env, PongEnv)
            self.assertIsNotNone(ui.env.opponent_model)
            self.assertEqual(ui.env.opponent_model_path, temp_model_path)
            
        finally:
            # Aufräumen
            if os.path.exists(temp_model_path):
                os.unlink(temp_model_path)
    
    @patch('pygame.display.set_mode')
    @patch('pygame.init')
    @patch('pygame.font.SysFont')
    def test_ui_invalid_opponent_model(self, mock_font, mock_init, mock_display):
        """Testet UI mit ungültigem Gegner-Modell"""
        # Mock-Setup
        mock_font.return_value.render.return_value = MagicMock()
        mock_display.return_value = MagicMock()
        
        # Teste UI mit ungültigem Modell (Fallback zu scripted)
        ui = PongRLUI("test_model.zip", opponent_model_path="nonexistent.zip")
        
        # Prüfe, dass die Umgebung korrekt erstellt wurde (Fallback)
        self.assertIsInstance(ui.env, PongEnv)
        self.assertIsNone(ui.env.opponent_model)
        self.assertEqual(ui.env.opponent_model_path, "nonexistent.zip")
    
    @patch('pygame.display.set_mode')
    @patch('pygame.init')
    @patch('pygame.font.SysFont')
    def test_ui_score_labels_scripted(self, mock_font, mock_init, mock_display):
        """Testet Score-Labels mit scripted Gegner"""
        # Mock-Setup
        mock_font.return_value.render.return_value = MagicMock()
        mock_display.return_value = MagicMock()
        
        # Teste UI mit scripted Gegner
        ui = PongRLUI("test_model.zip", opponent_model_path=None)
        
        # Initialisiere das Spiel
        ui.reset_game()
        
        # Simuliere Spielzustand
        ui.env.game.l_score = 3
        ui.env.game.r_score = 2
        
        # Teste Score-Anzeige
        ui.draw_scores()
        
        # Prüfe, dass die Labels korrekt gerendert wurden
        mock_font.assert_called()
    
    @patch('pygame.display.set_mode')
    @patch('pygame.init')
    @patch('pygame.font.SysFont')
    def test_ui_score_labels_model(self, mock_font, mock_init, mock_display):
        """Testet Score-Labels mit Modell-Gegner"""
        # Erstelle ein temporäres Modell für Tests
        with tempfile.NamedTemporaryFile(suffix='.zip', delete=False) as tmp_file:
            temp_model_path = tmp_file.name
        
        try:
            # Erstelle ein einfaches Modell
            dummy_env = PongEnv(self.env_width, self.env_height, self.max_score)
            model = PPO("MlpPolicy", dummy_env, verbose=0)
            model.save(temp_model_path)
            
            # Mock-Setup
            mock_font.return_value.render.return_value = MagicMock()
            mock_display.return_value = MagicMock()
            
            # Teste UI mit Modell-Gegner
            ui = PongRLUI("test_model.zip", opponent_model_path=temp_model_path)
            
            # Initialisiere das Spiel
            ui.reset_game()
            
            # Simuliere Spielzustand
            ui.env.game.l_score = 1
            ui.env.game.r_score = 4
            
            # Teste Score-Anzeige
            ui.draw_scores()
            
            # Prüfe, dass die Labels korrekt gerendert wurden
            mock_font.assert_called()
            
        finally:
            # Aufräumen
            if os.path.exists(temp_model_path):
                os.unlink(temp_model_path)
    
    @patch('pygame.display.set_mode')
    @patch('pygame.init')
    @patch('pygame.font.SysFont')
    def test_ui_game_update_scripted(self, mock_font, mock_init, mock_display):
        """Testet Spiel-Update mit scripted Gegner"""
        # Mock-Setup
        mock_font.return_value.render.return_value = MagicMock()
        mock_display.return_value = MagicMock()
        
        # Teste UI mit scripted Gegner
        ui = PongRLUI("test_model.zip", opponent_model_path=None)
        
        # Initialisiere Spiel
        ui.reset_game()
        
        # Teste Spiel-Update
        ui.update_game()
        
        # Prüfe, dass das Spiel korrekt aktualisiert wurde
        self.assertIsNotNone(ui.observation)
        self.assertIsInstance(ui.total_reward, (int, float))
    
    @patch('pygame.display.set_mode')
    @patch('pygame.init')
    @patch('pygame.font.SysFont')
    def test_ui_game_update_model(self, mock_font, mock_init, mock_display):
        """Testet Spiel-Update mit Modell-Gegner"""
        # Erstelle ein temporäres Modell für Tests
        with tempfile.NamedTemporaryFile(suffix='.zip', delete=False) as tmp_file:
            temp_model_path = tmp_file.name
        
        try:
            # Erstelle ein einfaches Modell
            dummy_env = PongEnv(self.env_width, self.env_height, self.max_score)
            model = PPO("MlpPolicy", dummy_env, verbose=0)
            model.save(temp_model_path)
            
            # Mock-Setup
            mock_font.return_value.render.return_value = MagicMock()
            mock_display.return_value = MagicMock()
            
            # Teste UI mit Modell-Gegner
            ui = PongRLUI("test_model.zip", opponent_model_path=temp_model_path)
            
            # Initialisiere Spiel
            ui.reset_game()
            
            # Teste Spiel-Update
            ui.update_game()
            
            # Prüfe, dass das Spiel korrekt aktualisiert wurde
            self.assertIsNotNone(ui.observation)
            self.assertIsInstance(ui.total_reward, (int, float))
            
        finally:
            # Aufräumen
            if os.path.exists(temp_model_path):
                os.unlink(temp_model_path)
    
    def test_ui_opponent_detection(self):
        """Testet die Erkennung des Gegner-Typs"""
        # Teste scripted Gegner
        with patch('pygame.display.set_mode'), patch('pygame.init'), patch('pygame.font.SysFont'):
            ui_scripted = PongRLUI("test_model.zip", opponent_model_path=None)
            self.assertIsNone(ui_scripted.env.opponent_model)
        
        # Teste Modell-Gegner
        with tempfile.NamedTemporaryFile(suffix='.zip', delete=False) as tmp_file:
            temp_model_path = tmp_file.name
        
        try:
            # Erstelle ein einfaches Modell
            dummy_env = PongEnv(self.env_width, self.env_height, self.max_score)
            model = PPO("MlpPolicy", dummy_env, verbose=0)
            model.save(temp_model_path)
            
            with patch('pygame.display.set_mode'), patch('pygame.init'), patch('pygame.font.SysFont'):
                ui_model = PongRLUI("test_model.zip", opponent_model_path=temp_model_path)
                self.assertIsNotNone(ui_model.env.opponent_model)
                
        finally:
            # Aufräumen
            if os.path.exists(temp_model_path):
                os.unlink(temp_model_path)


if __name__ == "__main__":
    unittest.main()
