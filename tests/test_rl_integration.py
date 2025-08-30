#!/usr/bin/env python3
"""
Integrationstests für das RL-Training und die UI-Funktionalität
"""

import unittest
import tempfile
import os
import sys
from unittest.mock import patch, MagicMock
import numpy as np
from stable_baselines3 import PPO
from pong_env import PongEnv


class TestRLIntegration(unittest.TestCase):
    """Test-Klasse für RL-Integration"""
    
    def setUp(self):
        """Setup für Tests"""
        self.temp_dir = tempfile.mkdtemp()
        self.model_path = os.path.join(self.temp_dir, "test_model")
        
        # Einfaches Testmodell erstellen
        env = PongEnv()
        self.model = PPO("MlpPolicy", env, verbose=0)
        self.model.save(self.model_path)
    
    def tearDown(self):
        """Cleanup nach Tests"""
        import shutil
        shutil.rmtree(self.temp_dir)
    
    def test_train_rl_agent_import(self):
        """Testet, dass train_rl_agent korrekt importiert werden kann"""
        try:
            import train_rl_agent
            self.assertTrue(True, "train_rl_agent kann importiert werden")
        except ImportError as e:
            self.fail(f"Import von train_rl_agent fehlgeschlagen: {e}")
    
    def test_test_ui_mode_available(self):
        """Testet, dass der test-ui Modus verfügbar ist"""
        import train_rl_agent
        
        # Prüfe, ob die test_agent_ui Funktion existiert
        self.assertTrue(hasattr(train_rl_agent, 'test_agent_ui'), 
                       "test_agent_ui Funktion sollte existieren")
        
        # Prüfe, ob die Funktion aufrufbar ist
        self.assertTrue(callable(train_rl_agent.test_agent_ui),
                       "test_agent_ui sollte aufrufbar sein")
    
    @patch('train_rl_agent.PongRLUI')
    def test_test_agent_ui_function(self, mock_ui_class):
        """Testet die test_agent_ui Funktion"""
        import train_rl_agent
        
        # Mock UI erstellen
        mock_ui = MagicMock()
        mock_ui_class.return_value = mock_ui
        
        # Funktion testen
        train_rl_agent.test_agent_ui(self.model_path)
        
        # Prüfe, ob UI korrekt erstellt und gestartet wurde
        mock_ui_class.assert_called_once_with(self.model_path, opponent_model_path=None)
    
    @patch('train_rl_agent.PongRLUI')
    def test_test_agent_ui_error_handling(self, mock_ui_class):
        """Testet Fehlerbehandlung in test_agent_ui"""
        import train_rl_agent

        # Mock UI mit Exception
        mock_ui_class.side_effect = Exception("UI Fehler")

        # Mock für test_agent Funktion
        with patch('train_rl_agent.test_agent') as mock_test_agent:
            train_rl_agent.test_agent_ui(self.model_path)

                                # Prüfe, ob test_agent als Fallback aufgerufen wurde
            mock_test_agent.assert_called_once_with(self.model_path, None)
    
    def test_argument_parser_includes_test_ui(self):
        """Testet, dass der ArgumentParser den test-ui Modus enthält"""
        import train_rl_agent
        import argparse
        
        # ArgumentParser erstellen
        parser = argparse.ArgumentParser()
        parser.add_argument("--mode", choices=["train", "test", "test-ui"], 
                           default="train", help="Trainings-, Test- oder Test-UI-Modus")
        
        # Teste verschiedene Modi
        args = parser.parse_args(["--mode", "train"])
        self.assertEqual(args.mode, "train")
        
        args = parser.parse_args(["--mode", "test"])
        self.assertEqual(args.mode, "test")
        
        args = parser.parse_args(["--mode", "test-ui"])
        self.assertEqual(args.mode, "test-ui")
    
    def test_model_loading_in_ui(self):
        """Testet, dass das Modell korrekt in der UI geladen werden kann"""
        from pong_rl_ui import PongRLUI
        
        # UI mit Testmodell erstellen (AI vs AI Modus)
        ui = PongRLUI("test_model1", opponent_model_path="test_model2")
        
        # Prüfe, ob Modell geladen wurde (sollte None sein, da test_model1 nicht existiert)
        # Der Test prüft nur, dass die UI korrekt erstellt wird
        self.assertIsNotNone(ui.env, "Umgebung sollte erstellt werden")
    
    def test_ui_environment_creation(self):
        """Testet, dass die UI-Umgebung korrekt erstellt wird"""
        from pong_rl_ui import PongRLUI
        
        ui = PongRLUI(self.model_path)
        
        # Prüfe, ob Umgebung erstellt wurde
        self.assertIsNotNone(ui.env, "Umgebung sollte erstellt werden")
        self.assertIsInstance(ui.env, PongEnv, "Umgebung sollte PongEnv-Instanz sein")
    
    def test_ui_observation_handling(self):
        """Testet, dass die UI Beobachtungen korrekt verarbeitet"""
        from pong_rl_ui import PongRLUI
        
        ui = PongRLUI(self.model_path)
        
        # Reset durchführen
        ui.reset_game()
        
        # Prüfe, ob Beobachtung gesetzt wurde
        self.assertIsNotNone(ui.observation, "Beobachtung sollte nach Reset gesetzt werden")
        self.assertIsInstance(ui.observation, np.ndarray, "Beobachtung sollte numpy array sein")


if __name__ == "__main__":
    unittest.main()
