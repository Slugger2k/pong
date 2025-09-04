#!/usr/bin/env python3
"""
Unit-Tests für die automatische Modell-Erkennung
"""

import unittest
from unittest.mock import patch, MagicMock
import sys
import os

# Füge das Hauptverzeichnis zum Python-Pfad hinzu
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from pong_env import load_model_with_auto_detection


class TestModelLoading(unittest.TestCase):
    """Test-Klasse für die automatische Modell-Erkennung"""
    
    @patch('pong_env.PPO')
    def test_load_ppo_model_success(self, mock_ppo):
        """Testet erfolgreiches Laden eines PPO-Modells"""
        mock_model = MagicMock()
        mock_ppo.load.return_value = mock_model
        
        result = load_model_with_auto_detection("test_model.zip")
        
        mock_ppo.load.assert_called_once_with("test_model.zip")
        self.assertEqual(result, mock_model)
    
    @patch('pong_env.PPO')
    @patch('pong_env.A2C')
    def test_load_a2c_model_success(self, mock_a2c, mock_ppo):
        """Testet erfolgreiches Laden eines A2C-Modells nach PPO-Fehler"""
        mock_ppo.load.side_effect = Exception("PPO load failed")
        mock_model = MagicMock()
        mock_a2c.load.return_value = mock_model
        
        result = load_model_with_auto_detection("test_model.zip")
        
        mock_ppo.load.assert_called_once_with("test_model.zip")
        mock_a2c.load.assert_called_once_with("test_model.zip")
        self.assertEqual(result, mock_model)
    
    @patch('pong_env.PPO')
    @patch('pong_env.A2C')
    @patch('pong_env.DQN')
    def test_load_dqn_model_success(self, mock_dqn, mock_a2c, mock_ppo):
        """Testet erfolgreiches Laden eines DQN-Modells nach PPO und A2C-Fehlern"""
        mock_ppo.load.side_effect = Exception("PPO load failed")
        mock_a2c.load.side_effect = Exception("A2C load failed")
        mock_model = MagicMock()
        mock_dqn.load.return_value = mock_model
        
        result = load_model_with_auto_detection("test_model.zip")
        
        mock_ppo.load.assert_called_once_with("test_model.zip")
        mock_a2c.load.assert_called_once_with("test_model.zip")
        mock_dqn.load.assert_called_once_with("test_model.zip")
        self.assertEqual(result, mock_model)
    
    @patch('pong_env.PPO')
    @patch('pong_env.A2C')
    @patch('pong_env.DQN')
    def test_load_model_all_fail(self, mock_dqn, mock_a2c, mock_ppo):
        """Testet Fehlerbehandlung wenn alle Algorithmen fehlschlagen"""
        mock_ppo.load.side_effect = Exception("PPO load failed")
        mock_a2c.load.side_effect = Exception("A2C load failed")
        mock_dqn.load.side_effect = Exception("DQN load failed")
        
        with self.assertRaises(Exception) as context:
            load_model_with_auto_detection("test_model.zip")
        
        # Sollte den ursprünglichen PPO-Fehler werfen
        self.assertIn("PPO load failed", str(context.exception))
        
        mock_ppo.load.assert_called_once_with("test_model.zip")
        mock_a2c.load.assert_called_once_with("test_model.zip")
        mock_dqn.load.assert_called_once_with("test_model.zip")


if __name__ == '__main__':
    unittest.main()
