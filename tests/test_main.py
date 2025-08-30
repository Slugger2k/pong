#!/usr/bin/env python3
"""
Unit-Tests für die main.py
"""

import unittest
from unittest.mock import patch, MagicMock
import sys
import os

# Füge das Hauptverzeichnis zum Python-Pfad hinzu
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from main import main


class TestMain(unittest.TestCase):
    """Test-Klasse für die main.py"""
    
    @patch('main.PongUI')
    @patch('builtins.print')
    def test_human_vs_human_mode(self, mock_print, mock_pong_ui):
        """Testet den human_vs_human Spielmodus"""
        # Mock für argparse
        with patch('sys.argv', ['main.py', '--mode', 'human_vs_human']):
            with patch('main.PongUI') as mock_ui_class:
                mock_ui_instance = MagicMock()
                mock_ui_class.return_value = mock_ui_instance
                
                # Führe main() aus
                main()
                
                # Überprüfe, dass PongUI erstellt und run() aufgerufen wurde
                mock_ui_class.assert_called_once()
                mock_ui_instance.run.assert_called_once()
    
    @patch('main.PongRLUI')
    @patch('builtins.print')
    def test_human_vs_ai_mode(self, mock_print, mock_pong_rl_ui):
        """Testet den human_vs_ai Spielmodus"""
        # Mock für argparse
        with patch('sys.argv', ['main.py', '--mode', 'human_vs_ai', '--model', 'test_model']):
            with patch('main.PongRLUI') as mock_ui_class:
                mock_ui_instance = MagicMock()
                mock_ui_class.return_value = mock_ui_instance
                
                # Führe main() aus
                main()
                
                # Überprüfe, dass PongRLUI mit korrekten Parametern erstellt wurde
                mock_ui_class.assert_called_once_with(model_path='test_model', opponent_model_path=None)
                mock_ui_instance.run.assert_called_once()
    
    @patch('main.PongRLUI')
    @patch('builtins.print')
    def test_ai_vs_ai_mode(self, mock_print, mock_pong_rl_ui):
        """Testet den ai_vs_ai Spielmodus"""
        # Mock für argparse
        with patch('sys.argv', ['main.py', '--mode', 'ai_vs_ai', '--model', 'model1', '--opponent-model', 'model2']):
            with patch('main.PongRLUI') as mock_ui_class:
                mock_ui_instance = MagicMock()
                mock_ui_class.return_value = mock_ui_instance
                
                # Führe main() aus
                main()
                
                # Überprüfe, dass PongRLUI mit korrekten Parametern erstellt wurde
                mock_ui_class.assert_called_once_with(model_path='model1', opponent_model_path='model2')
                mock_ui_instance.auto_play = True
                mock_ui_instance.run.assert_called_once()
    
    @patch('main.PongUI')
    @patch('builtins.print')
    def test_default_mode(self, mock_print, mock_pong_ui):
        """Testet den Standard-Spielmodus (human_vs_human)"""
        # Mock für argparse ohne Argumente
        with patch('sys.argv', ['main.py']):
            with patch('main.PongUI') as mock_ui_class:
                mock_ui_instance = MagicMock()
                mock_ui_class.return_value = mock_ui_instance
                
                # Führe main() aus
                main()
                
                # Überprüfe, dass PongUI erstellt und run() aufgerufen wurde
                mock_ui_class.assert_called_once()
                mock_ui_instance.run.assert_called_once()


if __name__ == '__main__':
    unittest.main()
