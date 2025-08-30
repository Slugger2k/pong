#!/usr/bin/env python3
"""
Tests für die UI-Modi in PongRLUI
"""

import pytest
import sys
import os
from unittest.mock import Mock, patch

# Füge das Hauptverzeichnis zum Python-Pfad hinzu
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pong_rl_ui import PongRLUI


class TestUIModes:
    """Tests für die verschiedenen UI-Modi"""
    
    @patch('pygame.init')
    @patch('pygame.display.set_mode')
    @patch('pygame.display.set_caption')
    @patch('pygame.time.Clock')
    def test_human_vs_ai_mode(self, mock_clock, mock_caption, mock_display, mock_init):
        """Testet den Mensch vs AI Modus"""
        # Mock für PPO.load
        with patch('stable_baselines3.PPO.load') as mock_load:
            ui = PongRLUI(model_path="test_model.zip", opponent_model_path=None)
            
            # Prüfe dass auto_play auf False gesetzt ist
            assert ui.auto_play == False
            assert ui.model is None
            
            # Prüfe dass das Fenster den richtigen Titel hat
            mock_caption.assert_called_with("Pong - Mensch vs AI")
    
    @patch('pygame.init')
    @patch('pygame.display.set_mode')
    @patch('pygame.display.set_caption')
    @patch('pygame.time.Clock')
    def test_ai_vs_ai_mode(self, mock_clock, mock_caption, mock_display, mock_init):
        """Testet den AI vs AI Modus"""
        mock_model = Mock()
        
        # Mock für PPO.load
        with patch('stable_baselines3.PPO.load', return_value=mock_model) as mock_load:
            ui = PongRLUI(model_path="model1.zip", opponent_model_path="model2.zip")
            
            # Prüfe dass auto_play auf True gesetzt ist
            assert ui.auto_play == True
            assert ui.model == mock_model
            
            # Prüfe dass das Fenster den richtigen Titel hat
            mock_caption.assert_called_with("Pong - AI vs AI")
            
            # Prüfe dass das Modell geladen wurde (kann mehrmals aufgerufen werden)
            assert mock_load.call_count >= 1
            # Prüfe dass model1.zip geladen wurde
            assert any(call[0][0] == "model1.zip" for call in mock_load.call_args_list)
    
    @patch('pygame.init')
    @patch('pygame.display.set_mode')
    @patch('pygame.display.set_caption')
    @patch('pygame.time.Clock')
    def test_ai_vs_ai_mode_load_failure(self, mock_clock, mock_caption, mock_display, mock_init):
        """Testet den AI vs AI Modus bei Ladefehler"""
        # Mock für PPO.load mit Exception
        with patch('stable_baselines3.PPO.load', side_effect=Exception("Load failed")) as mock_load:
            ui = PongRLUI(model_path="invalid_model.zip", opponent_model_path="model2.zip")
            
            # Prüfe dass auto_play auf False gesetzt ist (Fallback)
            assert ui.auto_play == False
            assert ui.model is None
            
            # Prüfe dass das Fenster den richtigen Titel hat
            mock_caption.assert_called_with("Pong - AI vs AI")


if __name__ == "__main__":
    pytest.main([__file__])
