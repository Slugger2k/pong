#!/usr/bin/env python3
"""
Unit-Tests für die Mensch gegen AI Funktionalität
"""

import unittest
from unittest.mock import patch, MagicMock
import sys
import os
import numpy as np

# Füge das Hauptverzeichnis zum Python-Pfad hinzu
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pong_rl_ui import PongRLUI


class TestHumanVsAI(unittest.TestCase):
    """Test-Klasse für die Mensch gegen AI Funktionalität"""
    
    def setUp(self):
        """Setzt Test-Umgebung auf"""
        # Mock für pygame
        with patch('pygame.init'), \
             patch('pygame.display.set_mode'), \
             patch('pygame.display.set_caption'), \
             patch('pygame.time.Clock'), \
             patch('pygame.font.SysFont'):
            
            # Mock für PPO.load
            with patch('stable_baselines3.PPO.load') as mock_load:
                mock_model = MagicMock()
                mock_load.return_value = mock_model
                
                # Mock für PongEnv
                with patch('pong_rl_ui.PongEnv') as mock_env_class:
                    mock_env = MagicMock()
                    mock_env_class.return_value = mock_env
                    mock_env.game = MagicMock()
                    mock_env.game.set_paddle2_velocity = MagicMock()
                    mock_env._get_observation.return_value = [0.5, 0.5, 0.5, 0.5, 0.5]
                    mock_env._is_terminated.return_value = False
                    mock_env._is_truncated.return_value = False
                    mock_env._update_opponent_paddle = MagicMock()
                    
                    self.ui = PongRLUI(model_path="test_model")
    
    def test_auto_play_default_false(self):
        """Testet, dass auto_play standardmäßig auf False gesetzt ist"""
        self.assertFalse(self.ui.auto_play)
    
    def test_handle_keydown_up_arrow(self):
        """Testet, dass Pfeil hoch das rechte Paddle nach oben bewegt"""
        from pygame import K_UP
        mock_event = MagicMock()
        mock_event.key = K_UP
        
        self.ui.handle_keydown(mock_event)
        
        self.ui.env.game.set_paddle2_velocity.assert_called_once_with(-8)
    
    def test_handle_keydown_down_arrow(self):
        """Testet, dass Pfeil runter das rechte Paddle nach unten bewegt"""
        from pygame import K_DOWN
        mock_event = MagicMock()
        mock_event.key = K_DOWN
        
        self.ui.handle_keydown(mock_event)
        
        self.ui.env.game.set_paddle2_velocity.assert_called_once_with(8)
    
    def test_handle_keyup_arrow_keys(self):
        """Testet, dass Loslassen der Pfeiltasten das Paddle stoppt"""
        from pygame import K_UP, K_DOWN
        
        # Test Pfeil hoch loslassen
        mock_event_up = MagicMock()
        mock_event_up.key = K_UP
        self.ui.handle_keyup(mock_event_up)
        self.ui.env.game.set_paddle2_velocity.assert_called_with(0)
        
        # Reset mock
        self.ui.env.game.set_paddle2_velocity.reset_mock()
        
        # Test Pfeil runter loslassen
        mock_event_down = MagicMock()
        mock_event_down.key = K_DOWN
        self.ui.handle_keyup(mock_event_down)
        self.ui.env.game.set_paddle2_velocity.assert_called_with(0)
    
    def test_update_game_with_auto_play_false(self):
        """Testet, dass update_game die menschliche Eingabe respektiert wenn auto_play=False"""
        self.ui.auto_play = False
        self.ui.paused = False
        
        # Mock für env.step()
        mock_observation = np.array([1, 2, 3, 4, 5])
        mock_reward = 0.0
        mock_terminated = False
        mock_truncated = False
        mock_info = {}
        
        # Mock für get_rl_action
        with patch.object(self.ui, 'get_rl_action', return_value=1), \
             patch.object(self.ui.env, 'step', return_value=(mock_observation, mock_reward, mock_terminated, mock_truncated, mock_info)):
            self.ui.update_game()
            
            # Prüfe, dass das Spiel aktualisiert wurde, aber Paddle 2 nicht von AI gesteuert wurde
            self.ui.env.game.update.assert_called_once()
            self.ui.env._update_opponent_paddle.assert_called_once()
            
            # Paddle 2 sollte nicht von AI gesteuert werden
            # (set_paddle2_velocity sollte nicht aufgerufen werden)
            calls = [call for call in self.ui.env.game.set_paddle2_velocity.call_args_list 
                    if call[0][0] in [-8, 8, 0]]
            self.assertEqual(len(calls), 0)
    
    def test_update_game_with_auto_play_true(self):
        """Testet, dass update_game AI-Steuerung verwendet wenn auto_play=True"""
        self.ui.auto_play = True
        self.ui.paused = False
        self.ui.model = MagicMock()  # Setze ein Mock-Modell

        # Mock für env.step()
        mock_observation = np.array([1, 2, 3, 4, 5])
        mock_reward = 0.0
        mock_terminated = False
        mock_truncated = False
        mock_info = {}

        # Mock für get_rl_action
        with patch.object(self.ui, 'get_rl_action', return_value=1), \
             patch.object(self.ui.env, 'step', return_value=(mock_observation, mock_reward, mock_terminated, mock_truncated, mock_info)):
            # Mock für env.game.update()
            with patch.object(self.ui.env.game, 'update') as mock_update:
                self.ui.update_game()

                # Prüfe, dass get_rl_action aufgerufen wurde
                self.ui.get_rl_action.assert_called_once()
                
                # Prüfe, dass game.update() aufgerufen wurde
                mock_update.assert_called_once()
    
    def test_handle_events_includes_paddle_control(self):
        """Testet, dass handle_events Paddle-Steuerung behandelt"""
        from pygame import K_UP, KEYDOWN, KEYUP
        
        # Test KEYDOWN Event
        mock_keydown_event = MagicMock()
        mock_keydown_event.type = KEYDOWN
        mock_keydown_event.key = K_UP
        
        with patch('pygame.event.get', return_value=[mock_keydown_event]):
            with patch.object(self.ui, 'handle_keydown') as mock_handle_keydown:
                self.ui.handle_events()
                mock_handle_keydown.assert_called_once_with(mock_keydown_event)
        
        # Test KEYUP Event
        mock_keyup_event = MagicMock()
        mock_keyup_event.type = KEYUP
        mock_keyup_event.key = K_UP
        
        with patch('pygame.event.get', return_value=[mock_keyup_event]):
            with patch.object(self.ui, 'handle_keyup') as mock_handle_keyup:
                self.ui.handle_events()
                mock_handle_keyup.assert_called_once_with(mock_keyup_event)


if __name__ == '__main__':
    unittest.main()
