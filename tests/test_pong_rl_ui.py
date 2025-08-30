#!/usr/bin/env python3
"""
Tests für pong_rl_ui.py
"""

import unittest
import sys
import os
from unittest.mock import patch, MagicMock, Mock
import pygame
from pygame import *
import numpy as np

# Füge das Hauptverzeichnis zum Python-Pfad hinzu
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pong_rl_ui import PongRLUI


class TestPongRLUI(unittest.TestCase):
    """Test-Klasse für pong_rl_ui.py"""
    
    def setUp(self):
        """Setzt Test-Umgebung auf"""
        # Mock pygame vor dem Import
        self.pygame_patcher = patch('pong_rl_ui.pygame')
        self.mock_pygame = self.pygame_patcher.start()
        
        # Mock für pygame.display
        self.mock_display = MagicMock()
        self.mock_pygame.display = self.mock_display
        
        # Mock für pygame.font
        self.mock_font = MagicMock()
        self.mock_pygame.font = self.mock_font
        
        # Mock für pygame.time
        self.mock_time = MagicMock()
        self.mock_pygame.time = self.mock_time
        
        # Mock für pygame.event
        self.mock_event = MagicMock()
        self.mock_pygame.event = self.mock_event
        
        # Mock für pygame.draw
        self.mock_draw = MagicMock()
        self.mock_pygame.draw = self.mock_draw
        
        # Mock für pygame.display
        self.mock_display.set_mode.return_value = MagicMock()
        
        # Mock für sys
        self.sys_patcher = patch('pong_rl_ui.sys')
        self.mock_sys = self.sys_patcher.start()
        
        # Mock für pong_env
        self.pong_env_patcher = patch('pong_rl_ui.PongEnv')
        self.mock_pong_env = self.pong_env_patcher.start()
        
        # Mock für numpy
        self.numpy_patcher = patch('pong_rl_ui.np')
        self.mock_numpy = self.numpy_patcher.start()
        
        # Mock für print
        self.print_patcher = patch('builtins.print')
        self.mock_print = self.print_patcher.start()
        
        # Mock für PPO
        self.ppo_patcher = patch('pong_rl_ui.PPO')
        self.mock_ppo = self.ppo_patcher.start()
        
        # Erstelle UI-Instanz
        self.ui = PongRLUI()
        
    def tearDown(self):
        """Räumt Test-Umgebung auf"""
        self.pygame_patcher.stop()
        self.sys_patcher.stop()
        self.pong_env_patcher.stop()
        self.numpy_patcher.stop()
        self.print_patcher.stop()
        self.ppo_patcher.stop()
    
    def test_pong_rl_ui_initialization(self):
        """Testet die Initialisierung der PongRLUI"""
        # Überprüfe ob pygame.init() aufgerufen wurde
        self.mock_pygame.init.assert_called_once()
        
        # Überprüfe ob das Fenster erstellt wurde
        self.mock_display.set_mode.assert_called_once_with((600, 400), 0, 32)
        self.mock_display.set_caption.assert_called_once_with("Pong - Mensch vs AI")
        
        # Überprüfe ob die Umgebung erstellt wurde (mit opponent_model_path)
        self.mock_pong_env.assert_called_once_with(600, 400, opponent_model_path='pong_agent_final')
        
        # Überprüfe Standardwerte
        self.assertEqual(self.ui.width, 600)
        self.assertEqual(self.ui.height, 400)
        self.assertEqual(self.ui.BALL_RADIUS, 20)
        self.assertEqual(self.ui.PAD_WIDTH, 8)
        self.assertEqual(self.ui.PAD_HEIGHT, 80)
        self.assertFalse(self.ui.auto_play)  # human_vs_ai Modus
        self.assertFalse(self.ui.paused)
        self.assertEqual(self.ui.episodes_played, 0)
        self.assertEqual(self.ui.total_wins, 0)
    
    def test_pong_rl_ui_custom_dimensions(self):
        """Testet PongRLUI mit benutzerdefinierten Dimensionen"""
        # Erstelle neue UI mit anderen Dimensionen
        custom_ui = PongRLUI("test_model", 800, 600)
        
        # Überprüfe ob die Dimensionen korrekt gesetzt wurden
        self.assertEqual(custom_ui.width, 800)
        self.assertEqual(custom_ui.height, 600)
        
        # Überprüfe ob das Fenster mit den neuen Dimensionen erstellt wurde
        self.mock_display.set_mode.assert_called_with((800, 600), 0, 32)
    
    def test_model_loading_success(self):
        """Testet erfolgreiches Laden des Modells"""
        # Mock für erfolgreiches Laden
        mock_model = MagicMock()
        self.mock_ppo.load.return_value = mock_model
        
        # Erstelle neue UI-Instanz (AI vs AI Modus)
        ui = PongRLUI("test_model", opponent_model_path="test_model2")
        
        # Überprüfe ob das Modell geladen wurde
        self.mock_ppo.load.assert_called_with("test_model")
    
    def test_model_loading_failure(self):
        """Testet fehlgeschlagenes Laden des Modells"""
        # Mock für fehlgeschlagenes Laden
        self.mock_ppo.load.side_effect = Exception("Model not found")
        
        # Erstelle neue UI-Instanz (AI vs AI Modus)
        ui = PongRLUI("invalid_model", opponent_model_path="test_model2")
        
        # Überprüfe ob das Modell None ist
        self.assertIsNone(ui.model)
        
        # Überprüfe ob Fehlermeldung ausgegeben wurde
        expected_calls = [
            unittest.mock.call("Fehler beim Laden des RL-Agents für Paddle 2: Model not found"),
            unittest.mock.call("Verwende zufällige Aktionen für Paddle 2...")
        ]
        self.mock_print.assert_has_calls(expected_calls)
    
    def test_reset_game(self):
        """Testet die reset_game Methode"""
        # Mock für env.reset()
        mock_observation = np.array([1, 2, 3, 4])
        mock_info = {}
        self.ui.env.reset.return_value = (mock_observation, mock_info)
        
        self.ui.reset_game()
        
        # Überprüfe ob env.reset() aufgerufen wurde
        self.ui.env.reset.assert_called_once()
        
        # Überprüfe ob die Werte korrekt gesetzt wurden
        np.testing.assert_array_equal(self.ui.observation, mock_observation)
        self.assertEqual(self.ui.total_reward, 0)
        self.assertEqual(self.ui.episode_steps, 0)
    
    def test_get_rl_action_with_model(self):
        """Testet get_rl_action mit geladenem Modell"""
        # Mock für das Modell
        mock_model = MagicMock()
        mock_action = 1
        mock_model.predict.return_value = (mock_action, None)
        self.ui.model = mock_model
        
        # Mock für observation
        self.ui.observation = np.array([1, 2, 3, 4])
        
        action = self.ui.get_rl_action()
        
        # Überprüfe ob model.predict aufgerufen wurde
        mock_model.predict.assert_called_once_with(self.ui.observation, deterministic=True)
        
        # Überprüfe ob die richtige Aktion zurückgegeben wurde
        self.assertEqual(action, mock_action)
    
    def test_get_rl_action_without_model(self):
        """Testet get_rl_action ohne Modell (Fallback)"""
        # Kein Modell geladen
        self.ui.model = None
        
        # Mock für np.random.randint
        expected_action = 2
        self.mock_numpy.random.randint.return_value = expected_action
        
        action = self.ui.get_rl_action()
        
        # Überprüfe ob np.random.randint aufgerufen wurde
        self.mock_numpy.random.randint.assert_called_once_with(0, 3)
        
        # Überprüfe ob die richtige Aktion zurückgegeben wurde
        self.assertEqual(action, expected_action)
    
    def test_draw_field(self):
        """Testet die draw_field Methode"""
        self.ui.draw_field()
        
        # Überprüfe ob das Fenster gefüllt wurde
        self.ui.window.fill.assert_called_once_with(self.ui.BLACK)
        
        # Überprüfe ob die Linien gezeichnet wurden
        expected_line_calls = [
            # Mittellinie
            unittest.mock.call(self.ui.window, self.ui.WHITE, 
                              [300, 0], [300, 400], 1),
            # Seitenlinien
            unittest.mock.call(self.ui.window, self.ui.WHITE, 
                              [8, 0], [8, 400], 1),
            unittest.mock.call(self.ui.window, self.ui.WHITE, 
                              [592, 0], [592, 400], 1)
        ]
        
        self.mock_draw.line.assert_has_calls(expected_line_calls)
        
        # Überprüfe ob der mittlere Kreis gezeichnet wurde
        self.mock_draw.circle.assert_called_once_with(
            self.ui.window, self.ui.WHITE, [300, 200], 70, 1
        )
    
    def test_draw_ball(self):
        """Testet die draw_ball Methode"""
        # Setze Ball-Position
        self.ui.env.game.ball_pos = [100, 150]
        
        self.ui.draw_ball()
        
        # Überprüfe ob der Ball gezeichnet wurde
        self.mock_draw.circle.assert_called_once_with(
            self.ui.window, self.ui.ORANGE, [100, 150], 20, 0
        )
    
    def test_draw_paddles(self):
        """Testet die draw_paddles Methode"""
        # Setze Paddle-Positionen
        self.ui.env.game.paddle1_pos = [10, 200]
        self.ui.env.game.paddle2_pos = [590, 200]
        
        self.ui.draw_paddles()
        
        # Überprüfe ob beide Paddles gezeichnet wurden
        self.assertEqual(self.mock_draw.polygon.call_count, 2)
    
    def test_draw_scores(self):
        """Testet die draw_scores Methode"""
        # Setze Scores
        self.ui.env.game.l_score = 5
        self.ui.env.game.r_score = 3
        
        # Mock für Font und Render
        mock_font = MagicMock()
        mock_label1 = MagicMock()
        mock_label2 = MagicMock()
        mock_font.render.side_effect = [mock_label1, mock_label2]
        self.mock_font.SysFont.return_value = mock_font
        
        self.ui.draw_scores()
        
        # Überprüfe ob die Fonts erstellt wurden
        self.assertEqual(self.mock_font.SysFont.call_count, 1)
        
        # Überprüfe ob die Labels gerendert wurden (human_vs_ai Modus)
        # Da opponent_model nicht None ist, wird "AI (Modell)" angezeigt
        expected_render_calls = [
            unittest.mock.call("AI (Modell): 5", 1, self.ui.GREEN),
            unittest.mock.call("Mensch: 3", 1, self.ui.BLUE)
        ]
        mock_font.render.assert_has_calls(expected_render_calls)
        
        # Überprüfe ob die Labels auf das Fenster gezeichnet wurden
        self.ui.window.blit.assert_has_calls([
            unittest.mock.call(mock_label1, (50, 20)),
            unittest.mock.call(mock_label2, (470, 20))
        ])
    
    def test_draw_info(self):
        """Testet die draw_info Methode"""
        # Setze Statistiken
        self.ui.episodes_played = 10
        self.ui.total_wins = 7
        self.ui.total_reward = 150.5
        self.ui.episode_steps = 500
        
        # Mock für Font und Render
        mock_font = MagicMock()
        mock_labels = [MagicMock() for _ in range(5)]
        mock_font.render.side_effect = mock_labels
        self.mock_font.SysFont.return_value = mock_font
        
        self.ui.draw_info()
        
        # Überprüfe ob die Fonts erstellt wurden
        self.assertEqual(self.mock_font.SysFont.call_count, 1)
        
        # Überprüfe ob die Labels gerendert wurden
        expected_render_calls = [
            unittest.mock.call("Reward: 150.50", 1, self.ui.BLUE),
            unittest.mock.call("Schritte: 500", 1, self.ui.BLUE),
            unittest.mock.call("Episoden: 10", 1, self.ui.BLUE),
            unittest.mock.call("Gewinnrate: 70.0%", 1, self.ui.BLUE),
            unittest.mock.call("Leertaste: Pause, R: Reset, Q: Beenden", 1, self.ui.WHITE)
        ]
        mock_font.render.assert_has_calls(expected_render_calls)
    
    def test_draw(self):
        """Testet die draw Methode"""
        # Mock für die einzelnen draw-Methoden
        with patch.object(self.ui, 'draw_field') as mock_draw_field, \
             patch.object(self.ui, 'draw_ball') as mock_draw_ball, \
             patch.object(self.ui, 'draw_paddles') as mock_draw_paddles, \
             patch.object(self.ui, 'draw_scores') as mock_draw_scores, \
             patch.object(self.ui, 'draw_info') as mock_draw_info:
            
            self.ui.draw()
            
            # Überprüfe ob alle draw-Methoden aufgerufen wurden
            mock_draw_field.assert_called_once()
            mock_draw_ball.assert_called_once()
            mock_draw_paddles.assert_called_once()
            mock_draw_scores.assert_called_once()
            mock_draw_info.assert_called_once()
    
    def test_handle_events_quit(self):
        """Testet handle_events mit QUIT Event"""
        # Mock für pygame.event.get()
        mock_quit_event = MagicMock()
        mock_quit_event.type = QUIT
        self.mock_event.get.return_value = [mock_quit_event]
        
        result = self.ui.handle_events()
        
        # Überprüfe ob True zurückgegeben wird
        self.assertTrue(result)
    
    def test_handle_events_space_key(self):
        """Testet handle_events mit SPACE-Taste"""
        # Mock für pygame.event.get()
        mock_keydown_event = MagicMock()
        mock_keydown_event.type = KEYDOWN
        mock_keydown_event.key = K_SPACE
        self.mock_event.get.return_value = [mock_keydown_event]
        
        result = self.ui.handle_events()
        
        # Überprüfe ob der Pause-Status umgeschaltet wurde
        self.assertTrue(self.ui.paused)
        # Überprüfe ob False zurückgegeben wird
        self.assertFalse(result)
    
    def test_handle_events_r_key(self):
        """Testet handle_events mit R-Taste"""
        # Mock für pygame.event.get()
        mock_keydown_event = MagicMock()
        mock_keydown_event.type = KEYDOWN
        mock_keydown_event.key = K_r
        
        # Mock für reset_game
        with patch.object(self.ui, 'reset_game') as mock_reset_game:
            self.mock_event.get.return_value = [mock_keydown_event]
            
            result = self.ui.handle_events()
            
            # Überprüfe ob reset_game aufgerufen wurde
            mock_reset_game.assert_called_once()
            # Überprüfe ob False zurückgegeben wird
            self.assertFalse(result)
    
    def test_handle_events_q_key(self):
        """Testet handle_events mit Q-Taste"""
        # Mock für pygame.event.get()
        mock_keydown_event = MagicMock()
        mock_keydown_event.type = KEYDOWN
        mock_keydown_event.key = K_q
        self.mock_event.get.return_value = [mock_keydown_event]
        
        result = self.ui.handle_events()
        
        # Überprüfe ob True zurückgegeben wird
        self.assertTrue(result)
    
    def test_handle_events_no_events(self):
        """Testet handle_events ohne Events"""
        # Mock für pygame.event.get()
        self.mock_event.get.return_value = []
        
        result = self.ui.handle_events()
        
        # Überprüfe ob False zurückgegeben wird
        self.assertFalse(result)
    
    def test_update_game_paused(self):
        """Testet update_game wenn das Spiel pausiert ist"""
        self.ui.paused = True
        
        # Mock für get_rl_action und env.step()
        with patch.object(self.ui, 'get_rl_action') as mock_get_action, \
             patch.object(self.ui.env, 'step') as mock_step:
            
            self.ui.update_game()
            
            # Überprüfe ob get_rl_action NICHT aufgerufen wurde
            mock_get_action.assert_not_called()
            # Überprüfe ob env.step() NICHT aufgerufen wurde
            mock_step.assert_not_called()
    
    def test_update_game_not_paused(self):
        """Testet update_game wenn das Spiel nicht pausiert ist"""
        self.ui.paused = False
        self.ui.model = MagicMock()  # Setze ein Mock-Modell
        self.ui.auto_play = True  # Aktiviere auto_play

        # Mock für env.game.r_score und env.max_score als echte Werte
        self.ui.env.game.r_score = 5
        self.ui.env.max_score = 10

        # Mock für env.reset() um den ValueError zu vermeiden
        mock_observation = np.array([1, 2, 3, 4])
        mock_info = {}
        
        # Mock für get_rl_action und env.step()
        mock_reward = 0.5
        mock_terminated = False
        mock_truncated = False
        mock_info = {}
        
        with patch.object(self.ui.env, 'reset', return_value=(mock_observation, mock_info)), \
             patch.object(self.ui, 'get_rl_action', return_value=1), \
             patch.object(self.ui.env, 'step', return_value=(mock_observation, mock_reward, mock_terminated, mock_truncated, mock_info)):
            # Mock für env.game.update()
            with patch.object(self.ui.env.game, 'update') as mock_update:
                self.ui.update_game()

                # Überprüfe ob get_rl_action aufgerufen wurde
                self.ui.get_rl_action.assert_called_once()

                # Überprüfe ob game.update() aufgerufen wurde
                mock_update.assert_called_once()

                # Überprüfe ob episode_steps erhöht wurde
                self.assertEqual(self.ui.episode_steps, 1)
                
                # Überprüfe ob total_reward aktualisiert wurde
                self.assertEqual(self.ui.total_reward, 0.5)
    
    def test_update_game_episode_done(self):
        """Testet update_game wenn eine Episode beendet ist"""
        self.ui.paused = False
        self.ui.episodes_played = 5
        
        # Mock für get_rl_action und env.step()
        mock_action = 1
        mock_observation = np.array([1, 2, 3, 4])
        mock_reward = 1.0
        mock_terminated = True
        mock_truncated = False
        mock_info = {}
        
        # Mock für env.game.r_score und env.max_score
        self.ui.env.game.r_score = 11
        self.ui.env.max_score = 10
        
        with patch.object(self.ui, 'get_rl_action', return_value=mock_action), \
             patch.object(self.ui.env, 'step', return_value=(mock_observation, mock_reward, mock_terminated, mock_truncated, mock_info)), \
             patch.object(self.ui, 'reset_game') as mock_reset_game:
            
            self.ui.update_game()
            
            # Überprüfe ob reset_game aufgerufen wurde
            mock_reset_game.assert_called_once()
            
            # Überprüfe ob die Statistiken aktualisiert wurden
            self.assertEqual(self.ui.episodes_played, 6)
            self.assertEqual(self.ui.total_wins, 1)
    
    def test_run_loop_exit(self):
        """Testet die run Methode mit Exit"""
        # Mock für handle_events, die True zurückgibt (Exit)
        with patch.object(self.ui, 'handle_events', return_value=True), \
             patch.object(self.ui, 'draw') as mock_draw, \
             patch.object(self.ui, 'update_game') as mock_update_game, \
             patch.object(self.ui, 'reset_game') as mock_reset_game:
            
            self.ui.run()
            
            # Überprüfe ob handle_events aufgerufen wurde
            self.ui.handle_events.assert_called_once()
            
            # Überprüfe ob draw und update_game NICHT aufgerufen wurden (da Exit)
            mock_draw.assert_not_called()
            mock_update_game.assert_not_called()
            
            # Überprüfe ob pygame beendet wurde
            self.mock_display.quit.assert_called_once()
            self.mock_pygame.quit.assert_called_once()
            self.mock_sys.exit.assert_called_once()
    
    def test_run_loop_normal(self):
        """Testet die run Methode im normalen Spielablauf"""
        # Mock für handle_events, die False zurückgibt (kein Exit)
        with patch.object(self.ui, 'handle_events', return_value=False), \
             patch.object(self.ui, 'draw') as mock_draw, \
             patch.object(self.ui, 'update_game') as mock_update_game, \
             patch.object(self.ui, 'reset_game') as mock_reset_game:
            
            # Mock für die Hauptschleife - nur einmal durchlaufen
            with patch.object(self.ui, 'handle_events', side_effect=[False, True]):
                self.ui.run()
                
                # Überprüfe ob draw und update_game aufgerufen wurden
                mock_draw.assert_called_once()
                mock_update_game.assert_called_once()
    
    def test_color_constants(self):
        """Testet ob die Farbkonstanten korrekt definiert sind"""
        self.assertEqual(self.ui.WHITE, (255, 255, 255))
        self.assertEqual(self.ui.ORANGE, (255, 140, 0))
        self.assertEqual(self.ui.GREEN, (0, 255, 0))
        self.assertEqual(self.ui.BLACK, (0, 0, 0))
        self.assertEqual(self.ui.YELLOW, (255, 255, 0))
        self.assertEqual(self.ui.RED, (255, 0, 0))
        self.assertEqual(self.ui.BLUE, (0, 0, 255))
    
    def test_game_constants(self):
        """Testet ob die Spielkonstanten korrekt berechnet sind"""
        self.assertEqual(self.ui.HALF_PAD_WIDTH, 4)  # 8 // 2
        self.assertEqual(self.ui.HALF_PAD_HEIGHT, 40)  # 80 // 2


if __name__ == '__main__':
    unittest.main()

