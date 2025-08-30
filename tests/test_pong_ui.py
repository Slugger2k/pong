#!/usr/bin/env python3
"""
Tests für pong_ui.py
"""

import unittest
import sys
import os
from unittest.mock import patch, MagicMock, Mock
import pygame
from pygame import *

# Füge das Hauptverzeichnis zum Python-Pfad hinzu
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pong_ui import PongUI


class TestPongUI(unittest.TestCase):
    """Test-Klasse für pong_ui.py"""
    
    def setUp(self):
        """Setzt Test-Umgebung auf"""
        # Mock pygame vor dem Import
        self.pygame_patcher = patch('pong_ui.pygame')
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
        self.sys_patcher = patch('pong_ui.sys')
        self.mock_sys = self.sys_patcher.start()
        
        # Mock für game_logic
        self.game_logic_patcher = patch('pong_ui.PongGame')
        self.mock_game_logic = self.game_logic_patcher.start()
        
        # Erstelle UI-Instanz
        self.ui = PongUI()
        
    def tearDown(self):
        """Räumt Test-Umgebung auf"""
        self.pygame_patcher.stop()
        self.sys_patcher.stop()
        self.game_logic_patcher.stop()
    
    def test_pong_ui_initialization(self):
        """Testet die Initialisierung der PongUI"""
        # Überprüfe ob pygame.init() aufgerufen wurde
        self.mock_pygame.init.assert_called_once()

        # Überprüfe ob das Fenster erstellt wurde
        self.mock_display.set_mode.assert_called_once_with((600, 400), 0, 32)
        self.mock_display.set_caption.assert_called_once_with("Pong - Mensch vs Mensch")

        # Überprüfe ob die Game Logic erstellt wurde
        self.mock_game_logic.assert_called_once_with(600, 400)
        
        # Überprüfe Standardwerte
        self.assertEqual(self.ui.width, 600)
        self.assertEqual(self.ui.height, 400)
        self.assertEqual(self.ui.BALL_RADIUS, 20)
        self.assertEqual(self.ui.PAD_WIDTH, 8)
        self.assertEqual(self.ui.PAD_HEIGHT, 80)
    
    def test_pong_ui_custom_dimensions(self):
        """Testet PongUI mit benutzerdefinierten Dimensionen"""
        # Erstelle neue UI mit anderen Dimensionen
        custom_ui = PongUI(800, 600)
        
        # Überprüfe ob die Dimensionen korrekt gesetzt wurden
        self.assertEqual(custom_ui.width, 800)
        self.assertEqual(custom_ui.height, 600)
        
        # Überprüfe ob das Fenster mit den neuen Dimensionen erstellt wurde
        self.mock_display.set_mode.assert_called_with((800, 600), 0, 32)
    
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
        self.ui.game.ball_pos = [100, 150]
        
        self.ui.draw_ball()
        
        # Überprüfe ob der Ball gezeichnet wurde
        self.mock_draw.circle.assert_called_once_with(
            self.ui.window, self.ui.ORANGE, [100, 150], 20, 0
        )
    
    def test_draw_paddles(self):
        """Testet die draw_paddles Methode"""
        # Setze Paddle-Positionen
        self.ui.game.paddle1_pos = [10, 200]
        self.ui.game.paddle2_pos = [590, 200]
        
        self.ui.draw_paddles()
        
        # Überprüfe ob beide Paddles gezeichnet wurden
        self.assertEqual(self.mock_draw.polygon.call_count, 2)
    
    def test_draw_scores(self):
        """Testet die draw_scores Methode"""
        # Setze Scores
        self.ui.game.l_score = 5
        self.ui.game.r_score = 3

        # Mock für Font und Render
        mock_font = MagicMock()
        mock_label1 = MagicMock()
        mock_label2 = MagicMock()
        mock_font.render.side_effect = [mock_label1, mock_label2]
        self.mock_font.SysFont.return_value = mock_font

        self.ui.draw_scores()

        # Überprüfe ob die Fonts erstellt wurden
        self.assertEqual(self.mock_font.SysFont.call_count, 2)

        # Überprüfe ob die Labels gerendert wurden
        expected_render_calls = [
            unittest.mock.call("Spieler 1: 5", 1, self.ui.YELLOW),
            unittest.mock.call("Spieler 2: 3", 1, self.ui.YELLOW)
        ]
        mock_font.render.assert_has_calls(expected_render_calls)
        
        # Überprüfe ob die Labels auf das Fenster gezeichnet wurden
        self.ui.window.blit.assert_has_calls([
            unittest.mock.call(mock_label1, (50, 20)),
            unittest.mock.call(mock_label2, (470, 20))
        ])
    
    def test_draw(self):
        """Testet die draw Methode"""
        # Mock für die einzelnen draw-Methoden
        with patch.object(self.ui, 'draw_field') as mock_draw_field, \
             patch.object(self.ui, 'draw_ball') as mock_draw_ball, \
             patch.object(self.ui, 'draw_paddles') as mock_draw_paddles, \
             patch.object(self.ui, 'draw_scores') as mock_draw_scores:
            
            self.ui.draw()
            
            # Überprüfe ob alle draw-Methoden aufgerufen wurden
            mock_draw_field.assert_called_once()
            mock_draw_ball.assert_called_once()
            mock_draw_paddles.assert_called_once()
            mock_draw_scores.assert_called_once()
    
    def test_handle_keydown(self):
        """Testet die handle_keydown Methode"""
        # Teste verschiedene Tasten
        test_cases = [
            (K_UP, 'set_paddle2_velocity', -8),
            (K_DOWN, 'set_paddle2_velocity', 8),
            (K_z, 'set_paddle1_velocity', -8),
            (K_s, 'set_paddle1_velocity', 8)
        ]
        
        for key, method_name, expected_velocity in test_cases:
            # Mock für die Game-Methode
            with patch.object(self.ui.game, method_name) as mock_method:
                # Erstelle Event
                event = MagicMock()
                event.key = key
                
                self.ui.handle_keydown(event)
                
                # Überprüfe ob die richtige Methode aufgerufen wurde
                mock_method.assert_called_once_with(expected_velocity)
    
    def test_handle_keyup(self):
        """Testet die handle_keyup Methode"""
        # Teste verschiedene Tasten
        test_cases = [
            (K_z, 'set_paddle1_velocity', 0),
            (K_s, 'set_paddle1_velocity', 0),
            (K_UP, 'set_paddle2_velocity', 0),
            (K_DOWN, 'set_paddle2_velocity', 0)
        ]
        
        for key, method_name, expected_velocity in test_cases:
            # Mock für die Game-Methode
            with patch.object(self.ui.game, method_name) as mock_method:
                # Erstelle Event
                event = MagicMock()
                event.key = key
                
                self.ui.handle_keyup(event)
                
                # Überprüfe ob die richtige Methode aufgerufen wurde
                mock_method.assert_called_once_with(expected_velocity)
    
    def test_handle_events_quit(self):
        """Testet handle_events mit QUIT Event"""
        # Mock für pygame.event.get()
        mock_quit_event = MagicMock()
        mock_quit_event.type = QUIT
        self.mock_event.get.return_value = [mock_quit_event]
        
        result = self.ui.handle_events()
        
        # Überprüfe ob True zurückgegeben wird
        self.assertTrue(result)
    
    def test_handle_events_keydown(self):
        """Testet handle_events mit KEYDOWN Event"""
        # Mock für pygame.event.get()
        mock_keydown_event = MagicMock()
        mock_keydown_event.type = KEYDOWN
        mock_keydown_event.key = K_UP
        self.mock_event.get.return_value = [mock_keydown_event]
        
        # Mock für handle_keydown
        with patch.object(self.ui, 'handle_keydown') as mock_handle_keydown:
            result = self.ui.handle_events()
            
            # Überprüfe ob handle_keydown aufgerufen wurde
            mock_handle_keydown.assert_called_once_with(mock_keydown_event)
            # Überprüfe ob False zurückgegeben wird
            self.assertFalse(result)
    
    def test_handle_events_keyup(self):
        """Testet handle_events mit KEYUP Event"""
        # Mock für pygame.event.get()
        mock_keyup_event = MagicMock()
        mock_keyup_event.type = KEYUP
        mock_keyup_event.key = K_z
        self.mock_event.get.return_value = [mock_keyup_event]
        
        # Mock für handle_keyup
        with patch.object(self.ui, 'handle_keyup') as mock_handle_keyup:
            result = self.ui.handle_events()
            
            # Überprüfe ob handle_keyup aufgerufen wurde
            mock_handle_keyup.assert_called_once_with(mock_keyup_event)
            # Überprüfe ob False zurückgegeben wird
            self.assertFalse(result)
    
    def test_handle_events_no_events(self):
        """Testet handle_events ohne Events"""
        # Mock für pygame.event.get()
        self.mock_event.get.return_value = []
        
        result = self.ui.handle_events()
        
        # Überprüfe ob False zurückgegeben wird
        self.assertFalse(result)
    
    def test_run_loop_exit(self):
        """Testet die run Methode mit Exit"""
        # Mock für handle_events, die True zurückgibt (Exit)
        with patch.object(self.ui, 'handle_events', return_value=True), \
             patch.object(self.ui, 'draw') as mock_draw, \
             patch.object(self.ui.game, 'update') as mock_update:
            
            self.ui.run()
            
            # Überprüfe ob handle_events aufgerufen wurde
            self.ui.handle_events.assert_called_once()
            
            # Überprüfe ob draw und update NICHT aufgerufen wurden (da Exit)
            mock_draw.assert_not_called()
            mock_update.assert_not_called()
            
            # Überprüfe ob pygame beendet wurde
            self.mock_display.quit.assert_called_once()
            self.mock_pygame.quit.assert_called_once()
            self.mock_sys.exit.assert_called_once()
    
    def test_run_loop_normal(self):
        """Testet die run Methode im normalen Spielablauf"""
        # Mock für handle_events, die False zurückgibt (kein Exit)
        with patch.object(self.ui, 'handle_events', return_value=False), \
             patch.object(self.ui, 'draw') as mock_draw, \
             patch.object(self.ui.game, 'update') as mock_update:
            
            # Mock für die Hauptschleife - nur einmal durchlaufen
            with patch.object(self.ui, 'handle_events', side_effect=[False, True]):
                self.ui.run()
                
                # Überprüfe ob draw und update aufgerufen wurden
                mock_draw.assert_called_once()
                mock_update.assert_called_once()
    
    def test_color_constants(self):
        """Testet ob die Farbkonstanten korrekt definiert sind"""
        self.assertEqual(self.ui.WHITE, (255, 255, 255))
        self.assertEqual(self.ui.ORANGE, (255, 140, 0))
        self.assertEqual(self.ui.GREEN, (0, 255, 0))
        self.assertEqual(self.ui.BLACK, (0, 0, 0))
        self.assertEqual(self.ui.YELLOW, (255, 255, 0))
    
    def test_game_constants(self):
        """Testet ob die Spielkonstanten korrekt berechnet sind"""
        self.assertEqual(self.ui.HALF_PAD_WIDTH, 4)  # 8 // 2
        self.assertEqual(self.ui.HALF_PAD_HEIGHT, 40)  # 80 // 2


if __name__ == '__main__':
    unittest.main()
