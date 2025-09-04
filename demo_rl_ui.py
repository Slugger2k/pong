#!/usr/bin/env python3
"""
Demo-UI für das Pong-Spiel mit RL-Agent (ohne trainiertes Modell)
"""

import pygame
import sys
import numpy as np
from pygame import *
from pong_env import PongEnv
from config_manager import get_config


class PongDemoUI:
    """Demo-UI-Komponente für das Pong-Spiel mit zufälligem Agent"""
    
    def __init__(self, width: int = None, height: int = None):
        pygame.init()
        
        # Konfiguration laden
        config = get_config()
        ui_config = config.get_ui_config()
        
        # UI-Einstellungen aus Konfiguration verwenden
        self.width = width or ui_config.get('window_width', 600)
        self.height = height or ui_config.get('window_height', 400)
        self.target_fps = ui_config.get('fps', 60)
        self.show_fps = ui_config.get('show_fps', True)
        self.show_score = ui_config.get('show_score', True)
        self.show_algorithm = ui_config.get('show_algorithm', True)
        
        self.fps = pygame.time.Clock()
        
        # Farben
        self.WHITE = (255, 255, 255)
        self.ORANGE = (255, 140, 0)
        self.GREEN = (0, 255, 0)
        self.BLACK = (0, 0, 0)
        self.YELLOW = (255, 255, 0)
        self.RED = (255, 0, 0)
        self.BLUE = (0, 0, 255)
        
        # Spielkonstanten
        self.BALL_RADIUS = 20
        self.PAD_WIDTH = 8
        self.PAD_HEIGHT = 80
        self.HALF_PAD_WIDTH = self.PAD_WIDTH // 2
        self.HALF_PAD_HEIGHT = self.PAD_HEIGHT // 2
        
        # Fenster erstellen
        self.window = pygame.display.set_mode((self.width, self.height), 0, 32)
        pygame.display.set_caption("Pong - Demo: Scripted AI vs Zufälliger Agent")
        
        # Umgebung erstellen
        self.env = PongEnv(self.width, self.height)
        self.observation = None
        self.total_reward = 0
        self.episode_steps = 0
        
        # Spielmodus
        self.auto_play = True
        self.paused = False
        
        # Statistiken
        self.episodes_played = 0
        self.total_wins = 0
        
        # FPS-Zähler
        self.fps_counter = 0
        self.fps_timer = 0
        self.current_fps = 0
        
        print("Demo-Modus: Zufälliger Agent spielt gegen einfache AI")
        
    def reset_game(self):
        """Setzt das Spiel zurück"""
        self.observation, _ = self.env.reset()
        self.total_reward = 0
        self.episode_steps = 0
        
    def get_random_action(self):
        """Holt eine zufällige Aktion (Demo-Modus)"""
        return np.random.randint(0, 3)
    
    def draw_field(self) -> None:
        """Zeichnet das Spielfeld"""
        self.window.fill(self.BLACK)
        
        # Mittellinie
        pygame.draw.line(self.window, self.WHITE, 
                        [self.width // 2, 0], [self.width // 2, self.height], 1)
        
        # Seitenlinien
        pygame.draw.line(self.window, self.WHITE, 
                        [self.PAD_WIDTH, 0], [self.PAD_WIDTH, self.height], 1)
        pygame.draw.line(self.window, self.WHITE, 
                        [self.width - self.PAD_WIDTH, 0], 
                        [self.width - self.PAD_WIDTH, self.height], 1)
        
        # Mittlerer Kreis
        pygame.draw.circle(self.window, self.WHITE, 
                          [self.width // 2, self.height // 2], 70, 1)
    
    def draw_ball(self) -> None:
        """Zeichnet den Ball"""
        pygame.draw.circle(self.window, self.ORANGE, 
                          self.env.game.ball_pos, self.BALL_RADIUS, 0)
    
    def draw_paddles(self) -> None:
        """Zeichnet die Paddles"""
        # Paddle 1 (links) - AI (grün)
        pygame.draw.polygon(
            self.window,
            self.GREEN,
            [
                [self.env.game.paddle1_pos[0] - self.HALF_PAD_WIDTH, 
                 self.env.game.paddle1_pos[1] - self.HALF_PAD_HEIGHT],
                [self.env.game.paddle1_pos[0] - self.HALF_PAD_WIDTH, 
                 self.env.game.paddle1_pos[1] + self.HALF_PAD_HEIGHT],
                [self.env.game.paddle1_pos[0] + self.HALF_PAD_WIDTH, 
                 self.env.game.paddle1_pos[1] + self.HALF_PAD_HEIGHT],
                [self.env.game.paddle1_pos[0] + self.HALF_PAD_WIDTH, 
                 self.env.game.paddle1_pos[1] - self.HALF_PAD_HEIGHT],
            ],
            0,
        )
        
        # Paddle 2 (rechts) - Zufälliger Agent (blau)
        pygame.draw.polygon(
            self.window,
            self.BLUE,
            [
                [self.env.game.paddle2_pos[0] - self.HALF_PAD_WIDTH, 
                 self.env.game.paddle2_pos[1] - self.HALF_PAD_HEIGHT],
                [self.env.game.paddle2_pos[0] - self.HALF_PAD_WIDTH, 
                 self.env.game.paddle2_pos[1] + self.HALF_PAD_HEIGHT],
                [self.env.game.paddle2_pos[0] + self.HALF_PAD_WIDTH, 
                 self.env.game.paddle2_pos[1] + self.HALF_PAD_HEIGHT],
                [self.env.game.paddle2_pos[0] + self.HALF_PAD_WIDTH, 
                 self.env.game.paddle2_pos[1] - self.HALF_PAD_HEIGHT],
            ],
            0,
        )
    
    def draw_scores(self) -> None:
        """Zeichnet die Punktestände"""
        if not self.show_score:
            return
            
        myfont = pygame.font.SysFont("Comic Sans MS", 20)
        
        # Demo-Modus: Scripted AI vs Zufälliger Agent
        label1 = myfont.render(f"Scripted AI: {self.env.game.l_score}", 1, self.GREEN)
        self.window.blit(label1, (50, 20))
        
        # Zufälliger Agent Score (blau)
        label2 = myfont.render(f"Zufälliger Agent: {self.env.game.r_score}", 1, self.BLUE)
        self.window.blit(label2, (470, 20))
    
    def draw_fps(self) -> None:
        """Zeichnet die FPS-Anzeige"""
        if not self.show_fps:
            return
            
        myfont = pygame.font.SysFont("Comic Sans MS", 16)
        fps_text = myfont.render(f"FPS: {self.current_fps}", 1, self.WHITE)
        self.window.blit(fps_text, (10, self.height - 30))
    
    def draw_algorithm_info(self) -> None:
        """Zeichnet die Algorithmus-Information"""
        if not self.show_algorithm:
            return
            
        myfont = pygame.font.SysFont("Comic Sans MS", 16)
        algorithm_text = myfont.render("Algorithmus: Zufälliger Agent (Demo)", 1, self.YELLOW)
        self.window.blit(algorithm_text, (10, 50))
    
    def draw_info(self) -> None:
        """Zeichnet zusätzliche Informationen"""
        myfont = pygame.font.SysFont("Comic Sans MS", 16)
        
        # Reward
        reward_text = myfont.render(f"Reward: {self.total_reward:.2f}", 1, self.YELLOW)
        self.window.blit(reward_text, (10, self.height - 80))
        
        # Schritte
        steps_text = myfont.render(f"Schritte: {self.episode_steps}", 1, self.YELLOW)
        self.window.blit(steps_text, (10, self.height - 60))
        
        # Episoden
        episodes_text = myfont.render(f"Episoden: {self.episodes_played}", 1, self.YELLOW)
        self.window.blit(episodes_text, (10, self.height - 40))
        
        # Gewinnrate
        if self.episodes_played > 0:
            win_rate = self.total_wins / self.episodes_played
            win_rate_text = myfont.render(f"Gewinnrate: {win_rate:.1%}", 1, self.YELLOW)
            self.window.blit(win_rate_text, (10, self.height - 20))
        
        # Steuerung
        controls_text = myfont.render("Leertaste: Pause, R: Reset, Q: Beenden", 1, self.WHITE)
        self.window.blit(controls_text, (self.width // 2 - 150, self.height - 20))
        
        # Demo-Info
        demo_text = myfont.render("DEMO: Zufälliger Agent", 1, self.RED)
        self.window.blit(demo_text, (self.width // 2 - 100, 50))
    
    def draw(self) -> None:
        """Zeichnet das komplette Spiel"""
        self.draw_field()
        self.draw_ball()
        self.draw_paddles()
        self.draw_scores()
        self.draw_algorithm_info()
        self.draw_info()
        self.draw_fps()
    
    def handle_events(self) -> bool:
        """Behandelt alle Events und gibt True zurück, wenn das Spiel beendet werden soll"""
        for event in pygame.event.get():
            if event.type == KEYDOWN:
                if event.key == K_SPACE:
                    self.paused = not self.paused
                elif event.key == K_r:
                    self.reset_game()
                elif event.key == K_q:
                    return True
            elif event.type == QUIT:
                return True
        return False
    
    def update_game(self):
        """Aktualisiert das Spiel"""
        if self.paused:
            return
        
        # Zufällige Aktion
        action = self.get_random_action()
        
        # Schritt in der Umgebung
        self.observation, reward, terminated, truncated, _ = self.env.step(action)
        self.total_reward += reward
        self.episode_steps += 1
        
        # Prüfe ob Episode beendet
        if terminated or truncated:
            self.episodes_played += 1
            if self.env.game.r_score >= self.env.max_score:
                self.total_wins += 1
                print(f"Episode {self.episodes_played}: Zufälliger Agent gewinnt! "
                      f"Score: {self.env.game.l_score}-{self.env.game.r_score}, "
                      f"Reward: {self.total_reward:.2f}")
            else:
                print(f"Episode {self.episodes_played}: Scripted gewinnt! "
                      f"Score: {self.env.game.l_score}-{self.env.game.r_score}, "
                      f"Reward: {self.total_reward:.2f}")
            
            # Neue Episode starten
            self.reset_game()
    
    def run(self) -> None:
        """Hauptspielschleife"""
        self.reset_game()
        
        while True:
            # Events behandeln
            if self.handle_events():
                break
            
            # Spiel aktualisieren
            self.update_game()
            
            # UI zeichnen
            self.draw()
            
            # Display aktualisieren
            pygame.display.update()
            
            # FPS berechnen und begrenzen
            self.fps_counter += 1
            self.fps_timer += self.fps.get_time()
            
            if self.fps_timer >= 1000:  # Jede Sekunde
                self.current_fps = self.fps_counter
                self.fps_counter = 0
                self.fps_timer = 0
            
            self.fps.tick(self.target_fps)
        
        # Aufräumen
        pygame.display.quit()
        pygame.quit()
        sys.exit()


if __name__ == "__main__":
    ui = PongDemoUI()
    ui.run()
