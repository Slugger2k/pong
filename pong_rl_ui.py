#!/usr/bin/env python3
"""
UI für das Pong-Spiel mit RL-Agent
"""

from time import sleep
import pygame
import sys
import numpy as np
from pygame import *
from stable_baselines3 import PPO, A2C, DQN
from pong_env import PongEnv
from config_manager import get_config


def load_model_with_auto_detection(model_path):
    """Lädt ein Modell und erkennt automatisch den Algorithmus"""
    try:
        # Versuche zuerst PPO
        return PPO.load(model_path)
    except Exception as e1:
        try:
            # Versuche A2C
            return A2C.load(model_path)
        except Exception as e2:
            try:
                # Versuche DQN
                return DQN.load(model_path)
            except Exception as e3:
                # Wenn alle fehlschlagen, gib den ursprünglichen Fehler zurück
                raise e1


class PongRLUI:
    """UI-Komponente für das Pong-Spiel mit RL-Agent"""
    
    def __init__(self, model_path="pong_agent_final", width: int = None, height: int = None, opponent_model_path=None):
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
        if opponent_model_path is None:
            # human_vs_ai Modus
            window_title = "Pong - Mensch vs AI"
        else:
            # ai_vs_ai Modus
            window_title = "Pong - AI vs AI"
        
        self.window = pygame.display.set_mode((self.width, self.height), 0, 32)
        pygame.display.set_caption(window_title)
        
        # Für human_vs_ai: model_path wird als opponent_model_path verwendet
        # Für ai_vs_ai: model_path für Paddle 2, opponent_model_path für Paddle 1
        if opponent_model_path is None:
            # human_vs_ai Modus: model_path wird als Gegner verwendet
            actual_opponent_model_path = model_path
            self.model = None  # Kein Modell für Paddle 2 (Mensch steuert)
            self.auto_play = False  # Mensch steuert Paddle 2
        else:
            # ai_vs_ai Modus: Beide Modelle werden geladen
            actual_opponent_model_path = opponent_model_path
            try:
                self.model = load_model_with_auto_detection(model_path)
                print(f"RL-Agent für Paddle 2 erfolgreich aus {model_path} geladen")
                self.auto_play = True  # AI steuert Paddle 2
            except Exception as e:
                print(f"Fehler beim Laden des RL-Agents für Paddle 2: {e}")
                print("Verwende zufällige Aktionen für Paddle 2...")
                self.model = None
                self.auto_play = False  # Fallback zu Mensch vs AI
        
        # Umgebung erstellen mit dem korrekten Gegner-Modell
        self.env = PongEnv(self.width, self.height, opponent_model_path=actual_opponent_model_path)
        self.observation = None
        self.total_reward = 0
        self.episode_steps = 0
        
        # Spielmodus (auto_play wird bereits oben gesetzt)
        self.paused = False
        
        # Statistiken
        self.episodes_played = 0
        self.total_wins = 0
        
        # FPS-Zähler
        self.fps_counter = 0
        self.fps_timer = 0
        self.current_fps = 0
        
        # Algorithmus-Information
        self.algorithm_info = self._get_algorithm_info()
    
    def _get_algorithm_info(self):
        """Gibt die Informationen zum Algorithmus zurück"""
        if self.model is not None:
            if isinstance(self.model, PPO):
                return "PPO"
            elif isinstance(self.model, A2C):
                return "A2C"
            elif isinstance(self.model, DQN):
                return "DQN"
        return "Kein Modell"
    
    def reset_game(self):
        """Setzt das Spiel zurück"""
        self.observation, _ = self.env.reset()
        self.total_reward = 0
        self.episode_steps = 0
        
    def get_rl_action(self):
        """Holt die Aktion vom RL-Agent"""
        if self.model is not None:
            action, _ = self.model.predict(self.observation, deterministic=True)
            return action
        else:
            # Zufällige Aktion als Fallback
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
        
        # Paddle 2 (rechts) - RL-AI (blau)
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
        
        # Spielernamen basierend auf Modus bestimmen
        if self.auto_play:
            # AI vs AI Modus
            if self.env.opponent_model is not None:
                left_player = "AI 1 (Modell)"
            else:
                left_player = "AI 1 (Scripted)"
            
            if self.model is not None:
                right_player = "AI 2 (Modell)"
            else:
                right_player = "AI 2 (Zufällig)"
        else:
            # Human vs AI Modus
            if self.env.opponent_model is not None:
                left_player = "AI (Modell)"
            else:
                left_player = "AI (Scripted)"
            right_player = "Mensch"
        
        # Linker Spieler (Paddle 1)
        label1 = myfont.render(f"{left_player}: {self.env.game.l_score}", 1, self.GREEN)
        self.window.blit(label1, (50, 20))
        
        # Rechter Spieler (Paddle 2)
        label2 = myfont.render(f"{right_player}: {self.env.game.r_score}", 1, self.BLUE)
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
        algorithm_text = myfont.render(f"Algorithmus: {self.algorithm_info}", 1, self.YELLOW)
        self.window.blit(algorithm_text, (10, 50))
    
    def draw_info(self) -> None:
        """Zeichnet zusätzliche Informationen"""
        myfont = pygame.font.SysFont("Comic Sans MS", 16)
        
        # Reward
        reward_text = myfont.render(f"Reward: {self.total_reward:.2f}", 1, self.BLUE)
        self.window.blit(reward_text, (420, self.height - 80))
        
        # Schritte
        steps_text = myfont.render(f"Schritte: {self.episode_steps}", 1, self.BLUE)
        self.window.blit(steps_text, (420, self.height - 60))
        
        # Episoden
        episodes_text = myfont.render(f"Episoden: {self.episodes_played}", 1, self.BLUE)
        self.window.blit(episodes_text, (420, self.height - 40))
        
        # Gewinnrate
        if self.episodes_played > 0:
            win_rate = self.total_wins / self.episodes_played
            win_rate_text = myfont.render(f"Gewinnrate: {win_rate:.1%}", 1, self.BLUE)
            self.window.blit(win_rate_text, (420, self.height - 20))
        
        # Steuerung
        controls_text = myfont.render("Leertaste: Pause, R: Reset, Q: Beenden", 1, self.WHITE)
        self.window.blit(controls_text, (self.width // 2 - 150, self.height - 20))
    
    def draw(self) -> None:
        """Zeichnet das komplette Spiel"""
        self.draw_field()
        self.draw_ball()
        self.draw_paddles()
        self.draw_scores()
        self.draw_algorithm_info()
        self.draw_info()
        self.draw_fps()
    
    def handle_keydown(self, event) -> None:
        """Behandelt Tastendruck-Events"""
        if event.key == K_UP:
            self.env.game.set_paddle2_velocity(-8)
        elif event.key == K_DOWN:
            self.env.game.set_paddle2_velocity(8)
    
    def handle_keyup(self, event) -> None:
        """Behandelt Tastenloslassen-Events"""
        if event.key in (K_UP, K_DOWN):
            self.env.game.set_paddle2_velocity(0)
    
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
                else:
                    self.handle_keydown(event)
            elif event.type == KEYUP:
                self.handle_keyup(event)
            elif event.type == QUIT:
                return True
        return False
    
    def update_game(self):
        """Aktualisiert das Spiel"""
        if self.paused:
            return
        
        # Gegner-AI aktualisieren (Paddle 1)
        self.env._update_opponent_paddle()
        
        # RL-Agent steuert Paddle 2 (rechts) - aber nur wenn auto_play aktiv ist
        if self.auto_play and self.model is not None:
            action = self.get_rl_action()
            if action == 1:  # Hoch
                self.env.game.set_paddle2_velocity(-8)
            elif action == 2:  # Runter
                self.env.game.set_paddle2_velocity(8)
            else:  # Nichts
                self.env.game.set_paddle2_velocity(0)
        
        # Spiel aktualisieren
        self.env.game.update()
        
        # Beobachtung und Reward aktualisieren
        self.observation, reward, terminated, truncated, info = self.env.step(action if self.auto_play and self.model is not None else 0)
        self.total_reward += reward
        
        # Schritt-Zähler erhöhen
        self.episode_steps += 1
        
        # Prüfe ob Episode beendet
        if terminated or truncated:
            sleep(3)
            self.episodes_played += 1
            if self.env.game.r_score >= self.env.max_score:
                self.total_wins += 1
                if self.auto_play:
                    print(f"Episode {self.episodes_played}: Paddle 2 AI gewinnt! "
                          f"Score: {self.env.game.l_score}-{self.env.game.r_score}")
                else:
                    print(f"Episode {self.episodes_played}: Mensch gewinnt! "
                          f"Score: {self.env.game.l_score}-{self.env.game.r_score}")
            else:
                opponent_name = "AI" if self.env.opponent_model is not None else "Scripted AI"
                if self.auto_play:
                    print(f"Episode {self.episodes_played}: Paddle 1 {opponent_name} gewinnt! "
                          f"Score: {self.env.game.l_score}-{self.env.game.r_score}")
                else:
                    print(f"Episode {self.episodes_played}: {opponent_name} gewinnt! "
                          f"Score: {self.env.game.l_score}-{self.env.game.r_score}")
            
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

