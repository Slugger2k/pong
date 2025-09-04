import pygame
import sys
from pygame import *
from game_logic import PongGame
from config_manager import get_config


class PongUI:
    """UI-Komponente für das Pong-Spiel"""
    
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
        
        self.fps = pygame.time.Clock()
        
        # Farben
        self.WHITE = (255, 255, 255)
        self.ORANGE = (255, 140, 0)
        self.GREEN = (0, 255, 0)
        self.BLACK = (0, 0, 0)
        self.YELLOW = (255, 255, 0)
        
        # Spielkonstanten
        self.BALL_RADIUS = 20
        self.PAD_WIDTH = 8
        self.PAD_HEIGHT = 80
        self.HALF_PAD_WIDTH = self.PAD_WIDTH // 2
        self.HALF_PAD_HEIGHT = self.PAD_HEIGHT // 2
        
        # Fenster erstellen
        self.window = pygame.display.set_mode((self.width, self.height), 0, 32)
        pygame.display.set_caption("Pong - Mensch vs Mensch")
        
        # Game Logic
        self.game = PongGame(self.width, self.height)
        
        # FPS-Zähler
        self.fps_counter = 0
        self.fps_timer = 0
        self.current_fps = 0
    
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
                          self.game.ball_pos, self.BALL_RADIUS, 0)
    
    def draw_paddles(self) -> None:
        """Zeichnet die Paddles"""
        # Paddle 1 (links)
        pygame.draw.polygon(
            self.window,
            self.GREEN,
            [
                [self.game.paddle1_pos[0] - self.HALF_PAD_WIDTH, 
                 self.game.paddle1_pos[1] - self.HALF_PAD_HEIGHT],
                [self.game.paddle1_pos[0] - self.HALF_PAD_WIDTH, 
                 self.game.paddle1_pos[1] + self.HALF_PAD_HEIGHT],
                [self.game.paddle1_pos[0] + self.HALF_PAD_WIDTH, 
                 self.game.paddle1_pos[1] + self.HALF_PAD_HEIGHT],
                [self.game.paddle1_pos[0] + self.HALF_PAD_WIDTH, 
                 self.game.paddle1_pos[1] - self.HALF_PAD_HEIGHT],
            ],
            0,
        )
        
        # Paddle 2 (rechts)
        pygame.draw.polygon(
            self.window,
            self.GREEN,
            [
                [self.game.paddle2_pos[0] - self.HALF_PAD_WIDTH, 
                 self.game.paddle2_pos[1] - self.HALF_PAD_HEIGHT],
                [self.game.paddle2_pos[0] - self.HALF_PAD_WIDTH, 
                 self.game.paddle2_pos[1] + self.HALF_PAD_HEIGHT],
                [self.game.paddle2_pos[0] + self.HALF_PAD_WIDTH, 
                 self.game.paddle2_pos[1] + self.HALF_PAD_HEIGHT],
                [self.game.paddle2_pos[0] + self.HALF_PAD_WIDTH, 
                 self.game.paddle2_pos[1] - self.HALF_PAD_HEIGHT],
            ],
            0,
        )
    
    def draw_scores(self) -> None:
        """Zeichnet die Punktestände"""
        if not self.show_score:
            return
            
        myfont1 = pygame.font.SysFont("Comic Sans MS", 20)
        label1 = myfont1.render("Spieler 1: " + str(self.game.l_score), 1, self.YELLOW)
        self.window.blit(label1, (50, 20))
        
        myfont2 = pygame.font.SysFont("Comic Sans MS", 20)
        label2 = myfont2.render("Spieler 2: " + str(self.game.r_score), 1, self.YELLOW)
        self.window.blit(label2, (470, 20))
    
    def draw_fps(self) -> None:
        """Zeichnet die FPS-Anzeige"""
        if not self.show_fps:
            return
            
        myfont = pygame.font.SysFont("Comic Sans MS", 16)
        fps_text = myfont.render(f"FPS: {self.current_fps}", 1, self.WHITE)
        self.window.blit(fps_text, (10, self.height - 30))
    
    def draw(self) -> None:
        """Zeichnet das komplette Spiel"""
        self.draw_field()
        self.draw_ball()
        self.draw_paddles()
        self.draw_scores()
        self.draw_fps()
    
    def handle_keydown(self, event) -> None:
        """Behandelt Tastendruck-Events"""
        if event.key == K_UP:
            self.game.set_paddle2_velocity(-8)
        elif event.key == K_DOWN:
            self.game.set_paddle2_velocity(8)
        elif event.key == K_z:
            self.game.set_paddle1_velocity(-8)
        elif event.key == K_s:
            self.game.set_paddle1_velocity(8)
    
    def handle_keyup(self, event) -> None:
        """Behandelt Tastenloslassen-Events"""
        if event.key in (K_z, K_s):
            self.game.set_paddle1_velocity(0)
        elif event.key in (K_UP, K_DOWN):
            self.game.set_paddle2_velocity(0)
    
    def handle_events(self) -> bool:
        """Behandelt alle Events und gibt True zurück, wenn das Spiel beendet werden soll"""
        for event in pygame.event.get():
            if event.type == KEYDOWN:
                self.handle_keydown(event)
            elif event.type == KEYUP:
                self.handle_keyup(event)
            elif event.type == QUIT:
                return True
        return False
    
    def run(self) -> None:
        """Hauptspielschleife"""
        while True:
            # Events behandeln
            if self.handle_events():
                break
            
            # Game Logic aktualisieren
            self.game.update()
            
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
    ui = PongUI()
    ui.run()
