import random
from typing import List, Tuple


class PongGame:
    """Game Logic für das Pong-Spiel"""
    
    def __init__(self, width: int = 600, height: int = 400):
        self.width = width
        self.height = height
        self.ball_radius = 20
        self.pad_width = 8
        self.pad_height = 80
        self.half_pad_width = self.pad_width // 2
        self.half_pad_height = self.pad_height // 2
        
        # Spielzustand
        self.ball_pos = [0, 0]
        self.ball_vel = [0, 0]
        self.paddle1_pos = [0, 0]
        self.paddle2_pos = [0, 0]
        self.paddle1_vel = 0
        self.paddle2_vel = 0
        self.l_score = 0
        self.r_score = 0
        
        self.init()
    
    def ball_init(self, right: bool) -> None:
        """Initialisiert den Ball mit zufälliger Richtung"""
        self.ball_pos = [self.width // 2, self.height // 2]
        horz = random.randrange(2, 4)
        vert = random.randrange(1, 3)
        
        if not right:
            horz = -horz
            
        self.ball_vel = [horz, -vert]
    
    def init(self) -> None:
        """Initialisiert das Spiel"""
        self.paddle1_pos = [self.half_pad_width - 1, self.height // 2]
        self.paddle2_pos = [self.width + 1 - self.half_pad_width, self.height // 2]
        self.l_score = 0
        self.r_score = 0
        self.paddle1_vel = 0
        self.paddle2_vel = 0
        
        if random.randrange(0, 2) == 0:
            self.ball_init(True)
        else:
            self.ball_init(False)
    
    def update_paddle_positions(self) -> None:
        """Aktualisiert die Positionen der Paddles basierend auf ihrer Geschwindigkeit"""
        # Paddle 1
        new_pos = self.paddle1_pos[1] + self.paddle1_vel
        if new_pos >= self.half_pad_height and new_pos <= self.height - self.half_pad_height:
            self.paddle1_pos[1] = new_pos
        
        # Paddle 2
        new_pos = self.paddle2_pos[1] + self.paddle2_vel
        if new_pos >= self.half_pad_height and new_pos <= self.height - self.half_pad_height:
            self.paddle2_pos[1] = new_pos
    
    def update_ball_position(self) -> None:
        """Aktualisiert die Ballposition"""
        self.ball_pos[0] += int(self.ball_vel[0])
        self.ball_pos[1] += int(self.ball_vel[1])
    
    def check_collisions(self) -> None:
        """Überprüft Kollisionen und aktualisiert den Spielzustand"""
        # Kollision mit oberer und unterer Wand
        if int(self.ball_pos[1]) <= self.ball_radius:
            self.ball_vel[1] = -self.ball_vel[1]
            self.ball_pos[1] = self.ball_radius  # Verhindert, dass Ball in Wand stecken bleibt
        if int(self.ball_pos[1]) >= self.height + 1 - self.ball_radius:
            self.ball_vel[1] = -self.ball_vel[1]
            self.ball_pos[1] = self.height - self.ball_radius  # Verhindert, dass Ball in Wand stecken bleibt
        
        # Kollision mit Paddle 1 (links)
        paddle1_left = self.paddle1_pos[0] - self.half_pad_width
        paddle1_right = self.paddle1_pos[0] + self.half_pad_width
        paddle1_top = self.paddle1_pos[1] - self.half_pad_height
        paddle1_bottom = self.paddle1_pos[1] + self.half_pad_height
        
        # Prüfe ob Ball mit Paddle 1 kollidiert
        if (self.ball_pos[0] - self.ball_radius <= paddle1_right and 
            self.ball_pos[0] + self.ball_radius >= paddle1_left and
            self.ball_pos[1] - self.ball_radius <= paddle1_bottom and
            self.ball_pos[1] + self.ball_radius >= paddle1_top and
            self.ball_vel[0] < 0):  # Ball bewegt sich nach links
            # Kollision erkannt - Ball abprallen lassen
            self.ball_vel[0] = -self.ball_vel[0]
            self.ball_vel[0] *= 1.1
            self.ball_vel[1] *= 1.1
            # Ball aus Paddle herausdrücken
            self.ball_pos[0] = paddle1_right + self.ball_radius
        elif self.ball_pos[0] <= 0:  # Ball ist durch Paddle 1 durchgegangen
            self.r_score += 1
            self.ball_init(True)
        
        # Kollision mit Paddle 2 (rechts)
        paddle2_left = self.paddle2_pos[0] - self.half_pad_width
        paddle2_right = self.paddle2_pos[0] + self.half_pad_width
        paddle2_top = self.paddle2_pos[1] - self.half_pad_height
        paddle2_bottom = self.paddle2_pos[1] + self.half_pad_height
        
        # Prüfe ob Ball mit Paddle 2 kollidiert
        if (self.ball_pos[0] - self.ball_radius <= paddle2_right and 
            self.ball_pos[0] + self.ball_radius >= paddle2_left and
            self.ball_pos[1] - self.ball_radius <= paddle2_bottom and
            self.ball_pos[1] + self.ball_radius >= paddle2_top and
            self.ball_vel[0] > 0):  # Ball bewegt sich nach rechts
            # Kollision erkannt - Ball abprallen lassen
            self.ball_vel[0] = -self.ball_vel[0]
            self.ball_vel[0] *= 1.1
            self.ball_vel[1] *= 1.1
            # Ball aus Paddle herausdrücken
            self.ball_pos[0] = paddle2_left - self.ball_radius
        elif self.ball_pos[0] >= self.width:  # Ball ist durch Paddle 2 durchgegangen
            self.l_score += 1
            self.ball_init(False)
    
    def update(self) -> None:
        """Führt einen kompletten Update-Zyklus durch"""
        self.update_paddle_positions()
        self.update_ball_position()
        self.check_collisions()
        
        # Zusätzliche Kollisionsprüfung nach der Bewegung
        # um sicherzustellen, dass der Ball nicht durch Wände geht
        if self.ball_pos[1] <= self.ball_radius:
            self.ball_pos[1] = self.ball_radius
            self.ball_vel[1] = abs(self.ball_vel[1])  # Nach unten
        elif self.ball_pos[1] >= self.height - self.ball_radius:
            self.ball_pos[1] = self.height - self.ball_radius
            self.ball_vel[1] = -abs(self.ball_vel[1])  # Nach oben
    
    def set_paddle1_velocity(self, velocity: int) -> None:
        """Setzt die Geschwindigkeit von Paddle 1"""
        self.paddle1_vel = velocity
    
    def set_paddle2_velocity(self, velocity: int) -> None:
        """Setzt die Geschwindigkeit von Paddle 2"""
        self.paddle2_vel = velocity
    
    def get_game_state(self) -> dict:
        """Gibt den aktuellen Spielzustand zurück"""
        return {
            'ball_pos': self.ball_pos.copy(),
            'paddle1_pos': self.paddle1_pos.copy(),
            'paddle2_pos': self.paddle2_pos.copy(),
            'l_score': self.l_score,
            'r_score': self.r_score
        }
    
    def is_game_over(self) -> bool:
        """Prüft ob das Spiel beendet ist (optional für zukünftige Erweiterungen)"""
        return False  # Pong läuft endlos
