#!/usr/bin/env python3
"""
Hauptdatei für das refaktorierte Pong-Spiel
"""

import argparse
import sys
from pong_ui import PongUI
from pong_rl_ui import PongRLUI


def main():
    """Hauptfunktion zum Starten des Spiels"""
    parser = argparse.ArgumentParser(description="Pong-Spiel mit verschiedenen Spielmodi")
    parser.add_argument("--mode", choices=["human_vs_human", "human_vs_ai", "ai_vs_ai"], 
                       default="human_vs_human", help="Spielmodus auswählen")
    parser.add_argument("--model", default="pong_agent_final", 
                       help="Pfad zum RL-Modell für AI-Spieler")
    parser.add_argument("--opponent-model", default=None,
                       help="Pfad zum RL-Modell für den Gegner (optional)")
    
    args = parser.parse_args()
    
    print("Pong-Spiel wird gestartet...")
    print(f"Spielmodus: {args.mode}")
    
    if args.mode == "human_vs_human":
        print("Steuerung:")
        print("  Paddle 1 (links): Z (hoch), S (runter)")
        print("  Paddle 2 (rechts): Pfeil hoch, Pfeil runter")
        print("  Beenden: Fenster schließen")
        print()
        
        ui = PongUI()
        ui.run()
        
    elif args.mode == "human_vs_ai":
        print("Steuerung:")
        print("  Mensch (Paddle 2, rechts): Pfeil hoch, Pfeil runter")
        print("  AI (Paddle 1, links): Automatisch gesteuert")
        print("  Beenden: Fenster schließen oder Q")
        print("  Pause: Leertaste")
        print("  Neues Spiel: R")
        print()
        
        # Für human_vs_ai: model_path wird als opponent_model_path verwendet
        # opponent_model_path wird ignoriert (kann None sein)
        ui = PongRLUI(model_path=args.model, opponent_model_path=None)
        ui.auto_play = False  # Mensch steuert Paddle 2
        ui.run()
        
    elif args.mode == "ai_vs_ai":
        print("AI gegen AI Modus:")
        print("  Beide Paddles werden von AI gesteuert")
        print("  Beenden: Fenster schließen")
        print("  Pause: Leertaste")
        print("  Neues Spiel: R")
        print()
        
        ui = PongRLUI(model_path=args.model, opponent_model_path=args.opponent_model)
        ui.auto_play = True
        ui.run()


if __name__ == "__main__":
    main()
