#!/usr/bin/env python3
"""
Konfigurations-Manager für den Pong RL-Agent
"""

import yaml
import os
from typing import Dict, Any, Optional


class ConfigManager:
    """Verwaltet die Konfiguration für den Pong RL-Agent"""
    
    def __init__(self, config_path: str = "config.yml"):
        """
        Initialisiert den Konfigurations-Manager
        
        Args:
            config_path: Pfad zur Konfigurationsdatei
        """
        self.config_path = config_path
        self.config = self._load_config()
    
    def _load_config(self) -> Dict[str, Any]:
        """Lädt die Konfiguration aus der YAML-Datei"""
        if not os.path.exists(self.config_path):
            raise FileNotFoundError(f"Konfigurationsdatei nicht gefunden: {self.config_path}")
        
        try:
            with open(self.config_path, 'r', encoding='utf-8') as file:
                config = yaml.safe_load(file)
            return config
        except yaml.YAMLError as e:
            raise ValueError(f"Fehler beim Parsen der Konfigurationsdatei: {e}")
    
    def get_algorithm_config(self, algorithm_name: str) -> Dict[str, Any]:
        """
        Gibt die Konfiguration für einen spezifischen Algorithmus zurück
        
        Args:
            algorithm_name: Name des Algorithmus (ppo, a2c, dqn)
            
        Returns:
            Konfiguration für den Algorithmus
        """
        algorithm_name = algorithm_name.lower()
        if algorithm_name not in self.config.get('algorithms', {}):
            raise ValueError(f"Algorithmus '{algorithm_name}' nicht in der Konfiguration gefunden")
        
        return self.config['algorithms'][algorithm_name]
    
    def get_general_config(self) -> Dict[str, Any]:
        """Gibt die allgemeine Konfiguration zurück"""
        return self.config.get('general', {})
    
    def get_training_config(self) -> Dict[str, Any]:
        """Gibt die Training-Konfiguration zurück"""
        return self.config.get('training', {})
    
    def get_testing_config(self) -> Dict[str, Any]:
        """Gibt die Test-Konfiguration zurück"""
        return self.config.get('testing', {})
    
    def get_ui_config(self) -> Dict[str, Any]:
        """Gibt die UI-Konfiguration zurück"""
        return self.config.get('ui', {})
    
    def get_logging_config(self) -> Dict[str, Any]:
        """Gibt die Logging-Konfiguration zurück"""
        return self.config.get('logging', {})
    
    def get_environment_config(self) -> Dict[str, Any]:
        """Gibt die Umgebungs-Konfiguration zurück"""
        return self.config.get('environment', {})
    
    def get_directory(self, directory_type: str, algorithm_name: str = None) -> str:
        """
        Gibt den Pfad für ein Verzeichnis zurück
        
        Args:
            directory_type: Typ des Verzeichnisses (best_model, checkpoints, logs, tensorboard, final_models)
            algorithm_name: Name des Algorithmus (für algorithmus-spezifische Verzeichnisse)
            
        Returns:
            Verzeichnispfad
        """
        directories = self.get_general_config().get('directories', {})
        
        if directory_type not in directories:
            raise ValueError(f"Verzeichnistyp '{directory_type}' nicht in der Konfiguration gefunden")
        
        path = directories[directory_type]
        
        # Ersetze Platzhalter
        if algorithm_name:
            path = path.replace('{algorithm}', algorithm_name.lower())
        
        return path
    
    def get_algorithm_hyperparameters(self, algorithm_name: str) -> Dict[str, Any]:
        """
        Gibt die Hyperparameter für einen Algorithmus zurück
        
        Args:
            algorithm_name: Name des Algorithmus
            
        Returns:
            Hyperparameter-Dictionary
        """
        config = self.get_algorithm_config(algorithm_name)
        
        # Entferne nicht-Hyperparameter-Einträge
        hyperparams = {k: v for k, v in config.items() 
                      if k not in ['network_architecture', 'callbacks']}
        
        # Konvertiere alle numerischen Werte zu Float falls sie Strings sind
        numeric_params = [
            'learning_rate', 'gamma', 'gae_lambda', 'clip_range', 'clip_range_vf',
            'ent_coef', 'vf_coef', 'max_grad_norm', 'target_kl', 'rms_prop_eps',
            'tau', 'exploration_fraction', 'exploration_initial_eps', 'exploration_final_eps'
        ]
        
        # Entferne device aus numerischen Parametern, da es ein String ist
        if 'device' in hyperparams:
            # Stelle sicher, dass device ein gültiger Wert ist
            device = hyperparams['device']
            if device not in ['cpu', 'cuda', 'auto']:
                raise ValueError(f"Ungültiges device: {device}. Erlaubte Werte: cpu, cuda, auto")
        
        for param in numeric_params:
            if param in hyperparams:
                value = hyperparams[param]
                if isinstance(value, str):
                    try:
                        hyperparams[param] = float(value)
                    except ValueError:
                        raise ValueError(f"Ungültiger Wert für {param}: {value}")
        
        return hyperparams
    
    def get_network_architecture(self, algorithm_name: str) -> Dict[str, Any]:
        """
        Gibt die Netzwerk-Architektur für einen Algorithmus zurück
        
        Args:
            algorithm_name: Name des Algorithmus
            
        Returns:
            Netzwerk-Architektur
        """
        config = self.get_algorithm_config(algorithm_name)
        return config.get('network_architecture', {})
    
    def get_callback_config(self, algorithm_name: str) -> Dict[str, Any]:
        """
        Gibt die Callback-Konfiguration für einen Algorithmus zurück
        
        Args:
            algorithm_name: Name des Algorithmus
            
        Returns:
            Callback-Konfiguration
        """
        config = self.get_algorithm_config(algorithm_name)
        return config.get('callbacks', {})
    
    def reload_config(self):
        """Lädt die Konfiguration neu"""
        self.config = self._load_config()
    
    def validate_config(self) -> bool:
        """
        Validiert die Konfiguration
        
        Returns:
            True wenn die Konfiguration gültig ist
        """
        required_sections = ['general', 'algorithms', 'training', 'testing']
        
        for section in required_sections:
            if section not in self.config:
                raise ValueError(f"Erforderlicher Konfigurationsabschnitt fehlt: {section}")
        
        # Prüfe Algorithmen
        algorithms = self.config.get('algorithms', {})
        if not algorithms:
            raise ValueError("Keine Algorithmen in der Konfiguration definiert")
        
        for algorithm_name, algorithm_config in algorithms.items():
            if 'learning_rate' not in algorithm_config:
                raise ValueError(f"learning_rate fehlt für Algorithmus: {algorithm_name}")
            
            if 'network_architecture' not in algorithm_config:
                raise ValueError(f"network_architecture fehlt für Algorithmus: {algorithm_name}")
        
        return True
    
    def get_supported_algorithms(self) -> list:
        """Gibt eine Liste der unterstützten Algorithmen zurück"""
        return list(self.config.get('algorithms', {}).keys())
    
    def print_config_summary(self):
        """Gibt eine Zusammenfassung der Konfiguration aus"""
        print("=== Pong RL-Agent Konfiguration ===")
        print(f"Konfigurationsdatei: {self.config_path}")
        print(f"Unterstützte Algorithmen: {', '.join(self.get_supported_algorithms())}")
        
        general = self.get_general_config()
        print(f"Maximale Trainings-Schritte: {general.get('total_timesteps', 'N/A')}")
        print(f"Test-Episoden: {general.get('test_episodes', 'N/A')}")
        print(f"Maximale Punktzahl: {general.get('max_score', 'N/A')}")
        
        print("\n=== Algorithmus-Details ===")
        for algorithm_name in self.get_supported_algorithms():
            config = self.get_algorithm_config(algorithm_name)
            print(f"{algorithm_name.upper()}:")
            print(f"  Learning Rate: {config.get('learning_rate', 'N/A')}")
            print(f"  Batch Size: {config.get('batch_size', 'N/A')}")
            print(f"  Gamma: {config.get('gamma', 'N/A')}")


# Globale Konfigurations-Instanz
config_manager = ConfigManager()


def get_config() -> ConfigManager:
    """Gibt die globale Konfigurations-Instanz zurück"""
    return config_manager


def reload_config():
    """Lädt die globale Konfiguration neu"""
    global config_manager
    config_manager.reload_config()
