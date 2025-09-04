#!/usr/bin/env python3
"""
Unit-Tests für UI-Konfiguration
"""

import unittest
import tempfile
import os
import sys
import yaml

# Füge das Hauptverzeichnis zum Python-Pfad hinzu
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config_manager import ConfigManager


class TestUIConfig(unittest.TestCase):
    """Tests für UI-Konfiguration"""
    
    def setUp(self):
        """Test-Setup"""
        # Erstelle eine temporäre Konfigurationsdatei
        self.temp_config = tempfile.NamedTemporaryFile(mode='w', suffix='.yml', delete=False)
        
        # Test-Konfiguration
        test_config = {
            'ui': {
                'window_width': 1024,
                'window_height': 768,
                'fps': 144,
                'show_fps': False,
                'show_score': False,
                'show_algorithm': False
            },
            'general': {
                'total_timesteps': 100000
            },
            'algorithms': {
                'ppo': {
                    'learning_rate': 1e-4,
                    'network_architecture': {'pi': [64, 64], 'vf': [64, 64]}
                }
            },
            'training': {},
            'testing': {}
        }
        
        yaml.dump(test_config, self.temp_config)
        self.temp_config.close()
        
        # ConfigManager mit Test-Konfiguration erstellen
        self.config_manager = ConfigManager(self.temp_config.name)
    
    def tearDown(self):
        """Test-Cleanup"""
        # Temporäre Datei löschen
        if os.path.exists(self.temp_config.name):
            os.unlink(self.temp_config.name)
    
    def test_get_ui_config(self):
        """Test: UI-Konfiguration korrekt laden"""
        ui_config = self.config_manager.get_ui_config()
        
        self.assertEqual(ui_config['window_width'], 1024)
        self.assertEqual(ui_config['window_height'], 768)
        self.assertEqual(ui_config['fps'], 144)
        self.assertFalse(ui_config['show_fps'])
        self.assertFalse(ui_config['show_score'])
        self.assertFalse(ui_config['show_algorithm'])
    
    def test_ui_config_defaults(self):
        """Test: Standardwerte für fehlende UI-Einstellungen"""
        # Erstelle eine Konfiguration ohne UI-Abschnitt
        temp_config = tempfile.NamedTemporaryFile(mode='w', suffix='.yml', delete=False)
        minimal_config = {
            'general': {'total_timesteps': 100000},
            'algorithms': {'ppo': {'learning_rate': 1e-4}},
            'training': {},
            'testing': {}
        }
        yaml.dump(minimal_config, temp_config)
        temp_config.close()
        
        config_manager = ConfigManager(temp_config.name)
        ui_config = config_manager.get_ui_config()
        
        # Sollte ein leeres Dictionary zurückgeben
        self.assertEqual(ui_config, {})
        
        # Cleanup
        os.unlink(temp_config.name)
    
    def test_ui_config_validation(self):
        """Test: Validierung der UI-Konfiguration"""
        # Gültige Konfiguration
        self.assertTrue(self.config_manager.validate_config())
        
        # Ungültige Konfiguration (fehlende erforderliche Abschnitte)
        temp_config = tempfile.NamedTemporaryFile(mode='w', suffix='.yml', delete=False)
        invalid_config = {
            'ui': {'window_width': 800}
            # Fehlende erforderliche Abschnitte
        }
        yaml.dump(invalid_config, temp_config)
        temp_config.close()
        
        invalid_config_manager = ConfigManager(temp_config.name)
        
        with self.assertRaises(ValueError):
            invalid_config_manager.validate_config()
        
        # Cleanup
        os.unlink(temp_config.name)
    
    def test_ui_config_reload(self):
        """Test: UI-Konfiguration neu laden"""
        # Ursprüngliche Konfiguration
        original_ui_config = self.config_manager.get_ui_config()
        self.assertEqual(original_ui_config['window_width'], 1024)
        
        # Konfiguration ändern
        with open(self.temp_config.name, 'r') as f:
            config = yaml.safe_load(f)
        
        config['ui']['window_width'] = 1920
        config['ui']['window_height'] = 1080
        
        with open(self.temp_config.name, 'w') as f:
            yaml.dump(config, f)
        
        # Konfiguration neu laden
        self.config_manager.reload_config()
        
        # Überprüfen, ob Änderungen übernommen wurden
        updated_ui_config = self.config_manager.get_ui_config()
        self.assertEqual(updated_ui_config['window_width'], 1920)
        self.assertEqual(updated_ui_config['window_height'], 1080)
    
    def test_ui_config_types(self):
        """Test: Datentypen der UI-Konfiguration"""
        ui_config = self.config_manager.get_ui_config()
        
        # Überprüfe Datentypen
        self.assertIsInstance(ui_config['window_width'], int)
        self.assertIsInstance(ui_config['window_height'], int)
        self.assertIsInstance(ui_config['fps'], int)
        self.assertIsInstance(ui_config['show_fps'], bool)
        self.assertIsInstance(ui_config['show_score'], bool)
        self.assertIsInstance(ui_config['show_algorithm'], bool)


if __name__ == '__main__':
    unittest.main()
