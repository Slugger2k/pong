#!/usr/bin/env python3
"""
Unit-Tests für den ConfigManager
"""

import unittest
import tempfile
import os
import sys
import yaml
from unittest.mock import patch, MagicMock

# Füge das Hauptverzeichnis zum Python-Pfad hinzu
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config_manager import ConfigManager


class TestConfigManager(unittest.TestCase):
    """Tests für den ConfigManager"""

    def setUp(self):
        """Erstellt eine temporäre Konfigurationsdatei für Tests"""
        self.temp_dir = tempfile.mkdtemp()
        self.config_path = os.path.join(self.temp_dir, "test_config.yml")
        
        # Erstelle eine Test-Konfiguration
        self.test_config = {
            'general': {
                'total_timesteps': 1000000,
                'test_episodes': 5,
                'max_score': 11,
                'directories': {
                    'best_model': "./best_model_{algorithm}/",
                    'checkpoints': "./checkpoints/",
                    'logs': "./logs/",
                    'tensorboard': "./tensorboard_logs/{algorithm}/",
                    'final_models': "./"
                }
            },
            'algorithms': {
                'ppo': {
                    'learning_rate': 4e-4,
                    'n_steps': 2048,
                    'batch_size': 64,
                    'network_architecture': {
                        'pi': [64, 64],
                        'vf': [64, 64]
                    },
                    'callbacks': {
                        'eval_freq': 1000,
                        'save_freq': 5000,
                        'name_prefix': 'pong_model_ppo'
                    }
                },
                'a2c': {
                    'learning_rate': 7e-4,
                    'n_steps': 5,
                    'batch_size': 32,
                    'network_architecture': {
                        'pi': [64, 64],
                        'vf': [64, 64]
                    },
                    'callbacks': {
                        'eval_freq': 1000,
                        'save_freq': 5000,
                        'name_prefix': 'pong_model_a2c'
                    }
                }
            },
            'training': {
                'verbose': 1,
                'progress_bar': True,
                'eval_callback': {
                    'deterministic': True,
                    'render': False
                }
            },
            'testing': {
                'deterministic': True,
                'render': False
            }
        }
        
        # Schreibe Test-Konfiguration in Datei
        with open(self.config_path, 'w') as f:
            yaml.dump(self.test_config, f)

    def tearDown(self):
        """Räumt nach den Tests auf"""
        if os.path.exists(self.config_path):
            os.remove(self.config_path)
        if os.path.exists(self.temp_dir):
            os.rmdir(self.temp_dir)

    def test_init_with_valid_config(self):
        """Test der Initialisierung mit gültiger Konfiguration"""
        config_manager = ConfigManager(self.config_path)
        self.assertIsNotNone(config_manager.config)
        self.assertEqual(config_manager.config_path, self.config_path)

    def test_init_with_invalid_path(self):
        """Test der Initialisierung mit ungültigem Pfad"""
        with self.assertRaises(FileNotFoundError):
            ConfigManager("nonexistent_config.yml")

    def test_get_algorithm_config(self):
        """Test der get_algorithm_config Funktion"""
        config_manager = ConfigManager(self.config_path)
        
        # Test für gültige Algorithmen
        ppo_config = config_manager.get_algorithm_config('ppo')
        self.assertEqual(ppo_config['learning_rate'], 4e-4)
        self.assertEqual(ppo_config['batch_size'], 64)
        
        a2c_config = config_manager.get_algorithm_config('a2c')
        self.assertEqual(a2c_config['learning_rate'], 7e-4)
        self.assertEqual(a2c_config['batch_size'], 32)
        
        # Test für ungültige Algorithmen
        with self.assertRaises(ValueError):
            config_manager.get_algorithm_config('invalid')

    def test_get_general_config(self):
        """Test der get_general_config Funktion"""
        config_manager = ConfigManager(self.config_path)
        general_config = config_manager.get_general_config()
        
        self.assertEqual(general_config['total_timesteps'], 1000000)
        self.assertEqual(general_config['test_episodes'], 5)
        self.assertEqual(general_config['max_score'], 11)

    def test_get_directory(self):
        """Test der get_directory Funktion"""
        config_manager = ConfigManager(self.config_path)
        
        # Test ohne Algorithmus
        logs_dir = config_manager.get_directory('logs')
        self.assertEqual(logs_dir, "./logs/")
        
        # Test mit Algorithmus
        best_model_dir = config_manager.get_directory('best_model', 'ppo')
        self.assertEqual(best_model_dir, "./best_model_ppo/")
        
        # Test für ungültigen Verzeichnistyp
        with self.assertRaises(ValueError):
            config_manager.get_directory('invalid')

    def test_get_algorithm_hyperparameters(self):
        """Test der get_algorithm_hyperparameters Funktion"""
        config_manager = ConfigManager(self.config_path)
        hyperparams = config_manager.get_algorithm_hyperparameters('ppo')
        
        # Prüfe dass Hyperparameter enthalten sind
        self.assertIn('learning_rate', hyperparams)
        self.assertIn('batch_size', hyperparams)
        self.assertIn('n_steps', hyperparams)
        
        # Prüfe dass nicht-Hyperparameter nicht enthalten sind
        self.assertNotIn('network_architecture', hyperparams)
        self.assertNotIn('callbacks', hyperparams)

    def test_get_network_architecture(self):
        """Test der get_network_architecture Funktion"""
        config_manager = ConfigManager(self.config_path)
        network_arch = config_manager.get_network_architecture('ppo')
        
        self.assertEqual(network_arch['pi'], [64, 64])
        self.assertEqual(network_arch['vf'], [64, 64])

    def test_get_callback_config(self):
        """Test der get_callback_config Funktion"""
        config_manager = ConfigManager(self.config_path)
        callback_config = config_manager.get_callback_config('ppo')
        
        self.assertEqual(callback_config['eval_freq'], 1000)
        self.assertEqual(callback_config['save_freq'], 5000)
        self.assertEqual(callback_config['name_prefix'], 'pong_model_ppo')

    def test_get_supported_algorithms(self):
        """Test der get_supported_algorithms Funktion"""
        config_manager = ConfigManager(self.config_path)
        algorithms = config_manager.get_supported_algorithms()
        
        self.assertIn('ppo', algorithms)
        self.assertIn('a2c', algorithms)
        self.assertEqual(len(algorithms), 2)

    def test_validate_config_valid(self):
        """Test der validate_config Funktion mit gültiger Konfiguration"""
        config_manager = ConfigManager(self.config_path)
        self.assertTrue(config_manager.validate_config())

    def test_validate_config_missing_section(self):
        """Test der validate_config Funktion mit fehlendem Abschnitt"""
        # Erstelle Konfiguration ohne erforderlichen Abschnitt
        invalid_config = {
            'general': {},
            'algorithms': {}
            # 'training' und 'testing' fehlen
        }
        
        temp_config_path = os.path.join(self.temp_dir, "invalid_config.yml")
        with open(temp_config_path, 'w') as f:
            yaml.dump(invalid_config, f)
        
        config_manager = ConfigManager(temp_config_path)
        with self.assertRaises(ValueError):
            config_manager.validate_config()
        
        # Aufräumen
        os.remove(temp_config_path)

    def test_validate_config_missing_learning_rate(self):
        """Test der validate_config Funktion mit fehlender learning_rate"""
        # Erstelle Konfiguration ohne learning_rate
        invalid_config = {
            'general': {},
            'algorithms': {
                'ppo': {
                    'batch_size': 64,
                    'network_architecture': {'pi': [64, 64], 'vf': [64, 64]}
                }
            },
            'training': {},
            'testing': {}
        }
        
        temp_config_path = os.path.join(self.temp_dir, "invalid_config.yml")
        with open(temp_config_path, 'w') as f:
            yaml.dump(invalid_config, f)
        
        config_manager = ConfigManager(temp_config_path)
        with self.assertRaises(ValueError):
            config_manager.validate_config()
        
        # Aufräumen
        os.remove(temp_config_path)

    def test_case_insensitive_algorithm_names(self):
        """Test dass Algorithmus-Namen case-insensitive sind"""
        config_manager = ConfigManager(self.config_path)
        
        # Test verschiedene Schreibweisen
        ppo_config1 = config_manager.get_algorithm_config('ppo')
        ppo_config2 = config_manager.get_algorithm_config('PPO')
        ppo_config3 = config_manager.get_algorithm_config('Ppo')
        
        self.assertEqual(ppo_config1, ppo_config2)
        self.assertEqual(ppo_config1, ppo_config3)

    def test_reload_config(self):
        """Test der reload_config Funktion"""
        config_manager = ConfigManager(self.config_path)
        original_config = config_manager.config.copy()
        
        # Ändere die Konfigurationsdatei
        modified_config = self.test_config.copy()
        modified_config['general']['total_timesteps'] = 2000000
        
        with open(self.config_path, 'w') as f:
            yaml.dump(modified_config, f)
        
        # Lade Konfiguration neu
        config_manager.reload_config()
        
        # Prüfe dass die Änderung übernommen wurde
        self.assertNotEqual(original_config, config_manager.config)
        self.assertEqual(config_manager.config['general']['total_timesteps'], 2000000)

    def test_all_numeric_parameters_conversion(self):
        """Testet die Konvertierung aller numerischen Parameter"""
        # Erstelle eine Test-Konfiguration mit allen numerischen Parametern als Strings
        test_config_with_strings = {
            'general': {
                'total_timesteps': 1000000,
                'test_episodes': 10,
                'max_score': 11,
                'directories': {
                    'best_model': './best_model_{algorithm}/',
                    'checkpoints': './checkpoints/',
                    'logs': './logs/',
                    'tensorboard': './tensorboard_logs/{algorithm}/',
                    'final_models': './'
                }
            },
            'algorithms': {
                'test_algorithm': {
                    'learning_rate': '1e-3',
                    'gamma': '0.99',
                    'gae_lambda': '0.95',
                    'clip_range': '0.2',
                    'clip_range_vf': '0.2',
                    'ent_coef': '0.01',
                    'vf_coef': '0.5',
                    'max_grad_norm': '0.5',
                    'target_kl': '0.01',
                    'rms_prop_eps': '1e-5',
                    'tau': '1.0',
                    'exploration_fraction': '0.1',
                    'exploration_initial_eps': '1.0',
                    'exploration_final_eps': '0.05',
                    'device': 'cpu',
                    'network_architecture': {'pi': [64, 64], 'vf': [64, 64]},
                    'callbacks': {'eval_freq': 1000, 'save_freq': 5000}
                }
            },
            'training': {'verbose': 1, 'progress_bar': True},
            'testing': {'deterministic': True, 'render': False}
        }
        
        # Erstelle temporäre Konfigurationsdatei
        temp_file = tempfile.NamedTemporaryFile(mode='w', suffix='.yml', delete=False)
        yaml.dump(test_config_with_strings, temp_file)
        temp_file.close()
        
        try:
            config_manager = ConfigManager(temp_file.name)
            hyperparams = config_manager.get_algorithm_hyperparameters('test_algorithm')
            
            # Prüfe, dass alle numerischen Parameter zu Float konvertiert wurden
            expected_float_params = {
                'learning_rate': 1e-3,
                'gamma': 0.99,
                'gae_lambda': 0.95,
                'clip_range': 0.2,
                'clip_range_vf': 0.2,
                'ent_coef': 0.01,
                'vf_coef': 0.5,
                'max_grad_norm': 0.5,
                'target_kl': 0.01,
                'rms_prop_eps': 1e-5,
                'tau': 1.0,
                'exploration_fraction': 0.1,
                'exploration_initial_eps': 1.0,
                'exploration_final_eps': 0.05
            }
            
            # Prüfe, dass device als String erhalten bleibt
            self.assertIn('device', hyperparams)
            self.assertIsInstance(hyperparams['device'], str)
            self.assertEqual(hyperparams['device'], 'cpu')
            
            for param, expected_value in expected_float_params.items():
                self.assertIn(param, hyperparams)
                self.assertIsInstance(hyperparams[param], float)
                self.assertEqual(hyperparams[param], expected_value)
                
        finally:
            # Aufräumen
            if os.path.exists(temp_file.name):
                                 os.unlink(temp_file.name)

    def test_device_validation(self):
        """Testet die Validierung des device Parameters"""
        # Test mit gültigem device
        valid_config = {
            'general': {'total_timesteps': 1000000, 'directories': {'best_model': './'}},
            'algorithms': {
                'test_algorithm': {
                    'learning_rate': 1e-3,
                    'device': 'cpu',
                    'network_architecture': {'pi': [64, 64], 'vf': [64, 64]},
                    'callbacks': {'eval_freq': 1000}
                }
            },
            'training': {'verbose': 1},
            'testing': {'deterministic': True}
        }
        
        temp_file = tempfile.NamedTemporaryFile(mode='w', suffix='.yml', delete=False)
        yaml.dump(valid_config, temp_file)
        temp_file.close()
        
        try:
            config_manager = ConfigManager(temp_file.name)
            hyperparams = config_manager.get_algorithm_hyperparameters('test_algorithm')
            self.assertEqual(hyperparams['device'], 'cpu')
        finally:
            if os.path.exists(temp_file.name):
                os.unlink(temp_file.name)
        
        # Test mit ungültigem device
        invalid_config = {
            'general': {'total_timesteps': 1000000, 'directories': {'best_model': './'}},
            'algorithms': {
                'test_algorithm': {
                    'learning_rate': 1e-3,
                    'device': 'invalid_device',
                    'network_architecture': {'pi': [64, 64], 'vf': [64, 64]},
                    'callbacks': {'eval_freq': 1000}
                }
            },
            'training': {'verbose': 1},
            'testing': {'deterministic': True}
        }
        
        temp_file = tempfile.NamedTemporaryFile(mode='w', suffix='.yml', delete=False)
        yaml.dump(invalid_config, temp_file)
        temp_file.close()
        
        try:
            config_manager = ConfigManager(temp_file.name)
            with self.assertRaises(ValueError):
                config_manager.get_algorithm_hyperparameters('test_algorithm')
        finally:
            if os.path.exists(temp_file.name):
                os.unlink(temp_file.name)

if __name__ == '__main__':
    unittest.main()
