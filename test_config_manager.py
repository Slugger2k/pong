#!/usr/bin/env python3
"""
Unit-Tests für den ConfigManager
"""

import unittest
import tempfile
import os
import yaml
from config_manager import ConfigManager


class TestConfigManager(unittest.TestCase):
    """Test-Klasse für ConfigManager"""
    
    def setUp(self):
        """Setzt Test-Umgebung auf"""
        # Erstelle temporäre Konfigurationsdatei
        self.temp_config = tempfile.NamedTemporaryFile(mode='w', suffix='.yml', delete=False)
        self.config_data = {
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
                'dqn': {
                    'learning_rate': '3e-4',  # String-Format
                    'buffer_size': 1000000,
                    'learning_starts': 50000,
                    'batch_size': 64,
                    'tau': 1.0,
                    'gamma': 0.98,
                    'train_freq': 4,
                    'gradient_steps': 10,
                    'target_update_interval': 10000,
                    'exploration_fraction': 0.2,
                    'exploration_initial_eps': 1.0,
                    'exploration_final_eps': 0.05,
                    'max_grad_norm': 10,
                    'network_architecture': [128, 128],
                    'callbacks': {
                        'eval_freq': 2000,
                        'save_freq': 100000,
                        'name_prefix': 'pong_model_dqn'
                    }
                },
                'ppo': {
                    'learning_rate': 4e-4,  # Float-Format
                    'n_steps': 2048,
                    'batch_size': 64,
                    'n_epochs': 10,
                    'gamma': 0.99,
                    'gae_lambda': 0.95,
                    'clip_range': 0.02,
                    'clip_range_vf': None,
                    'normalize_advantage': True,
                    'ent_coef': 2,
                    'vf_coef': 0.2,
                    'max_grad_norm': 0.2,
                    'use_sde': False,
                    'sde_sample_freq': -1,
                    'target_kl': None,
                    'network_architecture': {
                        'pi': [64, 64],
                        'vf': [64, 64]
                    },
                    'callbacks': {
                        'eval_freq': 2000,
                        'save_freq': 10000,
                        'name_prefix': 'pong_model_ppo'
                    }
                }
            },
            'training': {
                'verbose': 1,
                'progress_bar': True,
                'eval_callback': {
                    'deterministic': True,
                    'render': False
                },
                'checkpoint_callback': {
                    'save_freq': 5000
                }
            },
            'testing': {
                'deterministic': True,
                'render': False
            }
        }
        
        yaml.dump(self.config_data, self.temp_config)
        self.temp_config.close()
        
        # Erstelle ConfigManager mit temporärer Datei
        self.config_manager = ConfigManager(self.temp_config.name)
    
    def tearDown(self):
        """Räumt Test-Umgebung auf"""
        os.unlink(self.temp_config.name)
    
    def test_learning_rate_conversion_string_to_float(self):
        """Testet die Konvertierung von String zu Float für learning_rate"""
        hyperparams = self.config_manager.get_algorithm_hyperparameters('dqn')
        
        # Prüfe dass learning_rate als Float konvertiert wurde
        self.assertIsInstance(hyperparams['learning_rate'], float)
        self.assertEqual(hyperparams['learning_rate'], 3e-4)
    
    def test_learning_rate_already_float(self):
        """Testet dass learning_rate als Float unverändert bleibt"""
        hyperparams = self.config_manager.get_algorithm_hyperparameters('ppo')
        
        # Prüfe dass learning_rate als Float bleibt
        self.assertIsInstance(hyperparams['learning_rate'], float)
        self.assertEqual(hyperparams['learning_rate'], 4e-4)
    
    def test_invalid_learning_rate(self):
        """Testet ungültige learning_rate Werte"""
        # Erstelle temporäre Konfiguration mit ungültiger learning_rate
        invalid_config = self.config_data.copy()
        invalid_config['algorithms']['dqn']['learning_rate'] = 'invalid_value'
        
        temp_invalid_config = tempfile.NamedTemporaryFile(mode='w', suffix='.yml', delete=False)
        yaml.dump(invalid_config, temp_invalid_config)
        temp_invalid_config.close()
        
        try:
            invalid_config_manager = ConfigManager(temp_invalid_config.name)
            with self.assertRaises(ValueError):
                invalid_config_manager.get_algorithm_hyperparameters('dqn')
        finally:
            os.unlink(temp_invalid_config.name)
    
    def test_hyperparameters_structure(self):
        """Testet die Struktur der Hyperparameter"""
        hyperparams = self.config_manager.get_algorithm_hyperparameters('dqn')
        
        # Prüfe dass network_architecture und callbacks entfernt wurden
        self.assertNotIn('network_architecture', hyperparams)
        self.assertNotIn('callbacks', hyperparams)
        
        # Prüfe dass andere Hyperparameter vorhanden sind
        self.assertIn('learning_rate', hyperparams)
        self.assertIn('buffer_size', hyperparams)
        self.assertIn('batch_size', hyperparams)
        self.assertIn('gamma', hyperparams)
    
    def test_algorithm_config_retrieval(self):
        """Testet das Abrufen der Algorithmus-Konfiguration"""
        config = self.config_manager.get_algorithm_config('dqn')
        
        # Prüfe dass alle Einträge vorhanden sind
        self.assertIn('learning_rate', config)
        self.assertIn('network_architecture', config)
        self.assertIn('callbacks', config)
    
    def test_unsupported_algorithm(self):
        """Testet ungültige Algorithmus-Namen"""
        with self.assertRaises(ValueError):
            self.config_manager.get_algorithm_config('invalid_algorithm')
    
    def test_directory_paths(self):
        """Testet Verzeichnispfad-Generierung"""
        best_model_path = self.config_manager.get_directory('best_model', 'dqn')
        self.assertEqual(best_model_path, './best_model_dqn/')
        
        checkpoints_path = self.config_manager.get_directory('checkpoints')
        self.assertEqual(checkpoints_path, './checkpoints/')
    
    def test_network_architecture_retrieval(self):
        """Testet das Abrufen der Netzwerk-Architektur"""
        # Test für DQN (Liste)
        dqn_arch = self.config_manager.get_network_architecture('dqn')
        self.assertEqual(dqn_arch, [128, 128])
        
        # Test für PPO (Dictionary)
        ppo_arch = self.config_manager.get_network_architecture('ppo')
        self.assertEqual(ppo_arch, {'pi': [64, 64], 'vf': [64, 64]})


if __name__ == '__main__':
    unittest.main()
