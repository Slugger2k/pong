#!/usr/bin/env python3
"""
Tests für das Finetuning-System
"""

import unittest
import tempfile
import os
import yaml
from config_manager import ConfigManager


class TestFinetuningConfig(unittest.TestCase):
    """Test-Klasse für die Finetuning-Konfiguration"""
    
    def setUp(self):
        """Setzt Test-Umgebung auf"""
        # Erstelle eine minimale Finetuning-Konfiguration für Tests
        self.test_finetuning_config = {
            'general': {
                'total_timesteps': 10000,
                'test_episodes': 5,
                'max_score': 11,
                'directories': {
                    'best_model': './best_model_{algorithm}_finetuned/',
                    'checkpoints': './checkpoints_finetuned/',
                    'logs': './logs_finetuned/',
                    'tensorboard': './tensorboard_logs/{algorithm}_finetuned/',
                    'final_models': './'
                }
            },
            'algorithms': {
                'a2c': {
                    'learning_rate': '1e-3',
                    'n_steps': 1024,
                    'gamma': '0.99',
                    'gae_lambda': '0.95',
                    'ent_coef': '0.01',
                    'vf_coef': '0.5',
                    'max_grad_norm': '0.5',
                    'rms_prop_eps': '1e-5',
                    'use_rms_prop': True,
                    'use_sde': False,
                    'sde_sample_freq': -1,
                    'normalize_advantage': True,
                    'device': 'cpu',
                    'network_architecture': {
                        'pi': [64, 64],
                        'vf': [64, 64]
                    },
                    'callbacks': {
                        'eval_freq': 1000,
                        'save_freq': 5000,
                        'name_prefix': 'pong_model_a2c_finetuned'
                    }
                }
            },
            'training': {
                'verbose': 2,
                'progress_bar': True,
                'eval_callback': {
                    'deterministic': True,
                    'render': False
                }
            },
            'testing': {
                'deterministic': True,
                'render': False,
                'num_episodes': 10
            },
            'environment': {
                'paddle_speed': 5,
                'ball_speed': 3,
                'paddle_height': 60,
                'paddle_width': 10,
                'ball_size': 10,
                'screen_width': 800,
                'screen_height': 600,
                'reward_win': 1.0,
                'reward_lose': -1.0,
                'reward_hit': 0.3,
                'reward_miss': -0.3,
                'reward_step': -0.0005
            },
            'finetuning': {
                'early_stopping': {
                    'enabled': True,
                    'patience': 5,
                    'min_delta': 0.01
                },
                'lr_scheduling': {
                    'enabled': True,
                    'initial_lr': 1e-3,
                    'final_lr': 1e-5,
                    'decay_steps': 5000
                },
                'gradient_clipping': {
                    'enabled': True,
                    'max_norm': 0.5
                },
                'regularization': {
                    'dropout_rate': 0.1,
                    'weight_decay': 1e-4
                }
            }
        }
        
        # Erstelle temporäre Konfigurationsdatei
        self.temp_file = tempfile.NamedTemporaryFile(mode='w', suffix='.yml', delete=False)
        yaml.dump(self.test_finetuning_config, self.temp_file)
        self.temp_file.close()
        
        self.config_manager = ConfigManager(self.temp_file.name)
    
    def tearDown(self):
        """Räumt Test-Umgebung auf"""
        if os.path.exists(self.temp_file.name):
            os.unlink(self.temp_file.name)
    
    def test_finetuning_hyperparameters(self):
        """Testet die Finetuning-Hyperparameter"""
        hyperparams = self.config_manager.get_algorithm_hyperparameters('a2c')
        
        # Prüfe Finetuning-spezifische Werte
        self.assertEqual(hyperparams['learning_rate'], 1e-3)  # Reduzierte LR
        self.assertEqual(hyperparams['n_steps'], 1024)  # Reduzierte Steps
        self.assertEqual(hyperparams['ent_coef'], 0.01)  # Reduzierte Exploration
        self.assertEqual(hyperparams['device'], 'cpu')  # CPU für MLP-Policies
        
        # Prüfe, dass alle numerischen Werte korrekt konvertiert wurden
        self.assertIsInstance(hyperparams['learning_rate'], float)
        self.assertIsInstance(hyperparams['gamma'], float)
        self.assertIsInstance(hyperparams['gae_lambda'], float)
        self.assertIsInstance(hyperparams['ent_coef'], float)
        self.assertIsInstance(hyperparams['vf_coef'], float)
        self.assertIsInstance(hyperparams['max_grad_norm'], float)
        self.assertIsInstance(hyperparams['rms_prop_eps'], float)
    
    def test_finetuning_network_architecture(self):
        """Testet die Finetuning-Netzwerk-Architektur"""
        arch = self.config_manager.get_network_architecture('a2c')
        
        # Prüfe, dass die Architektur kleiner ist als im normalen Training
        self.assertEqual(arch['pi'], [64, 64])  # Reduziert von [128, 128]
        self.assertEqual(arch['vf'], [64, 64])  # Reduziert von [128, 128]
    
    def test_finetuning_callback_config(self):
        """Testet die Finetuning-Callback-Konfiguration"""
        callbacks = self.config_manager.get_callback_config('a2c')
        
        # Prüfe, dass die Callbacks häufiger sind
        self.assertEqual(callbacks['eval_freq'], 1000)  # Häufigere Evaluierung
        self.assertEqual(callbacks['save_freq'], 5000)  # Häufigere Checkpoints
        self.assertEqual(callbacks['name_prefix'], 'pong_model_a2c_finetuned')
    
    def test_finetuning_environment_config(self):
        """Testet die Finetuning-Umgebungs-Konfiguration"""
        env_config = self.config_manager.get_environment_config()
        
        # Prüfe Finetuning-spezifische Reward-Werte
        self.assertEqual(env_config['reward_hit'], 0.3)  # Reduziert für subtilere Verstärkung
        self.assertEqual(env_config['reward_miss'], -0.3)  # Reduziert für subtilere Bestrafung
        self.assertEqual(env_config['reward_step'], -0.0005)  # Kleinerer negativer Reward
    
    def test_finetuning_specific_config(self):
        """Testet die Finetuning-spezifischen Einstellungen"""
        finetuning_config = self.config_manager.config.get('finetuning', {})
        
        # Prüfe Early Stopping
        early_stopping = finetuning_config.get('early_stopping', {})
        self.assertTrue(early_stopping.get('enabled', False))
        self.assertEqual(early_stopping.get('patience', 0), 5)
        self.assertEqual(early_stopping.get('min_delta', 0), 0.01)
        
        # Prüfe Learning Rate Scheduling
        lr_scheduling = finetuning_config.get('lr_scheduling', {})
        self.assertTrue(lr_scheduling.get('enabled', False))
        self.assertEqual(lr_scheduling.get('initial_lr', 0), 1e-3)
        self.assertEqual(lr_scheduling.get('final_lr', 0), 1e-5)
        self.assertEqual(lr_scheduling.get('decay_steps', 0), 5000)
        
        # Prüfe Gradient Clipping
        gradient_clipping = finetuning_config.get('gradient_clipping', {})
        self.assertTrue(gradient_clipping.get('enabled', False))
        self.assertEqual(gradient_clipping.get('max_norm', 0), 0.5)
        
        # Prüfe Regularisierung
        regularization = finetuning_config.get('regularization', {})
        self.assertEqual(regularization.get('dropout_rate', 0), 0.1)
        self.assertEqual(regularization.get('weight_decay', 0), 1e-4)
    
    def test_finetuning_directory_structure(self):
        """Testet die Finetuning-Verzeichnisstruktur"""
        best_model_dir = self.config_manager.get_directory('best_model', 'a2c')
        self.assertEqual(best_model_dir, './best_model_a2c_finetuned/')
        
        checkpoints_dir = self.config_manager.get_directory('checkpoints')
        self.assertEqual(checkpoints_dir, './checkpoints_finetuned/')
        
        logs_dir = self.config_manager.get_directory('logs')
        self.assertEqual(logs_dir, './logs_finetuned/')
        
        tensorboard_dir = self.config_manager.get_directory('tensorboard', 'a2c')
        self.assertEqual(tensorboard_dir, './tensorboard_logs/a2c_finetuned/')
    
    def test_finetuning_training_config(self):
        """Testet die Finetuning-Training-Konfiguration"""
        training_config = self.config_manager.get_training_config()
        
        # Prüfe, dass mehr Details geloggt werden
        self.assertEqual(training_config.get('verbose', 1), 2)  # Mehr Details
        self.assertTrue(training_config.get('progress_bar', False))
    
    def test_finetuning_testing_config(self):
        """Testet die Finetuning-Test-Konfiguration"""
        testing_config = self.config_manager.get_testing_config()
        
        # Prüfe, dass mehr Episoden getestet werden
        self.assertEqual(testing_config.get('num_episodes', 0), 10)  # Mehr Episoden
        self.assertTrue(testing_config.get('deterministic', False))
        self.assertFalse(testing_config.get('render', True))


if __name__ == '__main__':
    unittest.main()
