#!/usr/bin/env python3
"""
Unit-Tests für die Algorithmus-Auswahl-Funktionalität
"""

import unittest
import tempfile
import os
import sys
from unittest.mock import patch, MagicMock

# Füge das Hauptverzeichnis zum Python-Pfad hinzu
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from train_rl_agent import (
    get_algorithm_class,
    get_model_filename,
    get_best_model_path,
    create_model
)


class TestAlgorithmSelection(unittest.TestCase):
    """Tests für die Algorithmus-Auswahl-Funktionalität"""

    def test_get_algorithm_class(self):
        """Test der get_algorithm_class Funktion"""
        # Test für gültige Algorithmen
        from stable_baselines3 import PPO, A2C, DQN
        
        self.assertEqual(get_algorithm_class('ppo'), PPO)
        self.assertEqual(get_algorithm_class('PPO'), PPO)
        self.assertEqual(get_algorithm_class('A2C'), A2C)
        self.assertEqual(get_algorithm_class('dqn'), DQN)
        
        # Test für ungültige Algorithmen
        self.assertIsNone(get_algorithm_class('invalid'))
        self.assertIsNone(get_algorithm_class('sac'))

    def test_get_model_filename(self):
        """Test der get_model_filename Funktion"""
        self.assertEqual(get_model_filename('ppo'), './pong_agent_ppo')
        self.assertEqual(get_model_filename('A2C'), './pong_agent_a2c')
        self.assertEqual(get_model_filename('DQN'), './pong_agent_dqn')

    def test_get_best_model_path(self):
        """Test der get_best_model_path Funktion"""
        self.assertEqual(get_best_model_path('ppo'), './best_model_ppo/best_model')
        self.assertEqual(get_best_model_path('A2C'), './best_model_a2c/best_model')
        self.assertEqual(get_best_model_path('DQN'), './best_model_dqn/best_model')

    @patch('train_rl_agent.get_algorithm_class')
    @patch('train_rl_agent.get_config')
    def test_create_model_ppo(self, mock_get_config, mock_get_class):
        """Test der create_model Funktion für PPO"""
        # Mock für PPO-Klasse
        mock_ppo = MagicMock()
        mock_get_class.return_value = mock_ppo
        
        # Mock für Konfiguration
        mock_config = MagicMock()
        mock_config.get_algorithm_config.return_value = {
            'learning_rate': 4e-4,
            'n_steps': 2048,
            'batch_size': 64,
            'gamma': 0.99
        }
        mock_config.get_algorithm_hyperparameters.return_value = {
            'learning_rate': 4e-4,
            'n_steps': 2048,
            'batch_size': 64,
            'gamma': 0.99
        }
        mock_config.get_network_architecture.return_value = {
            'pi': [64, 64],
            'vf': [64, 64]
        }
        mock_config.get_directory.return_value = "./tensorboard_logs/PPO/"
        mock_config.get_training_config.return_value = {'verbose': 1}
        mock_get_config.return_value = mock_config
        
        # Mock-Umgebung
        mock_env = MagicMock()
        
        # Test PPO-Modell-Erstellung
        create_model('ppo', mock_env)
        
        # Prüfe ob PPO mit korrekten Parametern aufgerufen wurde
        mock_ppo.assert_called_once()
        call_args = mock_ppo.call_args
        
        # Prüfe wichtige Parameter
        self.assertEqual(call_args[0][0], "MlpPolicy")  # policy
        self.assertEqual(call_args[0][1], mock_env)     # env
        self.assertEqual(call_args[1]['learning_rate'], 4e-4)
        self.assertEqual(call_args[1]['n_steps'], 2048)
        self.assertEqual(call_args[1]['batch_size'], 64)
        self.assertIn('tensorboard_log', call_args[1])
        self.assertTrue('PPO' in call_args[1]['tensorboard_log'])

    @patch('train_rl_agent.get_algorithm_class')
    @patch('train_rl_agent.get_config')
    def test_create_model_a2c(self, mock_get_config, mock_get_class):
        """Test der create_model Funktion für A2C"""
        # Mock für A2C-Klasse
        mock_a2c = MagicMock()
        mock_get_class.return_value = mock_a2c
        
        # Mock für Konfiguration
        mock_config = MagicMock()
        mock_config.get_algorithm_config.return_value = {
            'learning_rate': 7e-4,
            'n_steps': 5,
            'batch_size': 32,
            'gamma': 0.99
        }
        mock_config.get_algorithm_hyperparameters.return_value = {
            'learning_rate': 7e-4,
            'n_steps': 5,
            'batch_size': 32,
            'gamma': 0.99
        }
        mock_config.get_network_architecture.return_value = {
            'pi': [64, 64],
            'vf': [64, 64]
        }
        mock_config.get_directory.return_value = "./tensorboard_logs/A2C/"
        mock_config.get_training_config.return_value = {'verbose': 1}
        mock_get_config.return_value = mock_config
        
        # Mock-Umgebung
        mock_env = MagicMock()
        
        # Test A2C-Modell-Erstellung
        create_model('a2c', mock_env)
        
        # Prüfe ob A2C mit korrekten Parametern aufgerufen wurde
        mock_a2c.assert_called_once()
        call_args = mock_a2c.call_args
        
        # Prüfe wichtige Parameter
        self.assertEqual(call_args[0][0], "MlpPolicy")  # policy
        self.assertEqual(call_args[0][1], mock_env)     # env
        self.assertEqual(call_args[1]['learning_rate'], 7e-4)
        self.assertEqual(call_args[1]['n_steps'], 5)
        self.assertIn('tensorboard_log', call_args[1])
        self.assertTrue('A2C' in call_args[1]['tensorboard_log'])

    @patch('train_rl_agent.get_algorithm_class')
    @patch('train_rl_agent.get_config')
    def test_create_model_dqn(self, mock_get_config, mock_get_class):
        """Test der create_model Funktion für DQN"""
        # Mock für DQN-Klasse
        mock_dqn = MagicMock()
        mock_get_class.return_value = mock_dqn
        
        # Mock für Konfiguration
        mock_config = MagicMock()
        mock_config.get_algorithm_config.return_value = {
            'learning_rate': 1e-4,
            'batch_size': 32,
            'gamma': 0.99
        }
        mock_config.get_algorithm_hyperparameters.return_value = {
            'learning_rate': 1e-4,
            'batch_size': 32,
            'gamma': 0.99
        }
        mock_config.get_network_architecture.return_value = [64, 64]
        mock_config.get_directory.return_value = "./tensorboard_logs/DQN/"
        mock_config.get_training_config.return_value = {'verbose': 1}
        mock_get_config.return_value = mock_config
        
        # Mock-Umgebung
        mock_env = MagicMock()
        
        # Test DQN-Modell-Erstellung
        create_model('dqn', mock_env)
        
        # Prüfe ob DQN mit korrekten Parametern aufgerufen wurde
        mock_dqn.assert_called_once()
        call_args = mock_dqn.call_args
        
        # Prüfe wichtige Parameter
        self.assertEqual(call_args[0][0], "MlpPolicy")  # policy
        self.assertEqual(call_args[0][1], mock_env)     # env
        self.assertEqual(call_args[1]['learning_rate'], 1e-4)
        self.assertEqual(call_args[1]['batch_size'], 32)
        self.assertIn('tensorboard_log', call_args[1])
        self.assertTrue('DQN' in call_args[1]['tensorboard_log'])

    @patch('train_rl_agent.get_config')
    def test_create_model_invalid_algorithm(self, mock_get_config):
        """Test der create_model Funktion mit ungültigem Algorithmus"""
        # Mock für Konfiguration
        mock_config = MagicMock()
        mock_config.get_algorithm_config.side_effect = ValueError("Algorithmus 'invalid' nicht in der Konfiguration gefunden")
        mock_get_config.return_value = mock_config
        
        mock_env = MagicMock()
        
        with self.assertRaises(ValueError) as context:
            create_model('invalid', mock_env)
        
        self.assertIn('Algorithmus \'invalid\' nicht in der Konfiguration gefunden', str(context.exception))

    def test_algorithm_case_insensitivity(self):
        """Test dass Algorithmus-Namen case-insensitive sind"""
        # Test für verschiedene Schreibweisen
        self.assertEqual(get_algorithm_class('ppo'), get_algorithm_class('PPO'))
        self.assertEqual(get_algorithm_class('a2c'), get_algorithm_class('A2C'))
        self.assertEqual(get_algorithm_class('dqn'), get_algorithm_class('DQN'))
        
        # Test für Modell-Dateinamen
        self.assertEqual(get_model_filename('ppo'), get_model_filename('PPO'))
        self.assertEqual(get_best_model_path('ppo'), get_best_model_path('PPO'))


if __name__ == '__main__':
    unittest.main()
