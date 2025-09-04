#!/usr/bin/env python3
"""
Unit-Tests für die Best-Model-Namensgebung
"""

import unittest
import tempfile
import os
import sys
from unittest.mock import patch, MagicMock

# Füge das Hauptverzeichnis zum Python-Pfad hinzu
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from train_rl_agent import (
    get_best_model_path,
    load_best_model_if_exists
)


class TestBestModelNaming(unittest.TestCase):
    """Tests für die Best-Model-Namensgebung"""

    def test_get_best_model_path(self):
        """Test der get_best_model_path Funktion"""
        # Test für verschiedene Algorithmen
        self.assertEqual(get_best_model_path('ppo'), './best_model_ppo/best_model')
        self.assertEqual(get_best_model_path('A2C'), './best_model_a2c/best_model')
        self.assertEqual(get_best_model_path('DQN'), './best_model_dqn/best_model')
        
        # Test für case-insensitive Verhalten
        self.assertEqual(get_best_model_path('PPO'), get_best_model_path('ppo'))
        self.assertEqual(get_best_model_path('a2c'), get_best_model_path('A2C'))

    @patch('train_rl_agent.get_algorithm_class')
    @patch('train_rl_agent.get_best_model_path')
    @patch('os.path.exists')
    def test_load_best_model_if_exists_success(self, mock_exists, mock_get_path, mock_get_class):
        """Test erfolgreiches Laden des besten Modells"""
        # Mock-Setup
        mock_exists.return_value = True
        mock_get_path.return_value = './best_model_ppo/best_model'
        mock_algorithm_class = MagicMock()
        mock_model = MagicMock()
        mock_algorithm_class.load.return_value = mock_model
        mock_get_class.return_value = mock_algorithm_class
        
        # Test
        result = load_best_model_if_exists('ppo')
        
        # Verifikation
        self.assertEqual(result, mock_model)
        mock_exists.assert_called_once_with('./best_model_ppo/best_model.zip')
        mock_get_path.assert_called_once_with('ppo')
        mock_algorithm_class.load.assert_called_once_with('./best_model_ppo/best_model')

    @patch('train_rl_agent.get_best_model_path')
    @patch('os.path.exists')
    def test_load_best_model_if_exists_not_found(self, mock_exists, mock_get_path):
        """Test wenn kein bestes Modell gefunden wird"""
        # Mock-Setup
        mock_exists.return_value = False
        mock_get_path.return_value = './best_model_ppo/best_model'
        
        # Test
        result = load_best_model_if_exists('ppo')
        
        # Verifikation
        self.assertIsNone(result)
        mock_exists.assert_called_once_with('./best_model_ppo/best_model.zip')
        mock_get_path.assert_called_once_with('ppo')

    @patch('train_rl_agent.get_algorithm_class')
    @patch('train_rl_agent.get_best_model_path')
    @patch('os.path.exists')
    def test_load_best_model_if_exists_load_error(self, mock_exists, mock_get_path, mock_get_class):
        """Test wenn das Laden des Modells fehlschlägt"""
        # Mock-Setup
        mock_exists.return_value = True
        mock_get_path.return_value = './best_model_ppo/best_model'
        mock_algorithm_class = MagicMock()
        mock_algorithm_class.load.side_effect = Exception("Load error")
        mock_get_class.return_value = mock_algorithm_class
        
        # Test
        result = load_best_model_if_exists('ppo')
        
        # Verifikation
        self.assertIsNone(result)
        mock_exists.assert_called_once_with('./best_model_ppo/best_model.zip')
        mock_get_path.assert_called_once_with('ppo')
        mock_algorithm_class.load.assert_called_once_with('./best_model_ppo/best_model')

    def test_best_model_path_consistency(self):
        """Test dass die Pfade konsistent sind"""
        algorithms = ['ppo', 'a2c', 'dqn']
        
        for algorithm in algorithms:
            path = get_best_model_path(algorithm)
            # Prüfe dass der Pfad das erwartete Format hat
            self.assertIn(f'best_model_{algorithm.lower()}/best_model', path)
            self.assertTrue(path.startswith('./best_model_'))
            self.assertFalse(path.endswith('.zip'))  # Sollte ohne .zip sein

    def test_best_model_path_for_all_algorithms(self):
        """Test dass alle unterstützten Algorithmen korrekte Pfade haben"""
        expected_paths = {
            'ppo': './best_model_ppo/best_model',
            'a2c': './best_model_a2c/best_model',
            'dqn': './best_model_dqn/best_model'
        }
        
        for algorithm, expected_path in expected_paths.items():
            actual_path = get_best_model_path(algorithm)
            self.assertEqual(actual_path, expected_path)


if __name__ == '__main__':
    unittest.main()
