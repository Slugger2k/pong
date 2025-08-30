#!/usr/bin/env python3
"""
Tests für train_rl_agent.py
"""

import unittest
import sys
import os
from unittest.mock import patch, MagicMock, Mock, mock_open
import tempfile
import shutil

# Füge das Hauptverzeichnis zum Python-Pfad hinzu
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from train_rl_agent import make_env, make_eval_env, load_best_model_if_exists, train_agent


class TestTrainRLAgent(unittest.TestCase):
    """Test-Klasse für train_rl_agent.py"""
    
    def setUp(self):
        """Setzt Test-Umgebung auf"""
        self.temp_dir = tempfile.mkdtemp()
        
    def tearDown(self):
        """Räumt Test-Umgebung auf"""
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    @patch('train_rl_agent.PongEnv')
    def test_make_env(self, mock_pong_env):
        """Testet die make_env Funktion"""
        # Mock für PongEnv
        mock_env = MagicMock()
        mock_pong_env.return_value = mock_env
        
        env = make_env()
        
        # Überprüfe ob PongEnv aufgerufen wurde
        mock_pong_env.assert_called_once()
        
        # Überprüfe ob die Umgebung zurückgegeben wurde
        self.assertEqual(env, mock_env)
    
    @patch('train_rl_agent.Monitor')
    @patch('train_rl_agent.PongEnv')
    def test_make_eval_env(self, mock_pong_env, mock_monitor):
        """Testet die make_eval_env Funktion"""
        # Mock für PongEnv und Monitor
        mock_env = MagicMock()
        mock_monitor_env = MagicMock()
        mock_pong_env.return_value = mock_env
        mock_monitor.return_value = mock_monitor_env
        
        env = make_eval_env()
        
        # Überprüfe ob PongEnv aufgerufen wurde
        mock_pong_env.assert_called_once()
        
        # Überprüfe ob Monitor aufgerufen wurde
        mock_monitor.assert_called_once_with(mock_env)
        
        # Überprüfe ob die Monitor-Umgebung zurückgegeben wurde
        self.assertEqual(env, mock_monitor_env)
    
    @patch('train_rl_agent.os.path.exists')
    @patch('train_rl_agent.PPO')
    @patch('builtins.print')
    def test_load_best_model_if_exists_success(self, mock_print, mock_ppo, mock_exists):
        """Testet erfolgreiches Laden des besten Modells"""
        # Mock für os.path.exists
        mock_exists.return_value = True
        
        # Mock für PPO.load
        mock_model = MagicMock()
        mock_ppo.load.return_value = mock_model
        
        model = load_best_model_if_exists()
        
        # Überprüfe ob os.path.exists aufgerufen wurde
        mock_exists.assert_called_once_with("./best_model/best_model.zip")
        
        # Überprüfe ob PPO.load aufgerufen wurde
        mock_ppo.load.assert_called_once_with("./best_model/best_model")
        
        # Überprüfe ob das Modell zurückgegeben wurde
        self.assertEqual(model, mock_model)
        
        # Überprüfe ob Erfolgsmeldung ausgegeben wurde
        mock_print.assert_called_with("Bestes Modell erfolgreich geladen!")
    
    @patch('train_rl_agent.os.path.exists')
    @patch('train_rl_agent.PPO')
    @patch('builtins.print')
    def test_load_best_model_if_exists_file_not_found(self, mock_print, mock_ppo, mock_exists):
        """Testet Laden des besten Modells wenn Datei nicht existiert"""
        # Mock für os.path.exists
        mock_exists.return_value = False
        
        model = load_best_model_if_exists()
        
        # Überprüfe ob os.path.exists aufgerufen wurde
        mock_exists.assert_called_once_with("./best_model/best_model.zip")
        
        # Überprüfe ob PPO.load NICHT aufgerufen wurde
        mock_ppo.load.assert_not_called()
        
        # Überprüfe ob None zurückgegeben wurde
        self.assertIsNone(model)
        
        # Überprüfe ob Meldung ausgegeben wurde
        mock_print.assert_called_with("Kein bestes Modell gefunden. Erstelle neues Modell...")
    
    @patch('train_rl_agent.os.path.exists')
    @patch('train_rl_agent.PPO')
    @patch('builtins.print')
    def test_load_best_model_if_exists_load_error(self, mock_print, mock_ppo, mock_exists):
        """Testet Laden des besten Modells mit Fehler"""
        # Mock für os.path.exists
        mock_exists.return_value = True
        
        # Mock für PPO.load mit Fehler
        mock_ppo.load.side_effect = Exception("Load error")
        
        model = load_best_model_if_exists()
        
        # Überprüfe ob os.path.exists aufgerufen wurde
        mock_exists.assert_called_once_with("./best_model/best_model.zip")
        
        # Überprüfe ob PPO.load aufgerufen wurde
        mock_ppo.load.assert_called_once_with("./best_model/best_model")
        
        # Überprüfe ob None zurückgegeben wurde
        self.assertIsNone(model)
        
        # Überprüfe ob Fehlermeldung ausgegeben wurde
        expected_calls = [
            unittest.mock.call("Fehler beim Laden des besten Modells: Load error"),
            unittest.mock.call("Erstelle neues Modell...")
        ]
        mock_print.assert_has_calls(expected_calls)
    
    @patch('train_rl_agent.DummyVecEnv')
    @patch('train_rl_agent.EvalCallback')
    @patch('train_rl_agent.CheckpointCallback')
    @patch('train_rl_agent.PPO')
    @patch('train_rl_agent.load_best_model_if_exists')
    @patch('train_rl_agent.make_env')
    @patch('train_rl_agent.make_eval_env')
    @patch('builtins.print')
    def test_train_agent_with_existing_model(self, mock_print, mock_make_eval_env, mock_make_env, 
                                          mock_load_best_model, mock_ppo, mock_checkpoint_callback, 
                                          mock_eval_callback, mock_dummy_vec_env):
        """Testet train_agent mit existierendem Modell"""
        # Mock für make_env und make_eval_env
        mock_env = MagicMock()
        mock_eval_env = MagicMock()
        mock_make_env.return_value = mock_env
        mock_make_eval_env.return_value = mock_eval_env
        
        # Mock für DummyVecEnv
        mock_vec_env = MagicMock()
        mock_dummy_vec_env.side_effect = [mock_vec_env, MagicMock()]
        
        # Mock für Callbacks
        mock_eval_callback_instance = MagicMock()
        mock_checkpoint_callback_instance = MagicMock()
        mock_eval_callback.return_value = mock_eval_callback_instance
        mock_checkpoint_callback.return_value = mock_checkpoint_callback_instance
        
        # Mock für existierendes Modell
        mock_model = MagicMock()
        mock_load_best_model.return_value = mock_model
        
        # Mock für PPO
        mock_ppo_instance = MagicMock()
        mock_ppo.return_value = mock_ppo_instance
        
        train_agent()
        
        # Überprüfe ob DummyVecEnv aufgerufen wurde (make_env wird innerhalb von DummyVecEnv aufgerufen)
        self.assertEqual(mock_dummy_vec_env.call_count, 2)
        
        # Überprüfe ob load_best_model_if_exists aufgerufen wurde
        mock_load_best_model.assert_called_once()
        
        # Überprüfe ob die Callbacks erstellt wurden
        mock_eval_callback.assert_called_once()
        mock_checkpoint_callback.assert_called_once()
        
        # Überprüfe ob das existierende Modell verwendet wurde
        mock_model.learn.assert_called_once()
    
    @patch('train_rl_agent.DummyVecEnv')
    @patch('train_rl_agent.EvalCallback')
    @patch('train_rl_agent.CheckpointCallback')
    @patch('train_rl_agent.PPO')
    @patch('train_rl_agent.load_best_model_if_exists')
    @patch('train_rl_agent.make_env')
    @patch('train_rl_agent.make_eval_env')
    @patch('builtins.print')
    def test_train_agent_without_existing_model(self, mock_print, mock_make_eval_env, mock_make_env, 
                                              mock_load_best_model, mock_ppo, mock_checkpoint_callback, 
                                              mock_eval_callback, mock_dummy_vec_env):
        """Testet train_agent ohne existierendes Modell"""
        # Mock für make_env und make_eval_env
        mock_env = MagicMock()
        mock_eval_env = MagicMock()
        mock_make_env.return_value = mock_env
        mock_make_eval_env.return_value = mock_eval_env
        
        # Mock für DummyVecEnv
        mock_vec_env = MagicMock()
        mock_dummy_vec_env.side_effect = [mock_vec_env, MagicMock()]
        
        # Mock für Callbacks
        mock_eval_callback_instance = MagicMock()
        mock_checkpoint_callback_instance = MagicMock()
        mock_eval_callback.return_value = mock_eval_callback_instance
        mock_checkpoint_callback.return_value = mock_checkpoint_callback_instance
        
        # Mock für kein existierendes Modell
        mock_load_best_model.return_value = None
        
        # Mock für PPO
        mock_ppo_instance = MagicMock()
        mock_ppo.return_value = mock_ppo_instance
        
        train_agent()
        
        # Überprüfe ob DummyVecEnv aufgerufen wurde (make_env wird innerhalb von DummyVecEnv aufgerufen)
        self.assertEqual(mock_dummy_vec_env.call_count, 2)
        
        # Überprüfe ob load_best_model_if_exists aufgerufen wurde
        mock_load_best_model.assert_called_once()
        
        # Überprüfe ob die Callbacks erstellt wurden
        mock_eval_callback.assert_called_once()
        mock_checkpoint_callback.assert_called_once()
        
        # Überprüfe ob PPO aufgerufen wurde
        mock_ppo.assert_called_once()
        
        # Überprüfe ob das neue Modell trainiert wurde
        mock_ppo_instance.learn.assert_called_once()
    
    @patch('train_rl_agent.DummyVecEnv')
    @patch('train_rl_agent.EvalCallback')
    @patch('train_rl_agent.CheckpointCallback')
    @patch('train_rl_agent.PPO')
    @patch('train_rl_agent.load_best_model_if_exists')
    @patch('train_rl_agent.make_env')
    @patch('train_rl_agent.make_eval_env')
    @patch('builtins.print')
    def test_train_agent_eval_callback_parameters(self, mock_print, mock_make_eval_env, mock_make_env, 
                                                mock_load_best_model, mock_ppo, mock_checkpoint_callback, 
                                                mock_eval_callback, mock_dummy_vec_env):
        """Testet die Parameter des EvalCallback"""
        # Mock für make_env und make_eval_env
        mock_env = MagicMock()
        mock_eval_env = MagicMock()
        mock_make_env.return_value = mock_env
        mock_make_eval_env.return_value = mock_eval_env
        
        # Mock für DummyVecEnv
        mock_vec_env = MagicMock()
        mock_dummy_vec_env.side_effect = [mock_vec_env, MagicMock()]
        
        # Mock für Callbacks
        mock_eval_callback_instance = MagicMock()
        mock_checkpoint_callback_instance = MagicMock()
        mock_eval_callback.return_value = mock_eval_callback_instance
        mock_checkpoint_callback.return_value = mock_checkpoint_callback_instance
        
        # Mock für kein existierendes Modell
        mock_load_best_model.return_value = None
        
        # Mock für PPO
        mock_ppo_instance = MagicMock()
        mock_ppo.return_value = mock_ppo_instance
        
        train_agent()
        
        # Überprüfe ob EvalCallback mit korrekten Parametern aufgerufen wurde
        mock_eval_callback.assert_called_once()
        call_args = mock_eval_callback.call_args
        
        # Überprüfe die Parameter
        self.assertEqual(call_args[1]['eval_freq'], 1000)
        self.assertEqual(call_args[1]['deterministic'], True)
        self.assertEqual(call_args[1]['render'], False)
        self.assertEqual(call_args[1]['best_model_save_path'], "./best_model/")
        self.assertEqual(call_args[1]['log_path'], "./logs/")
    
    @patch('train_rl_agent.DummyVecEnv')
    @patch('train_rl_agent.EvalCallback')
    @patch('train_rl_agent.CheckpointCallback')
    @patch('train_rl_agent.PPO')
    @patch('train_rl_agent.load_best_model_if_exists')
    @patch('train_rl_agent.make_env')
    @patch('train_rl_agent.make_eval_env')
    @patch('builtins.print')
    def test_train_agent_checkpoint_callback_parameters(self, mock_print, mock_make_eval_env, mock_make_env, 
                                                      mock_load_best_model, mock_ppo, mock_checkpoint_callback, 
                                                      mock_eval_callback, mock_dummy_vec_env):
        """Testet die Parameter des CheckpointCallback"""
        # Mock für make_env und make_eval_env
        mock_env = MagicMock()
        mock_eval_env = MagicMock()
        mock_make_env.return_value = mock_env
        mock_make_eval_env.return_value = mock_eval_env
        
        # Mock für DummyVecEnv
        mock_vec_env = MagicMock()
        mock_dummy_vec_env.side_effect = [mock_vec_env, MagicMock()]
        
        # Mock für Callbacks
        mock_eval_callback_instance = MagicMock()
        mock_checkpoint_callback_instance = MagicMock()
        mock_eval_callback.return_value = mock_eval_callback_instance
        mock_checkpoint_callback.return_value = mock_checkpoint_callback_instance
        
        # Mock für kein existierendes Modell
        mock_load_best_model.return_value = None
        
        # Mock für PPO
        mock_ppo_instance = MagicMock()
        mock_ppo.return_value = mock_ppo_instance
        
        train_agent()
        
        # Überprüfe ob CheckpointCallback mit korrekten Parametern aufgerufen wurde
        mock_checkpoint_callback.assert_called_once()
        call_args = mock_checkpoint_callback.call_args
        
        # Überprüfe die Parameter
        self.assertEqual(call_args[1]['save_freq'], 5000)
        self.assertEqual(call_args[1]['save_path'], "./checkpoints/")
        self.assertEqual(call_args[1]['name_prefix'], "pong_model")
    
    @patch('train_rl_agent.DummyVecEnv')
    @patch('train_rl_agent.EvalCallback')
    @patch('train_rl_agent.CheckpointCallback')
    @patch('train_rl_agent.PPO')
    @patch('train_rl_agent.load_best_model_if_exists')
    @patch('train_rl_agent.make_env')
    @patch('train_rl_agent.make_eval_env')
    @patch('builtins.print')
    def test_train_agent_ppo_parameters(self, mock_print, mock_make_eval_env, mock_make_env, 
                                      mock_load_best_model, mock_ppo, mock_checkpoint_callback, 
                                      mock_eval_callback, mock_dummy_vec_env):
        """Testet die Parameter des PPO-Agents"""
        # Mock für make_env und make_eval_env
        mock_env = MagicMock()
        mock_eval_env = MagicMock()
        mock_make_env.return_value = mock_env
        mock_make_eval_env.return_value = mock_eval_env
        
        # Mock für DummyVecEnv
        mock_vec_env = MagicMock()
        mock_dummy_vec_env.side_effect = [mock_vec_env, MagicMock()]
        
        # Mock für Callbacks
        mock_eval_callback_instance = MagicMock()
        mock_checkpoint_callback_instance = MagicMock()
        mock_eval_callback.return_value = mock_eval_callback_instance
        mock_checkpoint_callback.return_value = mock_checkpoint_callback_instance
        
        # Mock für kein existierendes Modell
        mock_load_best_model.return_value = None
        
        # Mock für PPO
        mock_ppo_instance = MagicMock()
        mock_ppo.return_value = mock_ppo_instance
        
        train_agent()
        
        # Überprüfe ob PPO mit korrekten Parametern aufgerufen wurde
        mock_ppo.assert_called_once()
        call_args = mock_ppo.call_args
        
        # Überprüfe die Parameter
        self.assertEqual(call_args[0][0], "MlpPolicy")
        self.assertEqual(call_args[0][1], mock_vec_env)
        self.assertEqual(call_args[1]['learning_rate'], 4e-4)
    
    @patch('train_rl_agent.DummyVecEnv')
    @patch('train_rl_agent.EvalCallback')
    @patch('train_rl_agent.CheckpointCallback')
    @patch('train_rl_agent.PPO')
    @patch('train_rl_agent.load_best_model_if_exists')
    @patch('train_rl_agent.make_env')
    @patch('train_rl_agent.make_eval_env')
    @patch('builtins.print')
    def test_train_agent_learn_parameters(self, mock_print, mock_make_eval_env, mock_make_env, 
                                        mock_load_best_model, mock_ppo, mock_checkpoint_callback, 
                                        mock_eval_callback, mock_dummy_vec_env):
        """Testet die Parameter des learn-Aufrufs"""
        # Mock für make_env und make_eval_env
        mock_env = MagicMock()
        mock_eval_env = MagicMock()
        mock_make_env.return_value = mock_env
        mock_make_eval_env.return_value = mock_eval_env

        # Mock für DummyVecEnv
        mock_vec_env = MagicMock()
        mock_dummy_vec_env.side_effect = [mock_vec_env, MagicMock()]

        # Mock für Callbacks
        mock_eval_callback_instance = MagicMock()
        mock_checkpoint_callback_instance = MagicMock()
        mock_eval_callback.return_value = mock_eval_callback_instance
        mock_checkpoint_callback.return_value = mock_checkpoint_callback_instance

        # Mock für kein existierendes Modell
        mock_load_best_model.return_value = None

        # Mock für PPO
        mock_ppo_instance = MagicMock()
        mock_ppo.return_value = mock_ppo_instance

        train_agent()

        # Überprüfe ob learn mit korrekten Parametern aufgerufen wurde
        mock_ppo_instance.learn.assert_called_once()
        call_args = mock_ppo_instance.learn.call_args

        # Überprüfe die Parameter
        self.assertEqual(call_args[1]['total_timesteps'], 100000000)
    
    def test_train_agent_imports(self):
        """Testet ob alle notwendigen Imports vorhanden sind"""
        import train_rl_agent
        
        # Überprüfe ob die Funktionen importiert wurden
        self.assertTrue(hasattr(train_rl_agent, 'make_env'))
        self.assertTrue(hasattr(train_rl_agent, 'make_eval_env'))
        self.assertTrue(hasattr(train_rl_agent, 'load_best_model_if_exists'))
        self.assertTrue(hasattr(train_rl_agent, 'train_agent'))
        
        # Überprüfe ob die Funktionen aufrufbar sind
        self.assertTrue(callable(train_rl_agent.make_env))
        self.assertTrue(callable(train_rl_agent.make_eval_env))
        self.assertTrue(callable(train_rl_agent.load_best_model_if_exists))
        self.assertTrue(callable(train_rl_agent.train_agent))


if __name__ == '__main__':
    unittest.main()
