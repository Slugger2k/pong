#!/usr/bin/env python3
"""
Unit-Test für die optimierten A2C-Parameter
"""

import unittest
import numpy as np
from stable_baselines3 import A2C
from stable_baselines3.common.vec_env import DummyVecEnv
from pong_env import PongEnv
from config_manager import get_config


class TestA2CParameters(unittest.TestCase):
    """Test-Klasse für A2C-Parameter-Optimierung"""
    
    def setUp(self):
        """Setup für Tests"""
        self.config = get_config()
        self.env = DummyVecEnv([lambda: PongEnv()])
        
    def test_a2c_parameters_optimization(self):
        """Testet die optimierten A2C-Parameter"""
        # Lade A2C-Konfiguration
        a2c_config = self.config.get_algorithm_hyperparameters('a2c')
        
        # Überprüfe kritische Parameter (Konvertiere String zu Float)
        self.assertEqual(float(a2c_config['learning_rate']), 3e-4, 
                        "Learning rate sollte 3e-4 sein")
        self.assertEqual(a2c_config['n_steps'], 2048, 
                        "n_steps sollte 2048 sein")
        self.assertEqual(float(a2c_config['gae_lambda']), 0.95, 
                        "gae_lambda sollte 0.95 sein")
        self.assertEqual(float(a2c_config['ent_coef']), 0.01, 
                        "ent_coef sollte 0.01 sein")
        self.assertEqual(float(a2c_config['vf_coef']), 0.5, 
                        "vf_coef sollte 0.5 sein")
        self.assertTrue(a2c_config['normalize_advantage'], 
                       "normalize_advantage sollte True sein")
        
        # Überprüfe Netzwerk-Architektur
        network_arch = self.config.get_network_architecture('a2c')
        self.assertEqual(network_arch['pi'], [128, 128], 
                        "Policy-Netzwerk sollte [128, 128] sein")
        self.assertEqual(network_arch['vf'], [128, 128], 
                        "Value-Function-Netzwerk sollte [128, 128] sein")
        
    def test_a2c_model_creation(self):
        """Testet ob A2C-Modell mit neuen Parametern erstellt werden kann"""
        try:
            # Erstelle A2C-Modell mit optimierten Parametern
            model = A2C(
                "MlpPolicy",
                self.env,
                learning_rate=3e-4,
                n_steps=2048,
                gamma=0.99,
                gae_lambda=0.95,
                ent_coef=0.01,
                vf_coef=0.5,
                max_grad_norm=0.5,
                rms_prop_eps=1e-5,
                use_rms_prop=True,
                use_sde=False,
                sde_sample_freq=-1,
                normalize_advantage=True,
                policy_kwargs=dict(net_arch=dict(pi=[128, 128], vf=[128, 128])),
                verbose=0
            )
            
            # Teste kurzes Training
            model.learn(total_timesteps=1000)
            
            # Teste Vorhersage
            obs = self.env.reset()
            action, _ = model.predict(obs, deterministic=True)
            
            self.assertIsInstance(action, np.ndarray, 
                                "Model sollte gültige Aktionen zurückgeben")
            self.assertEqual(action.shape, (1,), 
                           "Action sollte Shape (1,) haben")
            
        except Exception as e:
            self.fail(f"A2C-Modell-Erstellung fehlgeschlagen: {e}")
    
    def test_reward_function_improvement(self):
        """Testet die verbesserte Reward-Funktion"""
        env = PongEnv()
        obs, _ = env.reset()
        
        # Simuliere verschiedene Spielsituationen
        total_reward = 0
        
        # Teste mehrere Schritte
        for _ in range(100):
            action = env.action_space.sample()
            obs, reward, done, truncated, info = env.step(action)
            total_reward += reward
            
            if done:
                obs, _ = env.reset()
        
        # Überprüfe dass Rewards im erwarteten Bereich liegen
        self.assertGreater(total_reward, -100, 
                          "Gesamtreward sollte nicht zu negativ sein")
        self.assertLess(total_reward, 100, 
                       "Gesamtreward sollte nicht zu positiv sein")
    
    def test_observation_space_consistency(self):
        """Testet die Konsistenz des Observation Space"""
        env = PongEnv()
        obs, _ = env.reset()
        
        # Überprüfe Observation Space
        self.assertEqual(env.observation_space.shape, (5,), 
                        "Observation Space sollte Shape (5,) haben")
        self.assertTrue(np.all(obs >= 0) and np.all(obs <= 1), 
                       "Observations sollten zwischen 0 und 1 normalisiert sein")
        
        # Teste mehrere Schritte
        for _ in range(50):
            action = env.action_space.sample()
            obs, _, done, truncated, _ = env.step(action)
            
            self.assertEqual(obs.shape, (5,), 
                           "Observation sollte immer Shape (5,) haben")
            self.assertTrue(np.all(obs >= 0) and np.all(obs <= 1), 
                           "Observations sollten immer normalisiert sein")
            
            if done:
                obs, _ = env.reset()


if __name__ == '__main__':
    unittest.main()
