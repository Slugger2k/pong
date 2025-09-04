#!/usr/bin/env python3
"""
Unit-Tests für die Trainings-Bereinigungsfunktionen
"""

import unittest
import tempfile
import os
import shutil
import sys
from unittest.mock import patch, MagicMock

# Füge das Hauptverzeichnis zum Python-Pfad hinzu
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cleanup_training import cleanup_old_files, cleanup_training_files, show_disk_usage


class TestCleanupTraining(unittest.TestCase):
    """Test-Klasse für die Trainings-Bereinigungsfunktionen"""
    
    def setUp(self):
        """Setup für Tests"""
        self.temp_dir = tempfile.mkdtemp()
        
    def tearDown(self):
        """Cleanup nach Tests"""
        shutil.rmtree(self.temp_dir)
    
    def test_cleanup_old_files_no_files(self):
        """Testet Bereinigung wenn keine Dateien vorhanden sind"""
        # Erstelle leeres Verzeichnis
        test_dir = os.path.join(self.temp_dir, "empty")
        os.makedirs(test_dir)
        
        # Sollte keine Fehler werfen
        cleanup_old_files(test_dir, "*.txt", max_files=5)
        self.assertTrue(os.path.exists(test_dir))
    
    def test_cleanup_old_files_under_limit(self):
        """Testet Bereinigung wenn weniger Dateien als Limit vorhanden sind"""
        test_dir = os.path.join(self.temp_dir, "under_limit")
        os.makedirs(test_dir)
        
        # Erstelle 3 Test-Dateien
        for i in range(3):
            with open(os.path.join(test_dir, f"test_{i}.txt"), "w") as f:
                f.write(f"test content {i}")
        
        # Bereinige mit Limit 5
        cleanup_old_files(test_dir, "*.txt", max_files=5)
        
        # Alle Dateien sollten noch da sein
        files = [f for f in os.listdir(test_dir) if f.endswith(".txt")]
        self.assertEqual(len(files), 3)
    
    def test_cleanup_old_files_over_limit(self):
        """Testet Bereinigung wenn mehr Dateien als Limit vorhanden sind"""
        test_dir = os.path.join(self.temp_dir, "over_limit")
        os.makedirs(test_dir)
        
        # Erstelle 10 Test-Dateien
        for i in range(10):
            with open(os.path.join(test_dir, f"test_{i}.txt"), "w") as f:
                f.write(f"test content {i}")
        
        # Bereinige mit Limit 5
        cleanup_old_files(test_dir, "*.txt", max_files=5)
        
        # Nur 5 Dateien sollten übrig bleiben
        files = [f for f in os.listdir(test_dir) if f.endswith(".txt")]
        self.assertEqual(len(files), 5)
    
    def test_cleanup_old_files_nonexistent_directory(self):
        """Testet Bereinigung eines nicht existierenden Verzeichnisses"""
        nonexistent_dir = os.path.join(self.temp_dir, "nonexistent")
        
        # Sollte keine Fehler werfen
        cleanup_old_files(nonexistent_dir, "*.txt", max_files=5)
    
    @patch('cleanup_training.get_config')
    def test_show_disk_usage(self, mock_get_config):
        """Testet die Anzeige der Speichernutzung"""
        # Mock-Konfiguration
        mock_config = MagicMock()
        mock_config.get_directory.side_effect = lambda dir_type, algorithm=None: {
            'checkpoints': os.path.join(self.temp_dir, 'checkpoints'),
            'tensorboard': os.path.join(self.temp_dir, 'tensorboard')
        }.get(dir_type, "")
        
        mock_get_config.return_value = mock_config
        
        # Erstelle Test-Verzeichnisse
        checkpoints_dir = os.path.join(self.temp_dir, 'checkpoints')
        os.makedirs(checkpoints_dir)
        
        # Erstelle einige Test-Dateien
        for i in range(3):
            with open(os.path.join(checkpoints_dir, f"test_{i}.zip"), "w") as f:
                f.write("test content" * 100)  # Etwas größere Datei
        
        # Teste die Funktion
        show_disk_usage()
        
        # Funktion sollte ohne Fehler ausgeführt werden
        self.assertTrue(True)
    
    def test_cleanup_training_files_integration(self):
        """Integrationstest für die Trainings-Bereinigung"""
        # Erstelle Test-Struktur
        checkpoints_dir = os.path.join(self.temp_dir, 'checkpoints')
        os.makedirs(checkpoints_dir)
        
        # Erstelle viele Test-Dateien
        for i in range(30):
            with open(os.path.join(checkpoints_dir, f"model_{i}.zip"), "w") as f:
                f.write(f"test content {i}")
        
        # Mock-Konfiguration
        with patch('cleanup_training.get_config') as mock_get_config:
            mock_config = MagicMock()
            mock_config.get_directory.side_effect = lambda dir_type, algorithm=None: {
                'checkpoints': checkpoints_dir,
                'tensorboard': os.path.join(self.temp_dir, 'tensorboard')
            }.get(dir_type, "")
            
            mock_get_config.return_value = mock_config
            
            # Führe Bereinigung durch
            cleanup_training_files()
            
            # Prüfe dass nur 20 Dateien übrig bleiben
            files = [f for f in os.listdir(checkpoints_dir) if f.endswith(".zip")]
            self.assertLessEqual(len(files), 20)


if __name__ == "__main__":
    unittest.main()
