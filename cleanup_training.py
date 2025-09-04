#!/usr/bin/env python3
"""
Skript zur Bereinigung alter Trainings-Dateien für bessere Performance
"""

import os
import glob
import shutil
from config_manager import get_config


def cleanup_old_files(directory, pattern, max_files=50):
    """Bereinigt alte Dateien und behält nur die neuesten"""
    if not os.path.exists(directory):
        print(f"Verzeichnis {directory} existiert nicht.")
        return
    
    files = glob.glob(os.path.join(directory, pattern))
    if len(files) > max_files:
        print(f"Bereinige {len(files) - max_files} alte Dateien in {directory}...")
        # Sortiere nach Änderungsdatum (neueste zuerst)
        files.sort(key=os.path.getmtime, reverse=True)
        
        # Lösche die ältesten Dateien
        for old_file in files[max_files:]:
            try:
                os.remove(old_file)
                print(f"  Gelöscht: {os.path.basename(old_file)}")
            except Exception as e:
                print(f"  Fehler beim Löschen von {old_file}: {e}")
    else:
        print(f"Keine Bereinigung nötig in {directory} ({len(files)} Dateien)")


def cleanup_training_files():
    """Bereinigt alte Trainings-Dateien"""
    config = get_config()
    
    print("=== Bereinigung alter Trainings-Dateien ===")
    
    # Bereinige Checkpoints
    checkpoints_dir = config.get_directory('checkpoints')
    cleanup_old_files(checkpoints_dir, "*.zip", max_files=20)
    
    # Bereinige TensorBoard-Logs (behalte nur die neuesten Sessions)
    for algorithm in ['ppo', 'a2c', 'dqn']:
        tensorboard_dir = config.get_directory('tensorboard', algorithm)
        if os.path.exists(tensorboard_dir):
            # Finde alle TensorBoard-Sessions
            sessions = [d for d in os.listdir(tensorboard_dir) 
                       if os.path.isdir(os.path.join(tensorboard_dir, d))]
            if len(sessions) > 5:  # Behalte nur die 5 neuesten Sessions
                print(f"Bereinige TensorBoard-Logs für {algorithm}...")
                sessions.sort(key=lambda x: os.path.getmtime(os.path.join(tensorboard_dir, x)), 
                            reverse=True)
                for old_session in sessions[5:]:
                    old_path = os.path.join(tensorboard_dir, old_session)
                    try:
                        shutil.rmtree(old_path)
                        print(f"  Gelöscht: {old_session}")
                    except Exception as e:
                        print(f"  Fehler beim Löschen von {old_session}: {e}")
            else:
                print(f"Keine TensorBoard-Bereinigung nötig für {algorithm} ({len(sessions)} Sessions)")
    
    print("=== Bereinigung abgeschlossen ===")


def show_disk_usage():
    """Zeigt die aktuelle Speichernutzung der Trainings-Dateien"""
    config = get_config()
    
    print("=== Aktuelle Speichernutzung ===")
    
    # Checkpoints
    checkpoints_dir = config.get_directory('checkpoints')
    if os.path.exists(checkpoints_dir):
        files = glob.glob(os.path.join(checkpoints_dir, "*.zip"))
        total_size = sum(os.path.getsize(f) for f in files)
        print(f"Checkpoints: {len(files)} Dateien, {total_size / 1024 / 1024:.1f} MB")
    
    # TensorBoard-Logs
    total_tb_size = 0
    total_tb_sessions = 0
    for algorithm in ['ppo', 'a2c', 'dqn']:
        tensorboard_dir = config.get_directory('tensorboard', algorithm)
        if os.path.exists(tensorboard_dir):
            sessions = [d for d in os.listdir(tensorboard_dir) 
                       if os.path.isdir(os.path.join(tensorboard_dir, d))]
            total_tb_sessions += len(sessions)
            for session in sessions:
                session_path = os.path.join(tensorboard_dir, session)
                total_tb_size += sum(os.path.getsize(os.path.join(dirpath, filename))
                                   for dirpath, dirnames, filenames in os.walk(session_path)
                                   for filename in filenames)
    
    print(f"TensorBoard-Logs: {total_tb_sessions} Sessions, {total_tb_size / 1024 / 1024:.1f} MB")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Bereinigung alter Trainings-Dateien")
    parser.add_argument("--show-usage", action="store_true", 
                       help="Zeigt die aktuelle Speichernutzung an")
    parser.add_argument("--cleanup", action="store_true",
                       help="Führt die Bereinigung durch")
    
    args = parser.parse_args()
    
    if args.show_usage:
        show_disk_usage()
    elif args.cleanup:
        cleanup_training_files()
    else:
        print("Verwende --show-usage oder --cleanup")
        show_disk_usage()
        print("\nFühre Bereinigung mit --cleanup durch")
