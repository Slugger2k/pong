# UI-Konfiguration Dokumentation

## Übersicht

Die UI-Einstellungen werden jetzt zentral in der `config.yml` verwaltet und von allen UI-Dateien verwendet. Dies ermöglicht eine konsistente Konfiguration und einfache Anpassung der UI-Parameter.

## Konfiguration

### UI-Einstellungen in `config.yml`

```yaml
ui:
  window_width: 800      # Fensterbreite in Pixeln
  window_height: 600     # Fensterhöhe in Pixeln
  fps: 120              # Ziel-FPS für das Spiel
  show_fps: true        # FPS-Anzeige ein-/ausschalten
  show_score: true      # Punktestand-Anzeige ein-/ausschalten
  show_algorithm: true  # Algorithmus-Information anzeigen
```

### Standardwerte

Falls die UI-Einstellungen nicht in der Konfiguration definiert sind, werden folgende Standardwerte verwendet:

- `window_width`: 600
- `window_height`: 400
- `fps`: 60
- `show_fps`: true
- `show_score`: true
- `show_algorithm`: true

## Implementierte UI-Dateien

### 1. `pong_ui.py` (Mensch vs Mensch)

**Verwendete Einstellungen:**
- `window_width`, `window_height`: Fenstergröße
- `fps`: Ziel-FPS
- `show_fps`: FPS-Anzeige
- `show_score`: Punktestand-Anzeige

**Neue Features:**
- FPS-Zähler mit Echtzeit-Anzeige
- Konfigurierbare FPS-Begrenzung
- Ein-/ausschaltbare UI-Elemente

### 2. `pong_rl_ui.py` (Mensch vs AI / AI vs AI)

**Verwendete Einstellungen:**
- `window_width`, `window_height`: Fenstergröße
- `fps`: Ziel-FPS
- `show_fps`: FPS-Anzeige
- `show_score`: Punktestand-Anzeige
- `show_algorithm`: Algorithmus-Information

**Neue Features:**
- Automatische Erkennung des verwendeten Algorithmus (PPO, A2C, DQN)
- Anzeige des Algorithmus-Namens
- FPS-Zähler mit Echtzeit-Anzeige
- Konfigurierbare FPS-Begrenzung
- Ein-/ausschaltbare UI-Elemente

### 3. `demo_rl_ui.py` (Demo-Modus)

**Verwendete Einstellungen:**
- `window_width`, `window_height`: Fenstergröße
- `fps`: Ziel-FPS
- `show_fps`: FPS-Anzeige
- `show_score`: Punktestand-Anzeige
- `show_algorithm`: Algorithmus-Information

**Neue Features:**
- Anzeige "Zufälliger Agent (Demo)" als Algorithmus
- FPS-Zähler mit Echtzeit-Anzeige
- Konfigurierbare FPS-Begrenzung
- Ein-/ausschaltbare UI-Elemente

## Technische Details

### ConfigManager Integration

Alle UI-Dateien verwenden jetzt den `ConfigManager`:

```python
from config_manager import get_config

# Konfiguration laden
config = get_config()
ui_config = config.get_ui_config()

# UI-Einstellungen verwenden
self.width = width or ui_config.get('window_width', 600)
self.height = height or ui_config.get('window_height', 400)
self.target_fps = ui_config.get('fps', 60)
```

### FPS-Berechnung

Die FPS-Berechnung wurde in allen UI-Dateien implementiert:

```python
# FPS berechnen und begrenzen
self.fps_counter += 1
self.fps_timer += self.fps.get_time()

if self.fps_timer >= 1000:  # Jede Sekunde
    self.current_fps = self.fps_counter
    self.fps_counter = 0
    self.fps_timer = 0

self.fps.tick(self.target_fps)
```

### Algorithmus-Erkennung

In `pong_rl_ui.py` wird der verwendete Algorithmus automatisch erkannt:

```python
def _get_algorithm_info(self):
    """Gibt die Informationen zum Algorithmus zurück"""
    if self.model is not None:
        if isinstance(self.model, PPO):
            return "PPO"
        elif isinstance(self.model, A2C):
            return "A2C"
        elif isinstance(self.model, DQN):
            return "DQN"
    return "Kein Modell"
```

## Tests

### Unit-Tests

Neue Unit-Tests in `tests/test_ui_config.py`:

- `test_get_ui_config`: Testet das korrekte Laden der UI-Konfiguration
- `test_ui_config_defaults`: Testet Standardwerte für fehlende Einstellungen
- `test_ui_config_validation`: Testet die Validierung der Konfiguration
- `test_ui_config_reload`: Testet das Neuladen der Konfiguration
- `test_ui_config_types`: Testet die Datentypen der Konfiguration

### Test-Ausführung

```bash
python3 -m pytest tests/test_ui_config.py -v
```

## Vorteile der neuen Implementierung

1. **Zentrale Konfiguration**: Alle UI-Einstellungen an einem Ort
2. **Konsistenz**: Alle UI-Dateien verwenden die gleichen Einstellungen
3. **Flexibilität**: Einfache Anpassung der UI-Parameter ohne Code-Änderungen
4. **Wartbarkeit**: Weniger Code-Duplikation
5. **Erweiterbarkeit**: Einfaches Hinzufügen neuer UI-Einstellungen

## Beispiel-Konfigurationen

### Hohe Performance (Gaming)
```yaml
ui:
  window_width: 1920
  window_height: 1080
  fps: 144
  show_fps: true
  show_score: true
  show_algorithm: true
```

### Niedrige Performance (Entwicklung)
```yaml
ui:
  window_width: 800
  window_height: 600
  fps: 60
  show_fps: false
  show_score: true
  show_algorithm: false
```

### Minimal (Debugging)
```yaml
ui:
  window_width: 600
  window_height: 400
  fps: 30
  show_fps: true
  show_score: false
  show_algorithm: false
```

## Migration

### Vor der Änderung
- Fest codierte Werte in jeder UI-Datei
- Inkonsistente Fenstergrößen (600x400 vs 800x600)
- Feste FPS-Werte (60)
- Keine konfigurierbaren UI-Elemente

### Nach der Änderung
- Zentrale Konfiguration in `config.yml`
- Konsistente Fenstergrößen (800x600)
- Konfigurierbare FPS (120)
- Ein-/ausschaltbare UI-Elemente
- Echtzeit-FPS-Anzeige
- Algorithmus-Information

## Kompatibilität

Die Änderungen sind vollständig abwärtskompatibel:

- Bestehende Aufrufe ohne Parameter funktionieren weiterhin
- Standardwerte werden verwendet, falls keine Konfiguration vorhanden ist
- Alle UI-Dateien können weiterhin mit expliziten Parametern aufgerufen werden
