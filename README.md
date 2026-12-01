# arknights-fk

Claude Code plugin with one skill, `arknights-fk`:

- **Count frame kills (FK) from OBS recordings.** The cost bar fills once per cost point (30 game ticks), so `fk_video.py` turns every recorded frame into a game tick, regardless of 1x/2x speed, pauses or duplicated frames, and lays out one tile per tick for reading the last enemy's shadow and the full enemy counter.
- **Retime a skill stop to 1FK with computer use** on the Google Play Games client: let auto-deploy run, pause, take manual control, step a few ticks at a time and press the skill stop while paused. `cost_bar_screen.py` reads the cost bar from the screen while paused.

See [skills/arknights-fk/SKILL.md](skills/arknights-fk/SKILL.md) (Japanese) for the FK definition, workflow, game mechanics that were verified, and the CF-8 recipe.

Requirements: Python 3 with `opencv-python`, `numpy`, `Pillow` (Windows for the screen reader).

Install as a local plugin marketplace:

```
/plugin marketplace add holmesfems/arknights-fk
/plugin install arknights-fk@arknights-fk
```
