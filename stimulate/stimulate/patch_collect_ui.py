"""
patch_collect_ui.py - makes collect_ui.py use the NEW pick_place.py (glass lamps).

    python patch_collect_ui.py                 # patches ./collect_ui.py in place (a backup collect_ui.py.bak is kept)
    python patch_collect_ui.py path/to/collect_ui.py

What it adds (4 small edits, safe to run twice):
  1. a  --lamp-look  option  (glass | amber | frost | solid)
  2. pp.LAMP_LOOK = args.lamp_look   right before the World (scene) is built  -> pick_place.build_model() reads it
  3. check_lamp_look()  called after every scene (re)build: logs "[LAMP] glass look active ..." or a clear warning
"""
import shutil
import sys
from pathlib import Path

path = Path(sys.argv[1] if len(sys.argv) > 1 else "collect_ui.py")
src = path.read_text(encoding="utf-8")
if "check_lamp_look" in src:
    print("already patched - nothing to do")
    raise SystemExit(0)

EDITS = [
    # 1) command line option
    ('''    ap.add_argument("--tray-y", type=float, default=None, help="black tray centre y (m), positive = left")
''',
     '''    ap.add_argument("--tray-y", type=float, default=None, help="black tray centre y (m), positive = left")
    ap.add_argument("--lamp-look", default=pp.LAMP_LOOK, choices=list(pp.lamp_glass.LOOKS) if pp.lamp_glass else ["solid"],
                    help="halogen lamp appearance (glass | amber | frost | solid); needs lamp_glass.py next to pick_place.py")
'''),
    # 2) hand the look to pick_place BEFORE the world is built
    ('''        self.w = ui.World(self.scene, self.so101_dir, black, brown, self.lock, self.apply_drag)
''',
     '''        pp.LAMP_LOOK = args.lamp_look  # read by pick_place.build_model() -> lamp_glass.apply()
        self.w = ui.World(self.scene, self.so101_dir, black, brown, self.lock, self.apply_drag)
'''),
    # 3) verify after every (re)build
    ('''                             self.args.wrist_roll, self.log)
        self.close_renderer()
''',
     '''                             self.args.wrist_roll, self.log)
        self.close_renderer()
        self.check_lamp_look()
'''),
    # 4) the check itself
    ('''    def reset_camera(self):
''',
     '''    def check_lamp_look(self):
        """Is the glass look really inside the model that is being simulated / recorded?"""
        m = self.w.model
        n = sum(1 for g in range(m.ngeom) if "_glass" in (m.geom(g).name or ""))
        look = getattr(pp, "LAMP_LOOK", "solid")
        if look == "solid":
            self.log("[LAMP] look = solid (original lamps)")
        elif n:
            self.log(f"[LAMP] look '{look}' active: {n} glass geoms in the model (the recorded cameras see them too)")
        else:
            self.log(f"[LAMP] WARNING: look '{look}' requested but the model has no glass geoms. Is lamp_glass.py in this folder, "
                     "and does pick_place_ui.World build its model with pick_place.build_model()? (see the [WARN] lines above)")

    def reset_camera(self):
'''),
]
for old, new in EDITS:
    if src.count(old) != 1:
        raise SystemExit(f"cannot patch: expected exactly one occurrence of\n{old}\nin {path} (found {src.count(old)}). "
                         "Is this the collect_ui.py you sent me?")
    src = src.replace(old, new)
shutil.copy(path, str(path) + ".bak")
path.write_text(src, encoding="utf-8")
print(f"patched {path}  (backup: {path}.bak)")
