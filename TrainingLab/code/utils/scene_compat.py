"""Resolve SRC landmarks by full AMBF name, avoiding ghostEntry/ghostExit matches."""
from surgical_robotics_challenge.scene import Scene as SRCScene

class _ExactSceneObjects:
    def __init__(self, manager):
        self.manager = manager

    def get_obj_handle(self, name):
        landmarks = {f"{kind}{i}" for kind in ("Entry", "Exit") for i in range(1, 5)}
        if name in landmarks:
            name = "/ambf/env/" + name
        return self.manager.get_obj_handle(name)

    def __getattr__(self, name):
        return getattr(self.manager, name)

class Scene(SRCScene):
    """Keep upstream pose methods; qualify object lookups only during construction."""
    def __init__(self, simulation_manager):
        super().__init__(_ExactSceneObjects(simulation_manager))
        self.simulation_manager = simulation_manager

def require_insert_landmarks(scene):
    missing = [name for name in ("Entry1", "Exit1")
               if getattr(scene, "_" + name.lower(), None) is None]
    if missing:
        paths = ", ".join("/ambf/env/" + name for name in missing)
        raise RuntimeError(
            f"Insert scene landmarks unavailable: {paths}. "
            "Start AMBF with phantom scene (-l 0,1,3,4,13,14), "
            "verify their /State topics, then restart the training/evaluation process. "
            "Reset retries cannot repair a missing object handle."
        )
