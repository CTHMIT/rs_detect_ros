from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

_src = Path(__file__).with_name("bringup.launch.py")
spec = spec_from_file_location("rs_detect_ros_launch_file", str(_src))
mod = module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(mod)

generate_launch_description = mod.generate_launch_description
