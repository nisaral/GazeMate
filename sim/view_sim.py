"""Open the MuJoCo viewer on the digital twin (drag the target with Ctrl+right-click)."""
from pathlib import Path

import mujoco
import mujoco.viewer

model = mujoco.MjModel.from_xml_path(str(Path(__file__).with_name("gazemate.xml")))
data = mujoco.MjData(model)
mujoco.viewer.launch(model, data)
