# Experiments

Notebooks for trying things out before they go into the robot code in `ros2_ws/`.

    chris/    Chris's notebooks (harness, navigation, lidar, ...)
    tana/     Tana's notebooks
    data/     recordings and datasets, not in git (see data/README.md)

Everyone works in their own folder, so notebooks never clash in git. Copy something into
`ros2_ws/src/caregiver/` once it works and the robot should use it.

## Running notebooks

    pixi run lab         # opens Jupyter Lab in this folder, with ROS and the models ready

In VS Code, open a notebook and pick the kernel `.pixi/envs/default/bin/python`
(Select Kernel > Python Environments). Code that uses ROS (rclpy, topics) only works
from `pixi run lab`, because VS Code doesn't load the ROS setup.

Each `00_start_here.ipynb` shows how to import the robot's own code (`caregiver.*`) and
run the models on a picture.

Name notebooks with a number and what they try, e.g. `01_lidar_scan.ipynb`, and clear
big outputs (images, videos) before committing, to keep the repository small.
