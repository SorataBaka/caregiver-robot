# Run by pixi when the environment is activated (see pixi.toml).
if [ -f "$PIXI_PROJECT_ROOT/ros2_ws/install/local_setup.sh" ]; then
    COLCON_CURRENT_PREFIX="$PIXI_PROJECT_ROOT/ros2_ws/install"
    . "$COLCON_CURRENT_PREFIX/local_setup.sh"
    unset COLCON_CURRENT_PREFIX

    # macOS only: ROS finds message libraries through DYLD_LIBRARY_PATH, but macOS
    # drops that variable when pixi starts a shell. Link them into the environment's
    # lib folder instead, which is always searched.
    if [ "$(uname)" = "Darwin" ]; then
        find "$PIXI_PROJECT_ROOT/ros2_ws/install" -path '*/lib/*.dylib' -maxdepth 3 \
            -exec ln -sf {} "$CONDA_PREFIX/lib/" \;
    fi
fi

# The robot uses ROS_DOMAIN_ID 4 (see robot/start.sh); match it unless already set
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-4}"
