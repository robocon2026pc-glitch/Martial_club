import os
import xacro
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.actions import IncludeLaunchDescription

def generate_launch_description():
    pkg_dir = get_package_share_directory('martial_club')
    ekf_config_path = os.path.join(pkg_dir, 'config', 'ekf.yaml')
    xacro_file = os.path.join(pkg_dir, 'urdf', 'robot.urdf.xacro')
    rviz_config_path = os.path.join(pkg_dir, 'config', 'navigation_config.rviz')
    robot_description_raw = xacro.process_file(xacro_file).toxml()
    zed_wrapper_package = get_package_share_directory('zed_wrapper')

    zed_launch_file = os.path.join(
        zed_wrapper_package,
        'launch',
        'zed_camera.launch.py'
    )

    rsp_node = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        name='robot_state_publisher',
        output='screen',
        parameters=[{
            'robot_description': robot_description_raw,
            'use_sim_time': False
        }]
    )

    rviz_node = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        output='screen',
        arguments=['-d', rviz_config_path]
    )

    ekf_node = Node(
        package='robot_localization',
        executable='ekf_node',
        name='ekf_filter_node',
        output='screen',
        parameters=[ekf_config_path]
    )

    navigator_node = Node(
        package='martial_club',
        executable='odom_navigator',
        name='odom_navigator',
        output='screen'
    )

    zed_override_path = os.path.join(pkg_dir, 'config', 'zed_override.yaml')

    zed_node = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(zed_launch_file),
        launch_arguments={
            'camera_model':    'zed2i',
            'publish_tf':      'false',   # RSP owns the entire TF tree
            'publish_map_tf':  'false',
            'publish_imu_tf':  'false',
            'ros_params_override_path': zed_override_path,
        }.items()
    )
    vision_node = Node(
        package='martial_club',
        executable='symbol_detector',
        name='symbol_detector',
        output='screen',
    )

    return LaunchDescription([
        rsp_node,
        ekf_node,
        navigator_node,
        zed_node,
        rviz_node,
        vision_node,   # rviz last so everything is ready when it opens
    ])