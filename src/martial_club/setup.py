import os
from glob import glob
from setuptools import find_packages, setup

package_name = 'martial_club'

setup(
    name=package_name,
    version='1.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml') + glob('config/*.rviz')),
        (os.path.join('share', package_name, 'urdf'), glob('urdf/*.xacro')),
        (os.path.join('share', package_name, 'Models'), glob('Models/*.pt') + glob('Models/*.engine')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Team_Qboix',
    maintainer_email='roboconclaude@gmail.com',
    description='Robocon 2026 Martial Club — Part 1 of 3: Navigation, Vision, Brain FSM',
    license='Apache-2.0',
    extras_require={'test': ['pytest']},
    entry_points={
        'console_scripts': [
            # Brain FSM — mission sequencer (v2 is the active version)
            'drive_fsm_v2   = martial_club.drive_fsm_v2:main',
            'final_vis      = martial_club.vis_done:main',
            # Navigation
            'odom_navigator = martial_club.odom_navigator:main',
            # Vision (PyTorch — use on any machine)
            'symbol_detector     = martial_club.symbol_detector:main',
            # Vision (TensorRT — Jetson Orin optimised, ~10× faster)
            'symbol_detector_trt = martial_club.symbol_detector_trt:main',
        ],
    },
)
