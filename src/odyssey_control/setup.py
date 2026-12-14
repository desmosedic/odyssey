from setuptools import setup

package_name = 'odyssey_control'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    description='Closed-loop velocity control using odometry feedback.',
    license='Apache-2.0',
    entry_points={
        'console_scripts': [
            'closed_loop_controller = odyssey_control.closed_loop_controller:main',
        ],
    },
)
