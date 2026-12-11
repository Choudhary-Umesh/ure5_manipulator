from glob import glob

from setuptools import setup

package_name = 'ure5_perception'
setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/models', glob('models/*.pt')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='UmeshChoudhary',
    maintainer_email='bhadalaumesh2001@gmail.com',
    description='YOLO item detector for the wrist RGB-D camera',
    license='Apache-2.0',
    entry_points={'console_scripts': ['yolo_detector = ure5_perception.yolo_detector:main']},
)
