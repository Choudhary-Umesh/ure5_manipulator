from setuptools import setup

package_name = 'ure5_orchestrator'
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
    maintainer='UmeshChoudhary',
    maintainer_email='bhadalaumesh2001@gmail.com',
    description='Order orchestration for the UR5e pick-and-place cell',
    license='Apache-2.0',
    entry_points={
        'console_scripts': [
            'orchestrator = ure5_orchestrator.orchestrator:main',
            'gt_detector = ure5_orchestrator.gt_detector:main',
        ],
    },
)
