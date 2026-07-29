from setuptools import find_packages, setup

package_name = 'cone_detector'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Project Maintainers',
    maintainer_email='maintainers@example.com',
    description='YOLO-based 2D cone detection for downstream sensor fusion',
    license='Apache License 2.0',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'yolo_detector=cone_detector.yolo_detector:main',
        ],
    },
)
