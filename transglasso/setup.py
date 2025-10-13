from setuptools import setup, find_packages

setup(
    name='transglasso',
    version='0.1.0',
    description='Trans-Glasso: A Transfer Learning Approach to Precision Matrix Estimation',
    author='Authors',
    author_email='contact@example.com',
    packages=find_packages(),
    install_requires=[
        'numpy>=1.21',
        'scipy>=1.7',
        'scikit-learn>=1.0',
        'cvxpy>=1.2',
        'joblib>=1.1',
        'pandas>=1.3',
        'matplotlib>=3.5'
    ],
    classifiers=[
        'Development Status :: 3 - Alpha',
        'Programming Language :: Python :: 3',
        'License :: OSI Approved :: MIT License',
        'Topic :: Scientific/Engineering :: Mathematics',
    ],
    python_requires='>=3.8',
)
