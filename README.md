# Semantic Equirectangular Visual Tracking in Lightweight 3D Building Reconstructions

A visual tracking system designed to align real-world **360° equirectangular images** with **synthetic views** rendered from **lightweight 3D building models**. It enables robust camera pose estimation and robot velocity control by combining **semantic segmentation**, **Gaussian Mixture** representations, and a **Virtual Visual Servoing** framework, with support for **frequency-domain acceleration** and **seamless equirectangular handling**.

This repository implements the system described in the paper:  
_"Semantic Equirectangular Visual Tracking in Lightweight 3D Building Reconstructions"_ (ICRA 2026)

---

## Table of Contents

- [Paper](#paper)
- [Features](#features)
- [Installation](#installation)
- [Usage](#usage)
- [Repository Structure](#repository-structure)

---

## Paper

**Semantic Equirectangular Visual Tracking in Lightweight 3D Building Reconstructions**

Hussein Loubani, Nathan Crombez, Jocelyn Buisson, Yassine Ruichek

IEEE International Conference on Robotics and Automation (ICRA), Vienna, Austria, June 2026.

[Accepted manuscript (PDF)](docs/SEGMVVS360_ICRA2026.pdf)

```bibtex
@inproceedings{loubani2026semantic,
  title     = {Semantic Equirectangular Visual Tracking in Lightweight 3{D} Building Reconstructions},
  author    = {Loubani, Hussein and Crombez, Nathan and Buisson, Jocelyn and Ruichek, Yassine},
  booktitle = {IEEE International Conference on Robotics and Automation (ICRA)},
  address   = {Vienna, Austria},
  year      = {2026}
}
```

---

## Features

- 360° panoramic image-based localization using equirectangular projections
- Synthetic-to-real semantic alignment via Gaussian Mixture matching
- Fast Gaussian mixture computation using **Fourier transforms**
- Seamless Gaussian mixture computation for **wrap-around continuity**
- Robust to frame skipping and dynamic occlusions
- Robot-agnostic velocity commands in the **camera frame**
- ROS-integrated pipeline with C++/Python nodes

---

## Installation

### 1. Clone and build the workspace

```bash
mkdir -p ~/catkin_ws/src
git clone https://github.com/husein-loubani/SEGMVVS-360.git ~/catkin_ws/src/SEGMVVS-360
cd ~/catkin_ws
catkin_make
source devel/setup.bash
```

### 2. Install dependencies
```bash
rosdep install --from-paths src --ignore-src -r -y
```

Install these separately if rosdep doesn't handle them:

- ROS (Noetic or Melodic)
- OpenCV
- ViSP (Visual Servoing Platform)
- PyTorch (for GM computation and FFT)
- OneFormer (for semantic segmentation)
  
---

## Usage

### 1. Launch your 360° camera and robot controller
Ensure:

- The 360° camera driver is publishing images
- Your robot controller is subscribing to velocity commands

### 2. Launch SEGMVVS-360:

```bash
roslaunch SEGMVVS360 SEGMVVS360.launch
```

### 3. (Optional) Launch Gaussian Mixture services:
```bash
roslaunch gaussian_mixture gaussian_mixture.launch
```

---

## Repository Structure

```
SEGMVVS-360/
├── SEGMVVS360/
│   ├── launch/
│   │   └── SEGMVVS360.launch
│   ├── nodes/
│   │   ├── SEGMVVS360.cpp
│   │   ├── real_image_publisher.py
│   │   └── building_segmentation.py
│   ├── srv/
│   │   └── building_segmentation.srv
│   ├── CMakeLists.txt
│   └── package.xml
├── docs/
│   └── SEGMVVS360_ICRA2026.pdf
└── gaussian_mixture/
    ├── launch/
    │   └── gaussian_mixture.launch
    ├── nodes/
    │   └── gaussian_mixture_server
    ├── srv/
    │   ├── ComputeGaussianMixture.srv
    │   ├── ComputeOrientedGaussianMixture.srv
    │   └── ComputePhotometricEllipticalGaussianMixture.srv
    ├── CMakeLists.txt
    └── package.xml
```
