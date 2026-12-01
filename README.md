# ASTR415-JAX-project

To run these programming demonstrations locally on your machine, the JAX
environment must first be set up. Depending on the hardware and operating
systems available to you, the exact installation steps may vary. This README
walks you through installing a baseline JAX installation that will work on
Linux, MacOS, and Windows systems. These setup instructions assume that you
have access to a UNIX-style command line and have Python3, git, and ffmpeg
installed. Windows users are encouraged to run these commands in the Windows
Subsystem for Linux (WSL2), particularly if you intend to use Nvidia GPUs for
execution.

1) Navigate to a directory where you would like to install this repository.
2) Run `git clone git@github.com:MatthewPrem/ASTR415-JAX-project.git` to 
clone this repository.
3) Run `cd ASTR415-JAX-project` to set your current working directory to this
project.
4) Run `python3 -m venv .` to create a virtual environment in this directory.
This virtual environment will be where we install JAX
5) Run `source bin/activate` to enter the virtual environment
6) Run `pip install -U matplotlib` to install matplotlib into the virtual
environment.
7) Run `pip install -U jax` to install JAX into the virtual environment. This
may take some time. If you want to utilize hardware acceleration in addition
to JIT, see the alternative installations below.
8) To test for a successful installation, run `python3 jax_test.py`. If this
program runs without errors, then installation was successful.
9) Run `python3 nbody_tests.py` to run an n-body simulation and measure the
time it takes to run an N-body simulation with 200 objects for 1000 time
steps, and the energy difference between using a standard Verlet integration
scheme and the Bullfrog integration scheme.
10) Run `python3 nobdy_video` to create a video of the system.

Alternative installations:
To use an Nvidia GPU, run `pip install -U "jax[cuda13]"`. Make sure you have
the correct Nvidia drivers installed!
To use Google TPUs, run `pip install -U "jax[tpu]"`

For the Non-Uniform Fast Fourier Transform demonstration, please refer to the
Google Colab notebook at the following link:
Make sure you select "TPU" in the resources dropdown menu!
