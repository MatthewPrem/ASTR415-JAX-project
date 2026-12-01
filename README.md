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

Alternative installations:
To use an Nvidia GPU, run `pip install -U "jax[cuda13]"`. Make sure you have
the correct Nvidia drivers installed!
To use Google TPUs, run `pip install -U "jax[tpu]"`

For the Non-Uniform Fast Fourier Transform demonstration, please refer to the
Google Colab notebooks at the following links, if you have ANY access issues, 
please send the access request and email lmoreau@terpmail.umd.edu
Standard version, no JIT compilation: 
https://colab.research.google.com/drive/16X6gFVvqfNl3tpHuMith4U9iToxoCw97?usp=sharing
JAX implementation, JIT compilation: 
https://colab.research.google.com/drive/1w18Z4OGmtb47f4mY7USLrRDbdFjD2Rt0?usp=sharing

Instructions for running:
1) Connect to a runtime: Due to time constraints, there is not a vmap 
implementation (which could provide additional acceleration). I would suggest
sticking to the default CPU runtime, but if you are curious about exploring
different options, you can go to the runtime selection in the top right corner.

2) To save files, uncomment the lines in the script including the "files.download" 
command. Otherwise, these stay commented out so that the script does not 
automatically download files to your machine.

3) There is a speed comparison between JAX in JIT and "eager" mode, displaying 
the speedup due to compilation over not doing so. This is not a fully genuine
speedup however, as numpy has some speedup over a JAX eager implementation. 
This comparison would be a prudent and valuable extension

4) To see simulation results for the following initial conditions, view the mp4 
files, with the JAX based implementation denoted with the _jax suffix in the 
file name.
