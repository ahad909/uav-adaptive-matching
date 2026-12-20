CS867 Computer Vision
Quality-Aware Adaptive Feature Matching for Robust UAV Image Registration

See README.md for the complete setup and experiment instructions.
From this directory on Ubuntu with Python 3.10, run

    python3.10 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt
    python -m pytest -q -p no:cacheprovider

To run the example, copy Code/demo_inputs from the course ZIP into this
directory as demo_inputs. Then run

    python demo.py

Open demo_output/registration.jpg. For your own image pair, run

    python main.py sensed.png reference.png

The full experiment requires SUIRD v1.0 and v2.2. See README.md.
