"""
Train the full pipeline and persist it to disk for serving.

This is the entrypoint the API expects you to have run first -- it's
kept separate from main.py (which focuses on producing the paper's
comparison report) to draw a clean line between "train once, save
artifacts" and "serve predictions from saved artifacts", which is the
standard shape of a deployable ML pipeline.

Usage:
    python train_and_save.py
"""

import main

if __name__ == "__main__":
    print("Training pipeline and saving artifacts for the API...\n")
    main.run(save_artifacts=True)
