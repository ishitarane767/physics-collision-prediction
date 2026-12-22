# Physics Collision Prediction from a Single Frame

> Can a CNN learn intuitive physics? A pymunk simulator generates scenes of two moving balls, and a ResNet-18 predicts from one image whether they will collide.

## Overview
Humans can glance at two moving objects and guess whether they'll collide. This project tests whether a standard CNN can learn the same intuition from a single rendered frame in which velocity is shown as arrows.

## Context & attribution
- Built for a Programming Club (PClub), IIT Kanpur task, originally titled *Newton's Cradle*.
- The simulator, dataset generation and model are my own.

## Method
1. **Simulation:** 2,000 scenes in a pymunk 2-D world with elastic walls. Each has two balls (radius 15) at random non-overlapping positions with random velocities.
2. **Rendering:** OpenCV draws the balls and their velocity vectors as arrows, at 400×400 px.
3. **Labelling:** each scene is simulated for 3 s at 60 fps, and the label is `will_collide = 1` if the balls touch.
4. **Model:** an ImageNet-pretrained ResNet-18 with a sigmoid head. BCE loss, Adam (lr 5e-4), batch size 32, 5 epochs.
5. **Split:** 1,600 training scenes and 400 test scenes.

## Results
From the notebook output, training loss fell from 0.56 to 0.49 over 5 epochs. Accuracy on the 400 test scenes was not computed in this version.

## Repository structure
```
notebooks/
  collision_prediction.ipynb
README.md
```

## Getting started
```bash
pip install pymunk opencv-python torch torchvision pandas tqdm
jupyter notebook notebooks/collision_prediction.ipynb
```

## Limitations & next steps
- Add test-set accuracy and ROC-AUC, plus a trivial baseline such as relative-velocity geometry.
- Train longer, and add harder scenes with more bodies, friction and obstacles.

## Tech stack
pymunk · OpenCV · PyTorch · torchvision · pandas
