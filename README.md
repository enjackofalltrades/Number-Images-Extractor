# Number-Images-Extractor

Recognizes handwritten digits with a small neural network whose weights are evolved by a genetic algorithm instead of being trained with backpropagation. A university Genetic Algorithms course project.

## How it works

- **Network:** input layer, 64 hidden neurons (ReLU) and 10 outputs (softmax), written with NumPy.
- **Chromosome:** all weights and biases as one flat vector.
- **Fitness:** classification accuracy on the training set, evaluated in parallel with `multiprocessing`.
- **Evolution:** rank-based roulette selection, fitness-weighted crossover, mutation that can pull genes toward the best solution, and elitism.

## Setup

Requires Python 3.10 or later with Tkinter.

```bash
git clone https://github.com/enjackofalltrades/Number-Images-Extractor.git
cd Number-Images-Extractor
pip install numpy scipy scikit-learn matplotlib pillow
python gui.py
```

The app opens with the 8x8 scikit-learn digits dataset and a saved model, so you can try **Random Test Digit** right away.

## Project layout

```
gui.py              desktop app
run_ga_digits.py    command-line training
neuro/              neural network, genetic algorithm, data loading, image processing
models/             saved weights
results/            training history
Samples/            test images
```

## MNIST

Download the four MNIST files, unzip them into `Data/MNIST/`, then either pick **mnist** in the app or train from the command line:

```bash
python run_ga_digits.py
```

This trains on 5,000 MNIST images (population 200, up to 800 generations) and saves the best weights.

## Known limitations

- **Upload Photo** follows the selected model, but the 8x8 scikit-learn model often misreads real handwriting. Use the MNIST model for photos.
- The **uci** dataset option currently fails while loading.
