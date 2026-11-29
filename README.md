# mnist-from-scratch

MNIST is the "hello world" of machine learning, so this is my hello.

## What I did

I wrote the core model and training (`training.py`, `data.py`) myself. I started from only a high-level explanation of how a neural net learns, then derived the actual implementation on my own using:

- **calculus**: the chain rule and partial derivatives, to work out backprop by hand
- **linear algebra**: matrix multiplication, transposes and outer products, to vectorize it
- **probability**: softmax and cross-entropy, plus the log-sum-exp trick to stop it blowing up into `nan`

There are no ML libraries, just NumPy. It's a fully connected network with ReLU hidden layers and a softmax output, trained with mini-batch SGD. The number and size of layers, learning rate, batch size and epochs all come from `config.json`. It trains several runs from different random starts and keeps whichever one does best on the test set.

Then I used AI to help build a dashboard around it, because I thought it'd be cool to actually watch the network learn. The dashboard adds:

- **live training**: test accuracy, loss and error curves (train vs test), and error per digit, so you can see which digits it learns first
- **the network drawn as rings**: pixels in the middle, each layer a ring, the strongest weights as threads. Hover a neuron to isolate it
- **receptive fields**: what every neuron is looking for, shown as a 28×28 image, including just what training has changed
- **confusion matrix**: which digits it mixes up
- **layer health**: weight distributions, update size per batch, and dead neurons
- **confident mistakes**: the test digits it gets wrong while being sure
- **a test tab**: draw a digit or pick one from the test set, watch it go through the network, and see the probabilities plus which pixels pushed it toward its answer
- **editing the config from the browser**: layers, learning rate, batch size, epochs and runs. The learning rate can even change mid-training

## running it

You need Python 3.11+ and NumPy. The dataset is already in `data/mnist.npz`.

```
pip install numpy
python app.py
```

That opens the dashboard at http://127.0.0.1:8000. Hit play (or space) to train.

- Only the learning rate can change while training. Everything else needs a reset first.
- When all runs finish, the best model gets saved to `trained-models/`.
- The test tab only uses saved models, so finish a run first.

If you just want to train without the dashboard:

```
python training.py
```

It reads `config.json` and saves the best model to `trained-models/` the same way.
