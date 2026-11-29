import numpy as np
import json
import math
import time
import copy
import random
from data import pd
from pathlib import Path
import hashlib
import sys

ROOT = Path(__file__).parent
with open(f"{ROOT}/config.json", "r", encoding="utf-8") as f:
    CONFIG = json.load(f)
TRAIN, TEST = pd()
BIAS = INPUT = 0
WEIGHTS = EXPECTED = 1

def main():
    options = []
    for curr_model_id in range(CONFIG["experiment"]["runs"]):
        model = model_init()
        setI = {i for i in range(len(TRAIN[EXPECTED])//CONFIG["training"]["batch_size"])}
        for epoch in range(CONFIG["training"]["epochs"]):
            randomStart = setI.copy()
            while randomStart:
                i = random.choice(tuple(randomStart))
                randomStart.remove(i)
                model = run_batch(model, i)
        options.append(model)
    best = min(options, key=lambda x: test_model(x))
    
    with open(f"{ROOT}/config.json", "rb") as f:
        digest = hashlib.file_digest(f, "sha256")
    with open(f"{ROOT}/trained-models/model_{digest.hexdigest()}.txt", "w", encoding="utf-8") as f:
        json.dump(best, f, indent=4, default=lambda a: a.tolist())

    
def test_model(model):
    costs = []
    for i in range(len(TEST[EXPECTED])):
        output = run_model(TEST[INPUT][i], model)
        costs.append(cost(TEST[EXPECTED][i], output))
    return sum(costs)/len(costs)
        

def model_init():
    layers = CONFIG["model"]["hidden_layers"].copy()
    layers.append(10)
    prev = 784
    model = []
    for n in layers:
        w = np.random.normal(loc=0, scale=np.sqrt(2 / prev), size=(n, prev))
        b = np.full((n, 1), CONFIG["model"]["bias_initialization"])
        model.append([b,w])
        prev = n
    return model

def run_model(input, model):
    output = []
    next_ = input
    for l in range(len(model)):
        layer = model[l]
        next_ = (layer[WEIGHTS] @ next_) + layer[BIAS]
        output.append(next_)
        if l != len(model)-1:
            activate(next_)
    tmp = softmax(output[-1])
    output.append(tmp)
    
    return output

def run_batch(model, l):
    in_ = {}
    ou_ = {}
    iD = {}
    for i in range(CONFIG["training"]["batch_size"]):
        k = l*CONFIG["training"]["batch_size"] + i
        in_[i] = TRAIN[INPUT][k]
        iD[i] = TRAIN[EXPECTED][k]
        ou_[i] = run_model(in_[i], model)
    
    return bp(model, in_, iD, ou_)



def bp(model, inputSet, imageIDSet, outputSet):

    tunedModel = copy.deepcopy(model)
    weightTune = [np.zeros_like(layer[WEIGHTS]) for layer in model]
    biasTune = [np.zeros_like(layer[BIAS]) for layer in model]

    for ID in inputSet:
        y = imageIDSet[ID]
        input = inputSet[ID]
        output = outputSet[ID]
        s = output[-1]

        dsdz = -s[y] * s
        dsdz[y] = s[y] * (1 - s[y])
        partial = dsdz * (-1/s[y])

        for l in range(len(model)-1, -1, -1):
            prev = input if l == 0 else output[l-1]
            weightTune[l] += partial @ prev.T
            biasTune[l] += partial
            if l > 0:
                partial = (model[l][WEIGHTS].T @ partial) * (output[l-1] > 0)

    for l in range(len(model)):
        layer = tunedModel[l]
        weightAVG = weightTune[l] / len(inputSet)
        biasAVG = biasTune[l] / len(inputSet)
        layer[WEIGHTS] = layer[WEIGHTS] - weightAVG*CONFIG["training"]["learning_rate"]
        layer[BIAS] = layer[BIAS] - biasAVG*CONFIG["training"]["learning_rate"]

    return tunedModel





def activate(output):
    np.maximum(output, 0, out=output)

def softmax(z):
  exp_z = np.exp(z - np.max(z, axis=0))
  return exp_z / np.sum(exp_z, axis=0)

def cost(expected, output):
    prob = output[-1][expected][0]
    return -math.log(prob) if prob != 0 else float("inf")
    
if __name__ == "__main__":
    sys.exit(main())


    

