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

    for l in range(len(model)-1, -1, -1):
        layer = tunedModel[l]
        w = model[l][WEIGHTS]
        b = model[l][BIAS]
        for o in range(len(w)):
            for i in range(len(w[o])):
                weightTune = []
                for ID in inputSet:
                    y = imageIDSet[ID]
                    input = inputSet[ID]
                    output = outputSet[ID]
                    partial = {o: input[i]} if l == 0 else {o: output[l-1][i]}
                    nCount = len(output[l+1]) if l+1 < len(model) else 0
                    affected = [i for i in range(nCount)]
                    affector = [o]
                    for k in range(l+1, len(model)):
                        next_ = {}
                        for a in affected:
                            effects = 0
                            for e in affector:
                                if output[k-1][e] == 0:
                                    continue
                                effects += model[k][WEIGHTS][a][e] * partial.get(e, 1)
                            next_[a] = effects
                        affector = affected
                        nCount = len(output[k+1])
                        affected = [i for i in range(nCount)]
                        partial = next_
                    s = output[-1]
                    gradient = sum(partial.get(k, 0) * (s[y]*(1-s[y]) if k == y else -s[y]*s[k]) for k in range(len(s))) * (-1/s[y])
                    weightTune.append(gradient)

                weightAVG = sum(weightTune) / len(weightTune)
                layer[WEIGHTS][o][i] = layer[WEIGHTS][o][i] - weightAVG[0]*CONFIG["training"]["learning_rate"]

        for target in range(len(b)):
            biasTune = []
            for ID in inputSet:
                y = imageIDSet[ID]
                output = outputSet[ID]
                partial = {target: 1}
                nCount = len(output[l+1]) if l+1 < len(model) else 0
                affected = [i for i in range(nCount)]
                affector = [target]
                for k in range(l+1, len(model)):
                    next_ = {}
                    for a in affected:
                        effects = 0
                        for e in affector:
                            if output[k-1][e] == 0:
                                continue
                            effects += model[k][WEIGHTS][a][e] * partial.get(e, 1)
                        next_[a] = effects
                    affector = affected
                    nCount = len(output[k+1])
                    affected = [i for i in range(nCount)]
                    partial = next_
                s = output[-1]
                gradient = sum(partial.get(k, 0) * (s[y]*(1-s[y]) if k == y else -s[y]*s[k]) for k in range(len(s))) * (-1/s[y])
                biasTune.append(gradient)

            biasAVG = sum(biasTune) / len(biasTune)
            layer[BIAS][target] = layer[BIAS][target] - biasAVG[0]*CONFIG["training"]["learning_rate"]
    
    return tunedModel





def activate(output):
    for i in range(len(output)):
        output[i] = max(0, output[i])

def softmax(z):
  exp_z = np.exp(z - np.max(z, axis=0))
  return exp_z / np.sum(exp_z, axis=0)

def cost(expected, output):
    prob = output[-1][expected][0]
    return -math.log(prob) if prob != 0 else float("inf")
    
if __name__ == "__main__":
    sys.exit(main())


    

