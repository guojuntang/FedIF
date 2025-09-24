#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Python version: 3.6
import copy
import torch
from torch.functional import F
import random
import numpy as np
import math

def get_noiseword():
    NoiseWord = ["0_Clean", "1_LabelNoise", "2_DataNoise", "3_GradientNoise", "4_Adversarial"]
    return NoiseWord

def add_gradient_noise(args, w, idxs):
    if (args.noise < 5):
        return w
    for i in range(len(w)):
        for key in w[i].keys():
            if idxs[i] % 4 == 0:
                if args.noise == 5:
                    noise = torch.tensor(np.random.normal(0, args.noiselevel, w[i][key].shape)).to(args.device)
                    ratio = torch.ones(w[i][key].shape).to(args.device)
                    w[i][key] = w[i][key] * (ratio + noise)
                if args.noise == 6:
                    noise = torch.tensor(np.random.normal(0, args.noiselevel, w[i][key].shape))
                    noise = noise.to(torch.float32)
                    noise = noise.to(args.device)
                    # print("original weight = ", w[i][key])
                    w[i][key] = noise
                if args.noise == 7:
                    w[i][key] = w[i][key] * -10
                if args.noise == 8:
                    w[i][key] = torch.ones(w[i][key].shape) * -1
    return w

def add_random_gradient(args, w, idxs):
    for i in range(len(w)):
        for key in w[i].keys():
            if idxs[i] % 10 == 0:
                # print(idxs[i])
                noise = torch.tensor(np.random.normal(0, args.noiselevel, w[i][key].shape))
                noise = noise.to(torch.float32)
                noise = noise.to(args.device)
                # print("original weight = ", w[i][key])
                w[i][key] = noise
                # print("noise weight = ", w[i][key])
    return w


def weighted_averaging(model_weights, weights):
    if weights is None or len(weights) == 0:
        return average_weights(model_weights)
    w_avg = copy.deepcopy(model_weights[0])
    for key in w_avg.keys():
        w_avg[key] = w_avg[key] * weights[0]

    for key in w_avg.keys():
        for i in range(1, len(model_weights)):
            w_avg[key] = w_avg[key] + weights[i] * model_weights[i][key]
    return w_avg


def average_weights(w):
    """
    Returns the average of the weights.
    """
    w_avg = copy.deepcopy(w[0])
    for key in w_avg.keys():
        for i in range(1, len(w)):
            w_avg[key] = w_avg[key] + w[i][key]
        w_avg[key] = torch.div(w_avg[key], len(w))
    return w_avg

def avgSV_weights(w, shapley,ori):
    """
        Returns the average of the weights.
    """
    w_avg = copy.deepcopy(ori)
    for key in w_avg.keys():
        for i in range(0, len(w)):
            w_avg[key] = w_avg[key] + (w[i][key]-ori[key]) * shapley[i]
    return w_avg

def avgSV_baseline(w, shapley, ori):
    """
        FedSV Shapley权值平均 beta=0.5
        Returns the average of the weights.
    """
    w_avg = copy.deepcopy(w[0])
    for key in w_avg.keys():
        w_avg[key] = w_avg[key] * shapley[0]
        for i in range(1, len(w)):
            w_avg[key] = w_avg[key] + w[i][key] * shapley[i]
        w_avg[key] = torch.div(w_avg[key], 2) + torch.div(ori[key], 2)
    return w_avg


"""
    p: The probabilities of each arm been picked in the first round
    C: The number of arms that been picked in each round
"""
def arms_selection(p,C):
    selected = []
    tuples = []
    for i in range(len(p)):
        tuples.append((i,p[i]))
    remain = 1
    for _ in range(C):
        rand = random.random()
        pre = 0
        for i in range(len(tuples)):
            if tuples[i][0] not in selected:
                if rand >= pre and rand < pre+tuples[i][1]/remain:
                    selected.append(i)
                    remain -= tuples[i][1]
                    break
                else:
                    pre += tuples[i][1]/remain
    return selected

def unbiased_selection(p):
    idxs = []
    while(len(idxs) < 2):
        idxs = []
        for i in range(len(p)):
            rand = random.random()
            if rand < p[i]:
                idxs.append(i)
    return idxs

def softmax(a,eta):
    s = 0
    p = np.zeros(len(a))
    for i in range(len(a)):
        s += math.exp(eta*a[i])
    for i in range(len(a)):
        p[i] = math.exp(eta*a[i])/s
    return p

def cal_diff(weights, updated_weights):
    grad = {}
    for key in weights.keys():
        grad[key] = weights[key] - updated_weights[key]
    return grad

def vectorized_grad(weights_diff, avg_lr = 1):
    flatten_param = torch.cat([param.view(-1) for param in weights_diff.values()]) / avg_lr
    return flatten_param

def cal_influence(original_weights, model_weights, eval_weights, avg_lr, avg_lr_eval):
    client_grad = cal_diff(original_weights, model_weights)
    eval_grad = cal_diff(original_weights, eval_weights)
    vectorized_client_grad = vectorized_grad(client_grad, avg_lr) 
    vectorized_eval_grad = vectorized_grad(eval_grad, avg_lr_eval) 
    influence = F.cosine_similarity(vectorized_client_grad, vectorized_eval_grad, dim=0).item()
    return influence

# Hessian-free influence function
def get_averaging_weights(partial_scores):
    weights_array = F.softmax(torch.tensor(partial_scores,dtype=torch.float32), dim=0)
    return weights_array


def krum_aggregate(local_weights, f=1):
    """
    KRUM selects the update that has the smallest sum of distances
    to its nearest (n-f-2) neighbors, where n is the total number of updates.
    f is the maximum number of Byzantine failures tolerated.
    """
    n = len(local_weights)
    distances = [[0]*n for _ in range(n)]
    
    # Flatten weights for distance calculations
    flat_weights = []
    for w in local_weights:
        flat = torch.cat([p.view(-1) for p in w.values()])
        flat_weights.append(flat)

    # Compute pairwise distances
    for i in range(n):
        for j in range(i+1, n):
            dist = (flat_weights[i] - flat_weights[j]).pow(2).sum().item()
            distances[i][j] = dist
            distances[j][i] = dist

    # Compute scores
    scores = []
    for i in range(n):
        sorted_dists = sorted(distances[i])
        # Sum of distances to the nearest (n-f-2) neighbors
        score = sum(sorted_dists[1:(n-f)])
        scores.append((score, i))

    # Select the update with the smallest score
    _, krum_index = min(scores, key=lambda x: x[0])
    return local_weights[krum_index]

def exp_details(args):
    print('\nExperimental details:')
    if args.gpu:
        print(f'    Environment   : CUDA {args.gpu}')
    else:
        print(f'    Environment   : CPU')
    print(f'    Dataset   : {args.dataset}')
    print(f'    Model     : {args.model}')
    print(f'    Optimizer : {args.optimizer}')
    print(f'    Learning  : {args.lr}')
    print(f'    Global Rounds   : {args.epochs}\n')

    print('    Federated parameters:')
    print(f'    Fraction of users  : {args.frac}')
    print(f'    Local Batch size   : {args.local_bs}')
    print(f'    Local Epochs       : {args.local_ep}\n')

    NoiseWord = get_noiseword()
    print('    Noise parameters:')
    if args.noise:
        print(f'    Noise  : {NoiseWord[args.noise]}')
        print(f'    NoiseLevel   : {args.noiselevel}')

    return