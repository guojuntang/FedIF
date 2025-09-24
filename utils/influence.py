import torch
from torch.functional import F
from math import acos

def state_dict_without_bn_buffers(weights):
    """
    Returns a state_dict of the model excluding BatchNorm running_mean, running_var, and num_batches_tracked.
    """
    return {k: v for k, v in weights.items()
            if not ('running_mean' in k or 'running_var' in k or 'num_batches_tracked' in k)}

def cal_diff(weights, updated_weights):
    # remove BatchNorm buffers
    weights = state_dict_without_bn_buffers(weights)
    delta = {}
    for key in weights.keys():
        delta[key] = weights[key] - updated_weights[key]
    return delta

#def vectorized_grad(weights_diff, avg_lr = 1):
#    flatten_param = torch.cat([param.view(-1) for param in weights_diff.values()]) / avg_lr
#    return flatten_param
def vectorized_grad(weights_diff):
    flatten_param = torch.cat([param.view(-1) for param in weights_diff.values()]) 
    return flatten_param

def cal_influence(original_weights, model_weights, eval_grad):
    client_grad = cal_diff(original_weights, model_weights)
    vectorized_client_grad = vectorized_grad(client_grad) 
    vectorized_eval_grad = vectorized_grad(eval_grad) 
    # calculate L2 norm of the vectorized gradients
    influence = vectorized_client_grad @ vectorized_eval_grad / torch.norm(vectorized_client_grad)
    return influence

#def cal_influence(original_weights, model_weights, eval_weights, avg_lr_eval = 1):
#    client_grad = cal_diff(original_weights, model_weights)
#    eval_grad = cal_diff(original_weights, eval_weights)
#    vectorized_client_grad = vectorized_grad(client_grad) 
#    vectorized_eval_grad = vectorized_grad(eval_grad, avg_lr_eval) 
#    #influence = vectorized_client_grad @ vectorized_eval_grad
#    influence = F.cosine_similarity(vectorized_client_grad, vectorized_eval_grad, dim=0).item()
#    #influence = acos(influence) 
#    return influence


def get_averaging_weights(scores):
    sum_scores = sum(scores)
    weights_array = torch.tensor([score / sum_scores for score in scores],dtype=torch.float32)
    return weights_array

def normalize_round_scores(round_scores):
    min_score = min(round_scores)
    max_score = max(round_scores)
    for i in range(len(round_scores)):
        round_scores[i] = (round_scores[i] - min_score) / (max_score - min_score)


def update_global_scores(global_scores, idxs_users, round_scores, gamma):
    normalize_round_scores(round_scores)
    for i in range(len(round_scores)):
        global_scores [idxs_users[i]] = (1 - gamma) * global_scores[idxs_users[i]] + round_scores[i] * gamma