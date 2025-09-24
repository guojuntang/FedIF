import numpy as np
import torch
import torch.nn as nn
from collections import OrderedDict
import copy
import logging
from torch.utils.data import DataLoader, Subset, TensorDataset


def gen_noisy_clients_vector(args):
    np.random.seed(args.seed)
    gamma_s = np.array([0.] * args.num_users)
    gamma_s[:int(args.level_n_system*args.num_users)] = 1.
    np.random.shuffle(gamma_s)
    gamma_c_initial = np.random.rand(args.num_users)
    gamma_c_initial = (args.level_n_upperb - args.level_n_lowerb) * \
        gamma_c_initial + args.level_n_lowerb
    gamma_c = gamma_s * gamma_c_initial
    return gamma_c, gamma_s

def gen_label_noise(args, y_train,  n_classes, dict_users):
    gamma_c, gamma_s = gen_noisy_clients_vector(args)
    y_train_noisy = copy.deepcopy(y_train)

    real_noise_level = np.zeros(args.num_users)
    for i in np.where(gamma_c > 0)[0]:
        sample_idx = np.array(list(dict_users[i]))
        prob = np.random.rand(len(sample_idx))
        noisy_idx = np.where(prob <= gamma_c[i])[0]
        y_train_noisy[sample_idx[noisy_idx]] = np.random.randint(
            0, n_classes, len(noisy_idx))
        noise_ratio = np.mean(
            y_train[sample_idx] != y_train_noisy[sample_idx])
        logging.info("Client %d, noise level: %.4f (%.4f), real noise ratio: %.4f" % (
            i, gamma_c[i], gamma_c[i] * 0.9, noise_ratio))
        real_noise_level[i] = noise_ratio

    return (y_train_noisy, gamma_s, real_noise_level)

# generate data noise to raw data
def gen_data_noise(args, x_train, dict_users):
    gamma_c, _ = gen_noisy_clients_vector(args)
    x_train_noisy = copy.deepcopy(x_train)
    for i in np.where(gamma_c > 0)[0]:
        sample_idx = np.array(list(dict_users[i]))
        prob = np.random.rand(len(sample_idx))
        noisy_idx = np.where(prob <= gamma_c[i])[0]
        noise_shape = x_train_noisy[sample_idx[noisy_idx]].shape
        noise = np.random.normal(args.level_n_mean, args.level_n_std, noise_shape).astype(np.float32)
        x_train_noisy[sample_idx[noisy_idx]] = np.clip(x_train_noisy[sample_idx[noisy_idx]] + noise, 0, 255).astype(np.uint8)

    return x_train_noisy, gamma_c

# generate data noise to normalized data, return a dataset
def gen_noisy_dataset(args, dataset, dict_users):
    gamma_c, _ = gen_noisy_clients_vector(args)
    new_dataset = []
    noisy_idx = np.array([], dtype=int)
    for i in np.where(gamma_c > 0)[0]:
        sample_idx = np.array(list(dict_users[i]))
        prob = np.random.rand(len(sample_idx))
        noisy_idx = np.concatenate((noisy_idx, np.where(prob <= gamma_c[i])[0]), dtype=int)
    for i in range(len(dataset)):
        feature, label = dataset[i]
        if i in noisy_idx:
            # add noise
            noise = torch.tensor(np.random.normal(args.level_n_mean, args.level_n_std, feature.shape), dtype=torch.float32)
            new_data = feature + noise
            clip_data = torch.clamp(new_data, -1, 1)
            new_dataset.append((clip_data, label))
        else:
            # clean data
            new_dataset.append((feature, label))

    return new_dataset


def add_gradient_noise(args, w, gamma_c_i):
    if gamma_c_i == 0:
        return w
    flatten_params, param_shapes = flatten_to_state_dict(w)
    noise = np.random.normal(args.level_n_mean, args.level_n_std, flatten_params.size()).astype(np.float32)
    noise = torch.tensor(noise, device=args.device)
    flatten_params += noise
    return unflatten_from_state_dict(flatten_params, param_shapes)


def flatten_to_state_dict(w):
    param_shapes = {}
    flattened_params = []

    for name, param in w.items():
        param_shapes[name] = param.shape
        flattened_params.append(param.flatten())

    return torch.cat(flattened_params), param_shapes

def unflatten_from_state_dict(flattened_params, param_shapes):
    state_dict = OrderedDict()
    offset = 0
    for name, shape in param_shapes.items():
        num_elements = int(torch.prod(torch.tensor(shape)).item())
        param_data = flattened_params[offset:offset + num_elements].view(shape)
        state_dict[name] = param_data
        offset += num_elements
    return state_dict


def pgd_attack(args, model, images, labels, eps=0.03, alpha=0.01, iters=20) :
    images = images.to(args.device)
    labels = labels.to(args.device)
    loss = nn.CrossEntropyLoss()
        
    ori_images = images.data
        
    for i in range(iters) :    
        images.requires_grad = True
        outputs = model(images)

        model.zero_grad()
        cost = loss(outputs, labels).to(args.device)
        cost.backward()

        adv_images = images + alpha*images.grad.sign()
        eta = torch.clamp(adv_images - ori_images, min=-eps, max=eps)
        images = torch.clamp(ori_images + eta, min=0, max=1).detach_()
            
    return images.detach_()

def fgsm_attack(args, model, loss, images, labels, eps = 0.03): 
    images = images.to(args.device)
    labels = labels.to(args.device)
    images.requires_grad = True
            
    outputs = model(images)
    
    model.zero_grad()
    cost = loss(outputs, labels).to(args.device)
    cost.backward()
    
    attack_images = images + eps*images.grad.sign()
    attack_images = torch.clamp(attack_images, 0, 1)
    
    return attack_images.detach_()

# generate data noise to normalized data, return a dataset
def gen_adv_dataset(args, model, dataset, idxs, gamma_c_i):
    noisy_idx = np.array([], dtype=int)
    prob = np.random.rand(len(idxs))
    noisy_idx = np.where(prob <= gamma_c_i)[0]
    sample_idx = np.array(list(idxs))
    noisy_idx = sample_idx[noisy_idx]
    # subset the dataset
    subset_dataset = Subset(dataset, noisy_idx)
    dataloader = DataLoader(subset_dataset, batch_size=64, shuffle=True)
    images = []
    labels = []
    loss = nn.CrossEntropyLoss()


    for x_batch, y_batch in dataloader:
        #x_adv = pgd_attack(args, model, x_batch, y_batch, iters=20)
        x_adv = fgsm_attack(args, model, loss, x_batch, y_batch)
        images.append(x_adv)
        labels.append(y_batch.to(args.device))

    clean_idxs = np.setdiff1d(idxs, noisy_idx)
    clean_subset = Subset(dataset, clean_idxs)
    dataloader = DataLoader(clean_subset, batch_size=64, shuffle=True)
    for x_batch, y_batch in dataloader:
        x_batch = x_batch.to(args.device)
        y_batch = y_batch.to(args.device)
        images.append(x_batch)
        labels.append(y_batch)

    new_X = torch.cat(images)
    new_Y = torch.cat(labels)
    adv_dataset = TensorDataset(new_X, new_Y)

    return adv_dataset


if __name__ == "__main__":
    # Test flatten and unflatten
    import time 
    class SimpleModel(nn.Module):
        def __init__(self):
            super(SimpleModel, self).__init__()
            self.fc1 = nn.Linear(10, 5)
            self.fc2 = nn.Linear(5, 2)

        def forward(self, x):
            x = self.fc1(x)
            x = self.fc2(x)
            return x
    model = SimpleModel()
    s = model.state_dict()
    print(s)
    flatten_params, param_shapes = flatten_to_state_dict(s)
    a = unflatten_from_state_dict(flatten_params, param_shapes)
    print(a)
    # compare two state_dict
    if s.keys() != a.keys():
        print("keys unmatch")
    for k in s.keys():
        if not torch.equal(a[k], s[k]):
            print(f'{k} unmatch')

    # test add gradient noise
    args = lambda: None
    args.level_n_mean = 0
    args.level_n_std = 1
    noisy_gradient = add_gradient_noise(args, s, 0.65)
    print(noisy_gradient)
    


