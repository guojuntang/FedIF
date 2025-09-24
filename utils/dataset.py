import torch
from torch.functional import F
from torchvision import datasets, transforms
from utils.sampling import iid_sampling, non_iid_dirichlet_sampling
from utils.noise import gen_label_noise, gen_noisy_dataset
import ssl
from PIL import Image
import pandas as pd
import torch
from torch.utils.data import Dataset
import numpy as np
import os
import pickle
import lmdb

def get_dataset(args):
    """ Returns train and test datasets and a user group which is a dict where
    the keys are the user index and the values are the corresponding data for
    each of those users.
    """
    ssl._create_default_https_context = ssl._create_unverified_context
    num_classes = None

    if args.dataset == 'cifar':
        data_dir = './data/cifar/'
        apply_transform = transforms.Compose(
            [transforms.ToTensor(),
             transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])

        train_dataset = datasets.CIFAR10(data_dir, train=True, download=True,
                                         transform=apply_transform)

        test_dataset_all = datasets.CIFAR10(data_dir, train=False, download=True,
                                            transform=apply_transform)
        test_dataset, valid_dataset = torch.utils.data.random_split(test_dataset_all, [8000, 2000])
        num_classes = 10
    elif args.dataset == 'fmnist':
        data_dir = './data/fmnist'
        apply_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))])
        train_dataset = datasets.FashionMNIST(data_dir, train=True, download=True,
                                             transform=apply_transform)
        test_dataset_all = datasets.FashionMNIST(data_dir, train=False, download=True,
                                                transform=apply_transform)
        test_dataset, valid_dataset = torch.utils.data.random_split(test_dataset_all, [8000, 2000])
        num_classes = 10
    else:
        raise ValueError('No such dataset')

    n_train = len(train_dataset)
    y_train = np.array(train_dataset.targets)
    assert n_train == len(y_train)

    if args.iid:
        dict_users = iid_sampling(n_train, args.num_users, args.seed)
    else:
        dict_users = non_iid_dirichlet_sampling(y_train, num_classes, args.non_iid_prob_class, args.num_users, seed=args.seed, 
                                                alpha_dirichlet=args.alpha_dirichlet)

    # check
    assert len(dict_users.keys()) == args.num_users
    items = []
    for key in dict_users.keys():
        items += list(dict_users[key])
    assert len(items) == len(set(items)) == len(y_train)

    # add noise
    if args.noise == 0:
        pass
    elif args.noise == 1:
        y_train, _, _ = gen_label_noise(args, y_train, num_classes, dict_users)
        train_dataset.targets = y_train
    elif args.noise == 2:
        train_dataset = gen_noisy_dataset(args, train_dataset, dict_users)
    elif args.noise == 3:
        pass
    elif args.noise == 4:
        pass
    else:
        raise ValueError('No such noise')
    
    if args.validation:
        # create a validation set
        test_dataset = valid_dataset
    return train_dataset, valid_dataset, test_dataset, dict_users

