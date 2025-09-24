#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Python version: 3.6

import torch
import copy
from torch import nn
from torch.utils.data import DataLoader, Dataset
from utils.noise import gen_adv_dataset
import time


class DatasetSplit(Dataset):
    """An abstract Dataset class wrapped around Pytorch Dataset class.
    """

    def __init__(self, dataset, idxs):
        self.dataset = dataset
        self.idxs = [int(i) for i in idxs]

    def __len__(self):
        return len(self.idxs)

    def __getitem__(self, item):
        image, label = self.dataset[self.idxs[item]]
        return image, label

class LocalUpdate(object):
    def __init__(self, args, dataset, idxs, eval_only=False, model=None, gamma_c_i=None):
        self.args = args
        if eval_only:
            self.trainloader = DataLoader(dataset, batch_size=args.local_bs, shuffle=True, num_workers= args.num_workers)
        else:
            if args.noise == 4 and model is not None and gamma_c_i is not None:
                adv_dataset = gen_adv_dataset(args, model, dataset, idxs, gamma_c_i)
                self.trainloader = DataLoader(adv_dataset, batch_size=args.local_bs, shuffle=True, num_workers= args.num_workers)
            else:
                self.trainloader = DataLoader(DatasetSplit(dataset, idxs), batch_size=args.local_bs, shuffle=True, num_workers= args.num_workers)
            self.testloader = DataLoader(DatasetSplit(dataset, idxs), batch_size=args.test_bs, shuffle=False, num_workers= args.num_workers)
        self.device = args.device
        # Default criterion set to NLL loss function
        self.criterion = nn.NLLLoss().to(self.device)
    
    def get_avg_lr(self, optimizer):
        avg_lr = 0
        for param_group in optimizer.param_groups:
            avg_lr += param_group['lr']
        avg_lr /= len(optimizer.param_groups)
        return avg_lr

    def fedprox_loss(self, local_loss, local_model, global_model, mu):
        prox_term = 0.0
        for lp, gp in zip(local_model.parameters(), global_model.parameters()):
            prox_term += ((lp - gp.detach()) ** 2).sum()
        return local_loss + (mu / 2) * prox_term
    
    def get_gradients(self, model):
        model.train()
        # Initialize gradient accumulators for each parameter
        grad_accum = {name: torch.zeros_like(param, device=self.device) for name, param in model.named_parameters()}
        num_batches = 0

        for batch_idx, (images, labels) in enumerate(self.trainloader):
            images, labels = images.to(self.device), labels.to(self.device)
            model.zero_grad()
            log_probs = model(images)
            loss = self.criterion(log_probs, labels)
            loss.backward()

            for name, param in model.named_parameters():
                if param.grad is not None:
                    grad_accum[name] += param.grad.detach()
            num_batches += 1

        for name in grad_accum:
            grad_accum[name] /= num_batches

        return grad_accum 
    
    def update_weights(self, model, global_round, mu = None, return_lr_info=False):
        # Set mode to train model
        model.train()
        epoch_loss = []
        global_model = copy.deepcopy(model)
        # Set optimizer for the local updates
        if self.args.optimizer == 'sgd':
            optimizer = torch.optim.SGD(model.parameters(), lr=self.args.lr,
                                        momentum=self.args.momentum, weight_decay=self.args.weight_decay)
        elif self.args.optimizer == 'adam':
            optimizer = torch.optim.Adam(model.parameters(), lr=self.args.lr,
                                         weight_decay=1e-4)

        begin_time = time.time()
        for iter in range(self.args.local_ep):
            batch_loss = []
            for batch_idx, (images, labels) in enumerate(self.trainloader):
                images, labels = images.to(self.device), labels.to(self.device)

                model.zero_grad()
                log_probs = model(images)
                loss = self.criterion(log_probs, labels)
                if mu is not None:
                    loss = self.fedprox_loss(loss, model, global_model, mu)
                loss.backward()
                optimizer.step()
                batch_loss.append(loss.item())
            epoch_loss.append(sum(batch_loss)/len(batch_loss))
        end_time = time.time()
        training_time = end_time - begin_time
        
        if return_lr_info:
            return model.state_dict(), sum(epoch_loss) / len(epoch_loss), self.get_avg_lr(optimizer), training_time
        else:
            return model.state_dict(), sum(epoch_loss) / len(epoch_loss), training_time

    def inference(self, model):
        """
        Returns the inference accuracy and loss.
        """

        model.eval()

        loss, total, correct = 0.0, 0.0, 0.0

        for batch_idx, (images, labels) in enumerate(self.testloader):
            images, labels = images.to(self.device), labels.to(self.device)

            # Inference
            outputs = model(images)
            batch_loss = self.criterion(outputs, labels)
            loss += batch_loss.item()

            # Prediction
            _, pred_labels = torch.max(outputs, 1)
            pred_labels = pred_labels.view(-1)
            correct += torch.sum(torch.eq(pred_labels, labels)).item()
            total += len(labels)

        accuracy = correct/total
        return accuracy, loss


def test_inference(args, model, test_dataset):
    """
     Returns the test accuracy and loss.
    """

    model.eval()
    loss, total, correct = 0.0, 0.0, 0.0
    device = args.device
    criterion = nn.NLLLoss().to(device)
    testloader = DataLoader(test_dataset, batch_size=args.test_bs,
                            shuffle=False)

    for batch_idx, (images, labels) in enumerate(testloader):
        images, labels = images.to(device), labels.to(device)

        # Inference
        outputs = model(images)
        batch_loss = criterion(outputs, labels)
        loss += batch_loss.item()

        # Prediction
        _, pred_labels = torch.max(outputs, 1)
        pred_labels = pred_labels.view(-1)
        correct += torch.sum(torch.eq(pred_labels, labels)).item()
        total += len(labels)

    accuracy = correct/total
    loss = loss / len(testloader)
    return accuracy, loss