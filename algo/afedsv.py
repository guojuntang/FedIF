import os
import copy
import time
import numpy as np

import torch
import torch.nn.functional as F

from utils.update import LocalUpdate, test_inference
from utils.tools import unbiased_selection, avgSV_weights
from utils.models import get_model
from utils.dataset import get_dataset
from utils.Shapley import Shapley
from utils.noise import gen_noisy_clients_vector, add_gradient_noise
from .baseAlgo import BaseAlgo



class AFedSV(BaseAlgo):
    def __init__(self):
        super(AFedSV, self).__init__()

    def solver(self, args):

        gamma = args.gamma_sv
        args.device = torch.device('cuda:{}'.format(args.gpu_id) if torch.cuda.is_available() and args.gpu_id != -1 else 'cpu')
        print('Device: {}'.format(args.device))
        train_dataset, valid_dataset, test_dataset, user_groups = get_dataset(args)

        global_model = get_model(args)

        # Set the model to train and send it to device.
        global_model = global_model.to(args.device)
        global_model.train()

        # copy weights
        global_weights = global_model.state_dict()
        original_weights = copy.copy(global_weights)
        # Training
        allAcc_list = []
        other_results = {}
        init_acc = 0

        accuracy_list = []
        training_time_list = []
        aggregation_time_list = []
        aggregation_start_time = 0 
        aggregation_end_time = 0
        gradient_noise_gamma_c = None
        if args.noise == 3 or args.noise == 4: 
            gamma_c, _ = gen_noisy_clients_vector(args)

        global_shapley = np.array([0.5 for _ in range(args.num_users)])
        # The prior probability of each arm been selected in one round
        probabilities = np.array([args.frac for _ in range(args.num_users)])
        normal_shapley = np.array([1 / args.num_users for _ in range(args.num_users)])

        for epoch in range(args.epochs):
            local_weights, local_losses = [], []
            print(f'\n | Global Training Round : {epoch + 1} |\n')

            global_model.train()
            m = max(int(args.frac * args.num_users), 1)
            idxs_users = unbiased_selection(probabilities)

            print(len(idxs_users))
            # idxs_users = np.random.choice(range(args.num_users), m, replace=False)

            for idx in idxs_users:
                if args.noise == 4 and gamma_c[idx] > 0:
                    local_model = LocalUpdate(args=args, dataset=train_dataset,
                                            idxs=user_groups[idx], model=copy.deepcopy(global_model).to(args.device), gamma_c_i=gamma_c[idx])
                else:
                    local_model = LocalUpdate(args=args, dataset=train_dataset,
                                            idxs=user_groups[idx])
                w, loss, training_time = local_model.update_weights(
                    model = copy.deepcopy(global_model).to(args.device), global_round=epoch)
                training_time_list.append(training_time)
                if args.noise == 3:
                    w = add_gradient_noise(args, w, gamma_c[idx])
                local_weights.append(copy.deepcopy(w))
                local_losses.append(copy.deepcopy(loss))


            aggregation_start_time = time.time()
            Fed_sv = Shapley(local_weights, args, global_model, valid_dataset, init_acc)
            shapley = Fed_sv.eval_ccshap_stratified(50)
            # update estimated Shapley value

            min_shapley = min(shapley)
            max_shapley = max(shapley)
            for i in range(len(shapley)):
                global_shapley[idxs_users[i]] = (1 - gamma) * global_shapley[idxs_users[i]] + gamma * (
                            shapley[i] - min_shapley) / (max_shapley - min_shapley)

            for i in range(len(normal_shapley)):
                normal_shapley[i] = global_shapley[i]
            sum_shapley = sum(normal_shapley)
            for i in range(len(normal_shapley)):
                normal_shapley[i] = normal_shapley[i] / sum_shapley

            weight_shapley = np.zeros(len(normal_shapley))
            for i in range(len(weight_shapley)):
                weight_shapley[i] = normal_shapley[i] / probabilities[i]

            global_weights = avgSV_weights(local_weights, weight_shapley[idxs_users], original_weights)

            # update global weights
            global_model.load_state_dict(global_weights)
            original_weights = copy.copy(global_weights)
            aggregation_end_time = time.time()
            aggregation_time_list.append(aggregation_end_time - aggregation_start_time)

            # Calculate avg training accuracy over all users at every epoch
            test_acc, test_loss = test_inference(args, global_model, test_dataset)
            allAcc_list.append(test_acc)
            print(" \nglobal accuracy:{:.2f}%".format(100 * test_acc))
            print(" \nglobal loss:{:.2f}".format(test_loss))
            valid_acc, valid_loss = test_inference(args, global_model, valid_dataset)
            init_acc = valid_acc

        # Test inference after completion of training
        test_acc, test_loss = test_inference(args, global_model, test_dataset)

        accuracy_list.append(test_acc)

        print(f' \n Results after {args.epochs} global rounds of training:')
        print("|---- Test Accuracy: {:.2f}%".format(100 * test_acc))

        print('\n Average Training Time: {0:0.4f}'.format(np.mean(training_time_list)))
        other_results['avg_training_time'] = np.mean(training_time_list)
        print('\n Average Aggregation Time: {0:0.4f}'.format(np.mean(aggregation_time_list)))
        other_results['avg_aggregation_time'] = np.mean(aggregation_time_list)
        return test_acc, allAcc_list, other_results, global_model


    def get_path(self, file_path, repeat, args):
        return  '{}/{}_{}_{}_ep{}_bs{}_repeat{}_gamma{}.txt'.format(file_path, args.algo_name, args.dataset, args.model, args.local_ep, args.local_bs, repeat, args.gamma_sv)
