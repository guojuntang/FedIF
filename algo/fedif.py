# Version 2.0
import copy
import time
import numpy as np
from tqdm import tqdm

import torch

from utils.update import LocalUpdate, test_inference
from utils.tools import weighted_averaging
from utils.models import get_model
from utils.dataset import get_dataset
from utils.influence import cal_influence, get_averaging_weights, update_global_scores
from utils.noise import gen_noisy_clients_vector, add_gradient_noise
from .baseAlgo import BaseAlgo


class FedIF(BaseAlgo):
    def __init__(self):
        super(FedIF, self).__init__()

    def solver(self, args):

        args.device = torch.device('cuda:{}'.format(args.gpu_id) if torch.cuda.is_available() and args.gpu_id != -1 else 'cpu')
        print('Device: {}'.format(args.device))
        train_dataset, valid_dataset, test_dataset, user_groups = get_dataset(args)

        global_model = get_model(args)

        # Set the model to train and send it to device.
        global_model = global_model.to(args.device)
        global_model.train()

        # copy weights
        global_weights = global_model.state_dict()
        # Training
        train_loss, train_accuracy = [], []
        allAcc_list = []
        other_results = {}
        accuracy_list = []
        training_time_list = []
        aggregation_time_list = []
        aggregation_start_time = 0 
        aggregation_end_time = 0
        gradient_noise_gamma_c = None
        if args.noise == 3 or args.noise == 4: 
            gamma_c, _ = gen_noisy_clients_vector(args)

        global_scores = np.zeros(args.num_users)
        # The prior probability of each arm been selected in one round

        for epoch in tqdm(range(args.epochs)):
            local_weights, local_losses = [], []
            print(f'\n | Global Training Round : {epoch + 1} |\n')

            global_model.train()
            m = max(int(args.frac * args.num_users), 1)
            idxs_users = np.random.choice(range(args.num_users), m, replace=False)

            for idx in idxs_users:
                if args.noise == 4 and gamma_c[idx] > 0:
                    local_model = LocalUpdate(args=args, dataset=train_dataset,
                                            idxs=user_groups[idx], model=copy.deepcopy(global_model).to(args.device), gamma_c_i=gamma_c[idx])
                else:
                    local_model = LocalUpdate(args=args, dataset=train_dataset,
                                            idxs=user_groups[idx])
                w, loss, training_time = local_model.update_weights(
                    model=copy.deepcopy(global_model).to(args.device), global_round=epoch)
                training_time_list.append(training_time)
                if args.noise == 3:
                    w = add_gradient_noise(args, w, gamma_c[idx])
                local_weights.append(copy.deepcopy(w))
                local_losses.append(copy.deepcopy(loss))

            aggregation_start_time = time.time()
            #eval_model = LocalUpdate(args=args, dataset=valid_dataset, idxs=None, eval_only=True)
            #eval_weights, eval_loss, eval_lr, _ = eval_model.update_weights(model=copy.deepcopy(global_model).to(args.device), global_round=epoch, return_lr_info=True)
            eval_client = LocalUpdate(args=args, dataset=valid_dataset, idxs=None, eval_only=True)
            eval_grad = eval_client.get_gradients(model=copy.deepcopy(global_model).to(args.device))

            global_weights = global_model.state_dict()
            #scores = [cal_influence(global_weights, local_w, eval_weights, eval_lr) for local_w in local_weights]
            scores = [cal_influence(global_weights, local_w, eval_grad) for local_w in local_weights]
            original_scores = copy.copy(scores)
            update_global_scores(global_scores, idxs_users, scores, args.gamma)
            avg_weights = get_averaging_weights(global_scores[idxs_users])
            global_weights = weighted_averaging(local_weights, avg_weights)
            global_model.load_state_dict(global_weights)
            aggregation_end_time = time.time()
            aggregation_time_list.append(aggregation_end_time - aggregation_start_time)
            if args.verbose == 2:
                print("selected users: ", idxs_users)
                print("original round scores: ", original_scores)
                print("normalized round scores: ", scores)
                print("global scores: ", global_scores[idxs_users])
                print("avg_weights: ", avg_weights)

            # update global weights

            loss_avg = sum(local_losses) / len(local_losses)
            train_loss.append(loss_avg)

            test_acc, test_loss = test_inference(args, global_model, test_dataset)
            allAcc_list.append(test_acc)
            print(" \nglobal accuracy:{:.2f}%".format(100 * test_acc))
            print(" \nglobal loss:{:.2f}".format(test_loss))

        #draw(args.epochs, allAcc_list, "FedAvg 10 100")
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
        if args.validation == 1:
            return  '{}/{}_{}_{}_ep{}_bs{}_repeat{}_gamma{}_valid.txt'.format(file_path, args.algo_name, args.dataset, args.model, args.local_ep, args.local_bs, repeat, args.gamma)
        return  '{}/{}_{}_{}_ep{}_bs{}_repeat{}_gamma{}.txt'.format(file_path, args.algo_name, args.dataset, args.model, args.local_ep, args.local_bs, repeat, args.gamma)