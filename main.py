import pickle
import sys, os
cur_path = os.path.abspath(os.path.dirname(__file__))
sys.path.insert(0, cur_path)

import pickle
from utils.options import args_parser
from utils.tools import get_noiseword
from algo.fedavg import FedAvg
from algo.fedif import FedIF
from algo.afedsv import AFedSV
from algo.fedprox import FedProx
from algo.krum import KRUM

def get_file_path(args, root_path = 'results'):
    NoiseWord = get_noiseword()
    file_path = '{}/{}-{}-global_epoch{}-num_users[{}]-frac[{}]-'.format(root_path, args.dataset, args.model, args.epochs, args.num_users, args.frac)
    iid_string = ''
    benchmark_string = ''
    if args.iid == 0:
        iid_string = 'iid[{}]-alpha[{}]-class-prob[{}]-'.format(args.iid, args.alpha_dirichlet, args.non_iid_prob_class)
    else:
        iid_string = 'iid[{}]'.format(args.iid)

    if args.noise == 0:
        benchmark_string = 'noise[{}]'.format(NoiseWord[args.noise])
    elif args.noise == 1 or args.noise == 4:
        # label noise and adv data noise
        benchmark_string = 'noise[{}]-level_n_system[{}]-level_n_lowerb[{}]-level_n_upperb[{}]'\
            .format(NoiseWord[args.noise], args.level_n_system, args.level_n_lowerb, args.level_n_upperb)
    elif args.noise == 2:
        # data noise
        benchmark_string = 'noise[{}]-level_n_system[{}]-level_n_lowerb[{}]-level_n_upperb[{}]-level_n_mean[{}]-level_n_std[{}]'\
            .format(NoiseWord[args.noise], args.level_n_system, args.level_n_lowerb, args.level_n_upperb, args.level_n_mean, args.level_n_std)
    elif args.noise == 3:
        # gradient noise
        benchmark_string = 'noise[{}]-level_n_system[{}]-level_n_mean[{}]-level_n_std[{}]'\
            .format(NoiseWord[args.noise], args.level_n_system, args.level_n_mean, args.level_n_std)
    else:
        raise ValueError("Noise type not supported.")
    file_path += iid_string + benchmark_string
    return file_path

if __name__ == '__main__':
    args = args_parser()
    algo = None 
    if args.algo_name == 'fedavg':
        algo = FedAvg()
    elif args.algo_name == 'fedif':
        algo = FedIF()
    elif args.algo_name == 'afedsv':
        algo = AFedSV()
    elif args.algo_name == 'fedprox':
        algo = FedProx()
    elif args.algo_name == 'krum':
        algo = KRUM()
    else:
        raise ValueError("Algorithm not supported.")
    test_acc, train_acc = 0, 0
    repeat = args.repeat
    noise = args.noise

    file_path = get_file_path(args)
    if not os.path.exists(file_path):
        os.makedirs(file_path)
    path = algo.get_path(file_path, repeat, args)
    f = open(path, "w")
    total_acc = []
    exec_time_list = []
    for rep in range(repeat):
        print("|---- Repetition {} ----|".format(rep + 1))
        test, acc_list, other_results, global_model = algo.solver(args)
        total_acc.append(acc_list)
        test_acc += test
        f.writelines("rep {}: \n".format(rep + 1))
        f.writelines("test_acc: {:.2f}%\n".format(100 * test))
        f.writelines("acc_list: {}\n".format(acc_list))
        f.writelines("other_results: {}\n".format(other_results))
        with open('{}/{}_repeat{}.pkl'.format(file_path, args.algo_name, rep), 'wb') as file:
            pickle.dump(global_model, file)
    f.writelines("total acc list\n")
    f.writelines("total_acc: {}\n".format(total_acc))
    f.close()
    print('|---------------------------------')
    print("|---- Test Accuracy: {:.2f}%".format(100 * (test_acc / repeat)))
