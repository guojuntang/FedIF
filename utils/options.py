import argparse


def args_parser():
    parser = argparse.ArgumentParser()

    # federated arguments
    parser.add_argument('--epochs', type=int, default=100,
                        help="number of rounds of training")
    parser.add_argument('--num_users', type=int, default=100,
                        help="number of users: K")
    parser.add_argument('--frac', type=float, default=0.1,
                        help='the fraction of clients: C')
    parser.add_argument('--local_ep', type=int, default=5,
                        help="the number of local epochs: E")
    parser.add_argument('--local_bs', type=int, default=10,
                        help="local batch size: B")
    parser.add_argument('--test_bs', type=int, default=256,
                        help="test batch size")
    parser.add_argument('--optimizer', type=str, default='sgd', help="type \
                        of optimizer")
    parser.add_argument('--lr', type=float, default=0.001,
                        help='learning rate')
    parser.add_argument('--momentum', type=float, default=0.9,
                        help='SGD momentum')
    parser.add_argument('--weight_decay', type=float, default=1e-4,
                        help='weight decay')
    parser.add_argument('--algo_name', type=str, default='fedavg', help="name of algorithm")

    # model arguments
    parser.add_argument('--model', type=str, default='cnn', help='model name')
    parser.add_argument('--kernel_num', type=int, default=9,
                        help='number of each kind of kernel')
    parser.add_argument('--kernel_sizes', type=str, default='3,4,5',
                        help='comma-separated kernel size to \
                        use for convolution')
    parser.add_argument('--num_channels', type=int, default=1, help="number \
                        of channels of imgs")
    parser.add_argument('--norm', type=str, default='batch_norm',
                        help="batch_norm, layer_norm, or None")
    parser.add_argument('--num_filters', type=int, default=32,
                        help="number of filters for conv nets -- 32 for \
                        mini-imagenet, 64 for omiglot.")
    parser.add_argument('--max_pool', type=str, default='True',
                        help="Whether use max pooling rather than \
                        strided convolutions")

    # other arguments
    parser.add_argument('--dataset', type=str, default='cifar', help="name of dataset")
    parser.add_argument('--gpu_id', default=0, help="To use cuda, set \
                        to a specific GPU ID. Default set to use CPU.")
    parser.add_argument('--gpu', default=None, help="To use cuda, set \
                            to a specific GPU ID. Default set to use CPU.")
    parser.add_argument('--verbose', type=int, default=1, help='verbose')
    parser.add_argument('--seed', type=int, default=1, help='random seed')
    parser.add_argument('--repeat', type=int, default=1, help='repeat times')
    parser.add_argument('--validation', type=int, default=0, help='using validation set to test the model')
    parser.add_argument('--num_workers', type=int, default=0, help='number of workers for data loading')

    # Methodological arguments
    parser.add_argument('--gamma_sv', type=float, default=0.3, help='SV update gamma')
    parser.add_argument('--gamma', type=float, default=0.6, help='influence score gamma')
    parser.add_argument('--mu', type=float, default=0.1, help='mu for fedprox')
    parser.add_argument('--krum_f', type=int, default=4, help='Krum fraction')

    # Benchmark arguments
    '''
        0 - Clean
        1 - Label Noise
        2 - Data Noise
    '''
    parser.add_argument('--noise', type=int, default=0, help='init avg beta')
    parser.add_argument('--level_n_system', type=float, default=0.4, help="fraction of noisy clients")
    parser.add_argument('--level_n_lowerb', type=float, default=0.5, help="lower bound of label noise level")
    parser.add_argument('--level_n_upperb', type=float, default=0.7, help="upper bound of label noise level")
    parser.add_argument('--level_n_mean', type=float, default=0, help="mean of data Gaussian noise")
    parser.add_argument('--level_n_std', type=float, default=0.1, help="std of data Gaussian noise")
    parser.add_argument('--iid', type=int, default=0,
                        help='Default set to IID. Set to 0 for non-IID.')
    parser.add_argument('--alpha_dirichlet', type=float, default=0.5,
                        help='alpha for dirichlet distribution')
    parser.add_argument('--non_iid_prob_class', type=float,
                        default=1, help='probability of non-iid class')
    args = parser.parse_args()
    return args