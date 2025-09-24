## Installation

```sh
pip install -r requirements.txt
```

## Examples

```sh
# clean dataset
python main.py --repeat=5 --epochs=100 --num_users=100 --frac=0.1 --local_ep=5 --local_bs=16 --algo_name=fedavg --model=cnn --dataset=cifar --noise=0 --iid=0 --alpha_dirichlet=1
python main.py --repeat=5 --epochs=100 --num_users=100 --frac=0.1 --local_ep=5 --local_bs=16 --algo_name=afedsv --model=cnn --dataset=cifar --noise=0 --iid=0 --alpha_dirichlet=1
python main.py --repeat=5 --epochs=100 --num_users=100 --frac=0.1 --local_ep=5 --local_bs=16 --algo_name=fedif --model=cnn --dataset=cifar --gamma=0.3 --noise=0  --iid=0 --alpha_dirichlet=1

# label noise
python main.py --repeat=5 --epochs=100 --num_users=100 --frac=0.1 --local_ep=5 --local_bs=16 --algo_name=fedavg --model=cnn --dataset=cifar --level_n_system=0.5 --level_n_lowerb=0.5 --level_n_upperb=0.6  --noise=1  --iid=0 --alpha_dirichlet=1
python main.py --repeat=5 --epochs=100 --num_users=100 --frac=0.1 --local_ep=5 --local_bs=16 --algo_name=afedsv --model=cnn --dataset=cifar --level_n_system=0.5 --level_n_lowerb=0.5 --level_n_upperb=0.6  --noise=1  --iid=0 --alpha_dirichlet=1
python main.py --repeat=5 --epochs=100 --num_users=100 --frac=0.1 --local_ep=5 --local_bs=16 --algo_name=fedif --model=cnn --dataset=cifar --gamma=0.3 --level_n_system=0.5 --level_n_lowerb=0.5 --level_n_upperb=0.6  --noise=1  --iid=0 --alpha_dirichlet=1

# gradient noise
python main.py --repeat=5 --epochs=100 --num_users=100 --frac=0.1 --local_ep=5 --local_bs=16 --algo_name=fedavg --model=cnn --dataset=cifar --level_n_system=0.5 --level_n_std=0.1 --noise=3  --iid=0 --alpha_dirichlet=1
python main.py --repeat=5 --epochs=100 --num_users=100 --frac=0.1 --local_ep=5 --local_bs=16 --algo_name=afedsv --model=cnn --dataset=cifar --level_n_system=0.5 --level_n_std=0.1 --noise=3  --iid=0 --alpha_dirichlet=1
python main.py --repeat=5 --epochs=100 --num_users=100 --frac=0.1 --local_ep=5 --local_bs=16 --algo_name=fedif --model=cnn --dataset=cifar --gamma=0.3 --level_n_system=0.5 --level_n_std=0.1 --noise=3  --iid=0 --alpha_dirichlet=1

# adversarial samples
python main.py --repeat=5 --epochs=100 --num_users=100 --frac=0.1 --local_ep=5 --local_bs=16 --algo_name=fedavg --model=cnn --dataset=cifar --level_n_system=0.5 --level_n_lowerb=0.5 --level_n_upperb=0.6  --noise=4  --iid=0 --alpha_dirichlet=1
python main.py --repeat=5 --epochs=100 --num_users=100 --frac=0.1 --local_ep=5 --local_bs=16 --algo_name=afedsv --model=cnn --dataset=cifar --level_n_system=0.5 --level_n_lowerb=0.5 --level_n_upperb=0.6  --noise=4  --iid=0 --alpha_dirichlet=1
python main.py --repeat=5 --epochs=100 --num_users=100 --frac=0.1 --local_ep=5 --local_bs=16 --algo_name=fedif --model=cnn --dataset=cifar --gamma=0.3 --level_n_system=0.5 --level_n_lowerb=0.5 --level_n_upperb=0.6  --noise=4  --iid=0 --alpha_dirichlet=1
```


