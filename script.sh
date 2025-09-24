#!/bin/bash

MAX_JOBS=2

# Correctly define the array using parentheses
scripts=(
"main.py --repeat=5 --epochs=10 --num_users=100 --frac=0.1 --local_ep=5 --local_bs=10 --algo_name=fedavg --model=cnn --dataset=cifar --noise=0 --iid=0 --alpha_dirichlet=1"
"main.py --repeat=15 --epochs=10 --num_users=100 --frac=0.1 --local_ep=5 --local_bs=10 --algo_name=fedif --model=cnn --dataset=cifar --noise=0 --iid=0 --alpha_dirichlet=1"
"main.py --repeat=5 --epochs=10 --num_users=100 --frac=0.1 --local_ep=5 --local_bs=10 --algo_name=afedsv --model=cnn --dataset=cifar --noise=0 --iid=0 --alpha_dirichlet=1"
"main.py --repeat=15 --epochs=10 --num_users=100 --frac=0.1 --local_ep=5 --local_bs=10 --algo_name=krum --model=cnn --dataset=cifar --noise=0 --iid=0 --alpha_dirichlet=1"
"main.py --repeat=5 --epochs=10 --num_users=100 --frac=0.1 --local_ep=5 --local_bs=10 --algo_name=fedprox --model=cnn --dataset=cifar --noise=0 --iid=0 --alpha_dirichlet=1"
)

# Function to keep MAX_JOBS running at a time
run_scripts() {
  for script in "${scripts[@]}"; do
    # Wait for a free slot if already running MAX_JOBS
    while (( $(jobs -rp | wc -l) >= MAX_JOBS )); do
      sleep 1
    done

    # Run the script
    echo "🚀 Running: $script"
    python $script &  # Run in the background
  done

  wait
  echo "🎉 All scripts finished."
}

run_scripts