#!/bin/bash

mkdir -p out
rm -f out/clustering.csv
output="out/clustering.csv"

if [[ $# -gt 1 ]]
then
    n_restarts=$2
else
    n_restarts=50  # Aumenta esto significativamente
fi

# USA LA MISMA SEMILLA PARA TODOS LOS k
seed=123456

echo "Starting..."
echo "k,distance">>${output}
for k in $(seq 1 $1)
do
    echo "$k/$1"
    python3 clustering.py --k $k --distance squared-euclidean --n-restarts ${n_restarts} --seed ${seed} -o distance datasets/unsupervised/blogdata.csv >> ${output}
done
echo "Finished!"